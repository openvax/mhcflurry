#!/usr/bin/env bash
set -eo pipefail

# Run the test suite via ``python -m pytest`` rather than the generated
# ``pytest`` console script so PyTorch can see MPS accelerators on macOS.
# Extra arguments are forwarded to pytest; when none are given, runs all tests
# under ``test/``.
#
# Guardrails against local OOM/fork storms:
#   - Cross-repo local lock (flock): serializes concurrent local ./test.sh
#     runs across OpenVax checkouts on the same machine (auto-released by
#     the OS kernel on exit/crash; skipped in CI or nested test runs).
#   - Safe -n guard: rejects -n auto / -n logical / -n N > WORKERS (exit 64).
#   - No crash-respawn hydra: adds --max-worker-restart=0 when xdist is used.
#   - Pins BLAS/OpenMP/Accelerate/loky threads to 1 when xdist is used.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    PYTHON="$VIRTUAL_ENV/bin/python"
elif [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
    PYTHON="$CONDA_PREFIX/bin/python"
elif [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    PYTHON="$SCRIPT_DIR/.venv/bin/python"
else
    PYTHON="$(command -v python || command -v python3)"
fi

PER_WORKER_GB="${PER_WORKER_GB:-3.0}"
if [[ -n "${CI:-}" || -n "${GITHUB_ACTIONS:-}" ]]; then
    RAM_RESERVE_GB="${RAM_RESERVE_GB:-0}"
else
    RAM_RESERVE_GB="${RAM_RESERVE_GB:-4}"
fi
TEST_SH_MIN="${TEST_SH_MIN:-1}"
TEST_SH_MAX="${TEST_SH_MAX:-0}"
TEST_SH_ALLOW_CONCURRENT="${TEST_SH_ALLOW_CONCURRENT:-0}"
OPENVAX_TEST_LOCK_FILE="${OPENVAX_TEST_LOCK_FILE:-/tmp/openvax-pytest-${UID:-$(id -u)}.lock}"

log() { printf '[test.sh] %s\n' "$*" >&2; }

case "$(uname -s)" in
    Darwin) OS=macos ;;
    Linux)  OS=linux ;;
    *)      OS=unknown ;;
esac

cpu_count() {
    local n=""
    if command -v getconf >/dev/null 2>&1; then
        n=$(getconf _NPROCESSORS_ONLN 2>/dev/null || true)
    fi
    if [[ -z "$n" && "$OS" == "macos" ]]; then
        n=$(sysctl -n hw.logicalcpu 2>/dev/null || true)
    fi
    if [[ -z "$n" && -r /proc/cpuinfo ]]; then
        n=$(grep -c '^processor' /proc/cpuinfo 2>/dev/null || true)
    fi
    if [[ -z "$n" || "$n" -lt 1 ]]; then n=1; fi
    echo "$n"
}

cpu_cap() {
    local c="$1"
    if   (( c <= 1 )); then echo 1
    elif (( c <= 3 )); then echo $(( c - 1 ))
    else                    echo $(( c - 2 ))
    fi
}

mac_available_bytes() {
    local mp=""
    if command -v memory_pressure >/dev/null 2>&1; then
        mp=$(memory_pressure -Q 2>/dev/null | awk '
            /The system has [0-9]+/ { total = $4 }
            /System-wide memory free percentage:/ {
                gsub(/%/, "", $NF); pct = $NF
            }
            END {
                if (total > 0 && pct != "") printf "%.0f\n", total * pct / 100.0
            }
        ' || true)
        if [[ "$mp" =~ ^[0-9]+$ ]] && (( mp > 0 )); then
            echo "$mp"
            return 0
        fi
    fi
    local page_size=""
    page_size=$(getconf PAGESIZE 2>/dev/null || true)
    if [[ -z "$page_size" ]]; then
        page_size=$(sysctl -n hw.pagesize 2>/dev/null || true)
    fi
    [[ "$page_size" =~ ^[0-9]+$ ]] && (( page_size > 0 )) || return 1
    vm_stat 2>/dev/null | awk -v ps="$page_size" '
        /Pages free/        { gsub(/\./, "", $3); free = $3; found=1 }
        /Pages speculative/ { gsub(/\./, "", $3); spec = $3 }
        /Pages purgeable/   { gsub(/\./, "", $3); purg = $3 }
        /Pages inactive/    { gsub(/\./, "", $3); inact = $3 }
        END { if (!found) exit 1; printf "%.0f\n", (free + spec + purg + 0.5 * inact) * ps }
    '
}

linux_available_bytes() {
    [[ -r /proc/meminfo ]] || return 1
    awk '
        /^MemAvailable:/ { print $2 * 1024; found=1; exit }
        END              { if (!found) exit 1 }
    ' /proc/meminfo
}

available_bytes() {
    case "$OS" in
        macos) mac_available_bytes ;;
        linux) linux_available_bytes ;;
        *)     return 1 ;;
    esac
}

CPUS=$(cpu_count)
if [[ -n "${CI:-}" || -n "${GITHUB_ACTIONS:-}" ]]; then
    CPU_CAP=$CPUS
else
    CPU_CAP=$(cpu_cap "$CPUS")
fi

avail=""
if avail=$(available_bytes 2>/dev/null) && [[ -n "$avail" ]]; then
    MEM_CAP=$(awk -v b="$avail" -v g="$PER_WORKER_GB" -v r="$RAM_RESERVE_GB" 'BEGIN {
        usable = b / 1024^3 - r
        n = int(usable / g)
        if (n < 1) n = 1
        print n
    }')
else
    MEM_CAP=1
fi

if (( CPU_CAP < MEM_CAP )); then WORKERS=$CPU_CAP; else WORKERS=$MEM_CAP; fi
if (( TEST_SH_MAX > 0 && WORKERS > TEST_SH_MAX )); then WORKERS=$TEST_SH_MAX; fi
if (( WORKERS < TEST_SH_MIN )); then WORKERS=$TEST_SH_MIN; fi

CALLER_N=""
check_n_arg() {
    local val="$1"
    if [[ "$val" =~ ^[0-9]+$ ]]; then
        if (( val > WORKERS )); then
            log "refusing -n ${val}: exceeds safe cap workers=${WORKERS} (omit -n for serial or pass -n 0..${WORKERS})"
            exit 64
        fi
        CALLER_N="$val"
    else
        log "refusing -n ${val}: exceeds safe cap workers=${WORKERS} (omit -n for serial or pass -n 0..${WORKERS})"
        exit 64
    fi
}

parse_args=("$@")
if [[ -n "${PYTEST_ADDOPTS:-}" ]]; then
    # shellcheck disable=SC2206
    parse_args+=(${PYTEST_ADDOPTS})
fi
i=0
while (( i < ${#parse_args[@]} )); do
    arg="${parse_args[$i]}"
    case "$arg" in
        -n|--numprocesses)
            i=$(( i + 1 ))
            if (( i < ${#parse_args[@]} )); then
                check_n_arg "${parse_args[$i]}"
            fi
            ;;
        -n*)
            check_n_arg "${arg#-n}"
            ;;
        --numprocesses=*)
            check_n_arg "${arg#--numprocesses=}"
            ;;
    esac
    i=$(( i + 1 ))
done

acquire_local_lock() {
    if [[ -n "${CI:-}" || -n "${GITHUB_ACTIONS:-}" || "$TEST_SH_ALLOW_CONCURRENT" == "1" ]]; then
        return 0
    fi
    if [[ -n "${OPENVAX_TEST_LOCK_OWNER:-}" ]] && kill -0 "${OPENVAX_TEST_LOCK_OWNER}" 2>/dev/null; then
        return 0
    fi
    local lock_py=""
    if command -v python3 >/dev/null 2>&1; then
        lock_py="python3"
    else
        return 0
    fi
    exec 9>>"$OPENVAX_TEST_LOCK_FILE"
    "$lock_py" -c '
import fcntl, os, sys, time
lock_path, repo, owner = sys.argv[1], sys.argv[2], sys.argv[3]
fd = 9
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    try:
        with open(lock_path, "r", errors="replace") as f:
            holder = f.read().strip() or "unknown"
    except OSError:
        holder = "unknown"
    sys.stderr.write(f"[test.sh] waiting for active local test run ({holder})...\n")
    sys.stderr.flush()
    fcntl.flock(fd, fcntl.LOCK_EX)
os.ftruncate(fd, 0)
os.lseek(fd, 0, os.SEEK_SET)
now = time.strftime("%H:%M:%S")
os.write(fd, f"pid={owner} repo={repo} started={now}\n".encode())
' "$OPENVAX_TEST_LOCK_FILE" "mhcflurry" "$$" 2>&1 || true
    export OPENVAX_TEST_LOCK_OWNER="$$"
}

acquire_local_lock

EXTRA_FLAGS=()
if [[ -n "$CALLER_N" && "$CALLER_N" != "0" ]]; then
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
    export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
    export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
    export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
    export LOKY_MAX_CPU_COUNT="${LOKY_MAX_CPU_COUNT:-1}"
    case " $* ${PYTEST_ADDOPTS:-} " in
        *" --max-worker-restart"*) ;;
        *) EXTRA_FLAGS+=(--max-worker-restart=0) ;;
    esac
fi

if [[ $# -eq 0 ]]; then
    exec "$PYTHON" -m pytest "${EXTRA_FLAGS[@]}" "$SCRIPT_DIR/test"
else
    exec "$PYTHON" -m pytest "${EXTRA_FLAGS[@]}" "$@"
fi
