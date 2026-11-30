# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Hardware planning helpers for local parallelism."""

import logging
import math
import os
import re
import subprocess
import sys
from dataclasses import replace

from .phase_resources import PhaseResourceEnvelope, phase_concurrency, write_sizing_decision
from ..common import configure_pytorch, normalize_pytorch_backend
from ..memory_budget import (
    GIB,
    HOST_MIN_RESERVE_BYTES,
    memory_worker_capacity,
    per_worker_memory_budget_bytes,
    usable_memory_bytes,
)
from ..workload_planning import (
    HOST_RAM_PER_DATALOADER_CHILD_GB,
    WORKLOAD_AFFINITY_TRAINING,
    WORKLOAD_PROCESSING_TRAINING,
    WORKLOAD_AFFINITY_CALIBRATION,
    WORKLOAD_PRESENTATION_CALIBRATION,
    WORKLOAD_GENERIC,
    available_or_total_memory_gb,
    capacity_warnings,
    env_float,
    env_int,
    host_memory_num_jobs_cap,
    plan_local_parallelism,
    system_memory_info_gb,
)


# ----- Auto DataLoader prefetch worker count --------------------------------
#
# ``dataloader_num_workers`` controls child processes for the streaming
# pretraining DataLoader. The standard affinity fit() loop is device-resident
# and forms minibatches by indexing tensors directly, so this knob does not
# control affinity fine-tuning.
#
# The pretraining trade-off:
#
# * 0 -> in-process batch building. No spawn cost; no parallel prefetch.
#   Acceptable on tiny/CPU-only configs.
# * 1 -> one prefetcher per fit() worker. Hides some CSV/encoding/collation
#   work behind the GPU step.
# * 2-4 -> multiple prefetchers feed batches in parallel. Past 4 we hit
#   diminishing returns on most boxes from PyTorch queue and process
#   scheduling overhead.
#
# This auto-resolver picks per-fit-worker prefetch count from:
#   * total vCPUs (default ``os.cpu_count()``)
#   * fit-worker count (NUM_JOBS or num_gpus × max_workers_per_gpu)
#   * total RAM in GB (optional, for tight-RAM boxes)
#   * optional expert hard cap (none by default)
#
# Intent: the recipe pins ``DATALOADER_NUM_WORKERS=auto`` and the orchestrator
# computes the right value per box. Hardware tier mismatches like the
# L40S-tuned "1" landing on a 176-vCPU 8×A100 box can't recur.

_AUTO_DATALOADER_HARD_CAP_DEFAULT = 4

# Approximate RSS that one DataLoader child holds: torch + mhcflurry imports
# (~0.5 GB) plus a small per-batch buffer.
_AUTO_DATALOADER_RAM_PER_CHILD_GB = HOST_RAM_PER_DATALOADER_CHILD_GB

# Approximate RSS that the main fit() worker holds before any DataLoader
# children. Used by the RAM guard to avoid over-allocating prefetchers when
# RAM-per-fit is tight. ~2 GB covers torch, mhcflurry, the validation cache,
# and pretraining batch state.
_AUTO_DATALOADER_RAM_BASELINE_PER_FIT_GB = 2.0

# Effective cores per DL child for the CPU budget. Each prefetcher does
# fancy-indexing + collation in one process; with ~50% blocking on the work
# queue, two physical cores per child is a comfortable upper bound.
_AUTO_DATALOADER_CORES_PER_CHILD = 2

def cuda_visible_devices_from_env():
    """Return CUDA_VISIBLE_DEVICES entries, or ``None`` when unset."""
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    if value is None:
        return None
    value = value.strip()
    if not value:
        return []
    devices = [part.strip() for part in value.split(",") if part.strip()]
    if not devices:
        return []
    if devices[0].lower() in ("-1", "none", "void", "nodevfiles"):
        return []
    return devices

def free_vram_per_gpu_override_gb(num_gpus):
    """Return env-pinned free VRAM in GB as a per-GPU list, or ``None``.

    ``MHCFLURRY_AUTO_MAX_WORKERS_PER_GPU_FREE_VRAM_GB`` accepts either one
    value applied to every GPU or a comma/space-separated list. It exists for
    tests and unusual launchers where ``nvidia-smi`` is hidden but the caller
    knows the device budget.
    """
    name = "MHCFLURRY_AUTO_MAX_WORKERS_PER_GPU_FREE_VRAM_GB"
    value = os.environ.get(name)
    if not value:
        return None
    parts = [p for p in value.replace(",", " ").split() if p]
    if not parts:
        return None
    try:
        vals = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(
            "Environment variable %s=%r contains a non-float entry: %s"
            % (name, value, exc)
        ) from None
    if any(not math.isfinite(item) or item < 0 for item in vals):
        raise ValueError(
            "Environment variable %s=%r must contain finite non-negative "
            "free-VRAM values" % (name, value)
        )
    if len(vals) == 1:
        # A single value applies to every GPU.
        vals = vals * max(int(num_gpus), 1)
    return vals[:max(int(num_gpus), 1)]


def free_vram_override_gb(num_gpus):
    """Minimum env-pinned free VRAM in GB, or ``None``."""
    vals = free_vram_per_gpu_override_gb(num_gpus)
    return min(vals) if vals else None


def detect_num_cuda_devices_no_torch():
    """Return the number of visible CUDA devices without importing torch.

    ``CUDA_VISIBLE_DEVICES`` is authoritative when set by a scheduler or
    container. Otherwise shell out so the orchestrator can size a fork-based
    worker pool without initializing CUDA in the parent process. Returns 0
    when nvidia-smi is unavailable or no GPUs are visible.
    """
    cuda_visible_devices = cuda_visible_devices_from_env()
    if cuda_visible_devices is not None:
        return len(cuda_visible_devices)

    try:
        output = subprocess.check_output(
            ["nvidia-smi", "-L"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (
            OSError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired):
        return 0
    # nvidia-smi -L output is one line per device:
    #   "GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-...)"
    # Match the index-prefixed form so we don't count MIG slices or stray
    # diagnostic lines that happen to start with "GPU ".
    pattern = re.compile(r"^GPU \d+:")
    n = 0
    for line in output.decode("utf-8", errors="ignore").splitlines():
        if pattern.match(line):
            n += 1
    return n


def free_vram_per_gpu_from_nvidia_smi_gb(num_gpus):
    """Return a list of free VRAM (GB) per visible GPU using ``nvidia-smi``.

    Returns ``None`` if ``nvidia-smi`` is unavailable or returns nothing. The
    per-GPU list (not collapsed to a scalar) lets capacity diagnostics see
    heterogeneous / partially-occupied cards; the worker-count math separately
    takes the ``min`` via ``free_vram_from_nvidia_smi_gb``.

    This is intentionally a subprocess call instead of ``torch.cuda`` so the
    orchestrator can size a fork-based worker pool without initializing CUDA in
    the parent process.
    """
    cuda_visible_devices = cuda_visible_devices_from_env()
    if cuda_visible_devices is not None:
        cuda_visible_devices = cuda_visible_devices[:max(int(num_gpus), 1)]
        if not cuda_visible_devices:
            return None
        device_args = ["-i", ",".join(cuda_visible_devices)]
    else:
        device_args = []

    command = ["nvidia-smi"] + device_args + [
        "--query-gpu=memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.check_output(
            command,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (
            OSError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired):
        return None

    vals = []
    for line in output.decode("utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            # nvidia-smi reports MiB for memory.free with nounits.
            vals.append(float(line.split()[0]) / 1024.0)
        except (ValueError, IndexError):
            continue
    if not vals:
        return None
    return vals[:max(int(num_gpus), 1)]


def free_vram_from_nvidia_smi_gb(num_gpus):
    """Minimum free VRAM (GB) across visible GPUs, or ``None``."""
    vals = free_vram_per_gpu_from_nvidia_smi_gb(num_gpus)
    return min(vals) if vals else None


def detect_free_vram_per_gpu_gb(num_gpus):
    """Per-GPU free VRAM (GB) as a list, or ``None`` if undetectable.

    Env override (``MHCFLURRY_AUTO_MAX_WORKERS_PER_GPU_FREE_VRAM_GB``) first,
    then ``nvidia-smi``. Unlike the scalar helpers used by the worker-count
    math, this preserves the per-GPU values so capacity warnings can flag
    small or uneven cards.
    """
    override = free_vram_per_gpu_override_gb(num_gpus)
    if override is not None:
        return override
    return free_vram_per_gpu_from_nvidia_smi_gb(num_gpus)


def auto_max_workers_per_gpu(
        num_jobs, num_gpus, backend="auto", per_worker_gb=None):
    """Pick ``max_workers_per_gpu`` based on detected hardware.

    Returns an int ≥ 1. Logic:

      * ``num_gpus == 0`` (CPU-only) → 1.
      * Otherwise: take the minimum of two capacity limits:
          - ``num_jobs // num_gpus`` — don't oversubscribe a GPU beyond the
            jobs that actually exist.
          - complete per-worker working sets that fit in free VRAM after the
            shared allocator/context reserve.

    Free VRAM is read from ``nvidia-smi`` (or from
    ``MHCFLURRY_AUTO_MAX_WORKERS_PER_GPU_FREE_VRAM_GB``). It deliberately
    avoids ``torch.cuda`` so resolving local parallelism before forking does
    not initialize CUDA in the parent process. Per-worker VRAM upper bound and
    the optional expert hard cap are overridable via
    ``MHCFLURRY_AUTO_MAX_WORKERS_PER_GPU_PER_WORKER_GB`` and
    ``MHCFLURRY_AUTO_MAX_WORKERS_PER_GPU_HARD_CAP``.

    With unknown free memory or worker footprint, auto uses one worker per GPU.

    The result is logged so the chosen value is visible in the worker
    log alongside the reasoning.
    """
    if not num_gpus or num_gpus < 1 or backend == "cpu":
        return 1

    if per_worker_gb is None:
        per_worker_gb = env_float(
            "MHCFLURRY_AUTO_MAX_WORKERS_PER_GPU_PER_WORKER_GB",
            0.0,
            bounds=(0.0, None),
        )
    else:
        per_worker_gb = float(per_worker_gb)
    if not math.isfinite(per_worker_gb) or per_worker_gb < 0:
        raise ValueError(
            "per_worker_gb must be a finite non-negative number; got %r" %
            per_worker_gb
        )
    hard_cap_raw = os.environ.get(
        "MHCFLURRY_AUTO_MAX_WORKERS_PER_GPU_HARD_CAP")
    hard_cap = (
        env_int(
            "MHCFLURRY_AUTO_MAX_WORKERS_PER_GPU_HARD_CAP",
            hard_cap_raw,
            bounds=(1, None),
        )
        if hard_cap_raw not in (None, "")
        else None
    )
    # Backward-compatible expert override. The default path uses the shared
    # reserve calculation instead of a fixed spendable fraction.
    vram_fraction_raw = os.environ.get(
        "MHCFLURRY_AUTO_MAX_WORKERS_PER_GPU_VRAM_FRACTION")
    vram_fraction = (
        env_float(
            "MHCFLURRY_AUTO_MAX_WORKERS_PER_GPU_VRAM_FRACTION",
            vram_fraction_raw,
            bounds=(0.0, 1.0),
        )
        if vram_fraction_raw not in (None, "")
        else None
    )

    # Honor an explicit env override even when it resolves to 0.0 (falsy);
    # only fall through to nvidia-smi when no override was set at all.
    free_vram_override = free_vram_override_gb(num_gpus)
    free_vram_gb = (
        free_vram_override
        if free_vram_override is not None
        else free_vram_from_nvidia_smi_gb(num_gpus)
    )

    free_vram_gb_used = (
        free_vram_gb
        if free_vram_gb is not None
        else 0.0
    )

    # When ``num_jobs`` is user-explicit (>0) it caps how many workers/GPU
    # we can pack: e.g. --num-jobs 8 across 8 GPUs means 1/GPU regardless
    # of VRAM. When ``num_jobs <= 0`` (the default; user delegated to
    # auto_num_jobs), don't let it clamp — otherwise this is a chicken/egg
    # with auto_num_jobs (which derives num_jobs from max_workers_per_gpu)
    # and the resolver pins itself to whatever happens to be in args
    # before the resolver runs. Practical effect on the 8x80GB tier:
    # without the user-explicit guard, by_jobs would clamp MWPG to 2
    # (16//8) when production sets num_jobs=16; with the guard, memory and
    # host/CPU capacity determine concurrency.
    # ``num_jobs`` may arrive as ``"auto"`` when called from
    # ``resolve_local_parallelism_args`` (which resolves MWPG before
    # num_jobs); treat that as "user delegated" — same as ``num_jobs=0``.
    if num_jobs is None or (
            isinstance(num_jobs, str) and num_jobs.strip().lower() == "auto"):
        num_jobs_int = 0
    else:
        num_jobs_int = int(num_jobs)
    if per_worker_gb <= 0:
        by_vram = 1
    elif vram_fraction is not None:
        by_vram = max(
            1,
            int(free_vram_gb_used * vram_fraction / per_worker_gb),
        )
    else:
        by_vram = memory_worker_capacity(
            free_vram_gb_used,
            per_worker_gb,
        )
    if hard_cap is not None:
        by_vram = min(by_vram, hard_cap)
    if num_jobs_int > 0:
        num_gpus_int = max(int(num_gpus), 1)
        by_jobs = max(1, (num_jobs_int + num_gpus_int - 1) // num_gpus_int)
        chosen = max(1, min(by_jobs, by_vram))
        by_jobs_log = str(by_jobs)
    else:
        chosen = max(1, by_vram)
        by_jobs_log = "skipped (num_jobs auto)"

    logging.info(
        "auto_max_workers_per_gpu: chose %d "
        "(num_jobs=%d, num_gpus=%d, by_jobs=%s, by_vram=%d at "
        "free_vram=%.1f GB%s, %.1f GB/worker, budget=%s, hard_cap=%s)",
        chosen,
        num_jobs_int,
        int(num_gpus),
        by_jobs_log,
        by_vram,
        free_vram_gb_used,
        "" if free_vram_gb is not None else " (fallback)",
        per_worker_gb,
        (
            "legacy %.2f fraction" % vram_fraction
            if vram_fraction is not None else "shared reserve"
        ),
        hard_cap if hard_cap is not None else "none",
    )
    return chosen


def auto_dataloader_num_workers(
        num_fit_workers,
        vcpus=None,
        ram_gb=None,
        hard_cap=None):
    """Pick per-fit-worker DataLoader child count from box capacity.

    Returns an int >= 0. The result is the value that should be plugged
    into each component model's ``dataloader_num_workers`` hyperparameter.
    A return of ``0`` means in-process batching (no prefetch children),
    which is correct for serial runs and very tight CPU configs.

    Parameters
    ----------
    num_fit_workers : int
        Total fit() worker processes that will share the box. Equal to
        ``num_gpus * max_workers_per_gpu`` for the canonical GPU run, or
        ``num_jobs`` for CPU-only runs.
    vcpus : int, optional
        Total vCPU count. Default ``os.cpu_count()``.
    ram_gb : float, optional
        Total system RAM in GB. ``None`` skips the RAM cap (CPU-only
        decision).
    hard_cap : int, optional
        Maximum DL children per fit-worker. Default 4 (overridable via
        ``MHCFLURRY_AUTO_DATALOADER_HARD_CAP``); beyond this, process/queue
        overhead reduced measured throughput.

    Notes
    -----
    1. **Serial / no GPU work**: if ``num_fit_workers <= 0``, return 0.
       The caller will run fit() in-process; spawning children would buy
       nothing and cost a process-fork.
    2. **CPU budget per fit-worker**: ``cpu_per_fit = vcpus // num_fit_workers``.
       Each DL child needs ~``_AUTO_DATALOADER_CORES_PER_CHILD`` (=2)
       physical cores to keep up with fancy-indexing + collate without
       starving the main fit-worker's OMP/MKL pool.
    3. **CPU cap**: ``cpu_cap = cpu_per_fit // 2``.
    4. **RAM cap** (when ``ram_gb`` is provided): each DL child holds
       ~``_AUTO_DATALOADER_RAM_PER_CHILD_GB`` (=0.5) GB of RSS for the
       torch+mhcflurry imports; the main fit-worker baseline is
       ~``_AUTO_DATALOADER_RAM_BASELINE_PER_FIT_GB`` (=2.0) GB.
       ``ram_cap = max(0, (ram_per_fit_gb - 2.0) / 0.5)``.
    5. **Throughput cap**: ``min(cpu_cap, ram_cap, hard_cap)``.
    6. **Floor**: return 0 when any CPU, RAM or explicit hard cap is 0.
       Otherwise the minimum is 1.

    **Edge cases**

    * ``num_fit_workers > vcpus`` → ``cpu_per_fit = 0``, ``cpu_cap = 0``,
      result 0. The main fit-workers themselves are oversubscribed; adding
      DL children would make it worse.
    * ``ram_gb`` very small (e.g. < 2 GB / fit) → ``ram_cap = 0``, falls back
      to in-process batching to preserve correctness over throughput.
    * ``hard_cap`` env override of ``0`` → forces in-process for diagnostics.

    **Cross-checks (see test_orchestrator_helpers.py)**

    * 8×A100-80GB Verda (176v / 16 fit / 400G) → 4
    * 8×A100-40GB (176v / 8 fit / 400G) → 4
    * 8×L40S (96v / 16 fit / 200G) → 3
    * Single A100 80G Lambda (30v / 2 fit / 200G) → 4
    * Single A100 80G tight (16v / 2 fit / 64G) → 4
    * Single T4 (8v / 1 fit / 16G) → 4
    * CPU 8-thread (8v / 0 fit) → 0
    * Tight cluster node (32v / 16 fit / 64G) → 1
    * RAM-starved (176v / 16 fit / 32G) → 0
    """
    if num_fit_workers is None or int(num_fit_workers) <= 0:
        return 0
    num_fit_workers = int(num_fit_workers)
    if vcpus is None:
        vcpus = os.cpu_count() or 1
    vcpus = int(vcpus)

    if hard_cap is None:
        hard_cap = env_int(
            "MHCFLURRY_AUTO_DATALOADER_HARD_CAP",
            _AUTO_DATALOADER_HARD_CAP_DEFAULT,
            bounds=(0, None),
        )
    hard_cap = int(hard_cap)

    cpu_per_fit = max(0, vcpus // num_fit_workers)
    cpu_cap = cpu_per_fit // _AUTO_DATALOADER_CORES_PER_CHILD

    if ram_gb is not None:
        ram_per_fit = float(ram_gb) / num_fit_workers
        ram_for_dl = max(0.0, ram_per_fit - _AUTO_DATALOADER_RAM_BASELINE_PER_FIT_GB)
        ram_cap = int(ram_for_dl / _AUTO_DATALOADER_RAM_PER_CHILD_GB)
    else:
        ram_cap = None

    chosen = min(hard_cap, cpu_cap)
    if ram_cap is not None:
        chosen = min(chosen, ram_cap)

    # Floor at 1 when the box has CPU + RAM + cap headroom; floor at 0
    # when ANY of cpu_cap / ram_cap / hard_cap is itself 0 (the user or
    # the box explicitly forced in-process batching). The 1-floor exists
    # so capable boxes don't accidentally disable prefetch when integer
    # division rounds down to 0; it must not override an explicit 0.
    if (
        cpu_cap == 0
        or (ram_cap is not None and ram_cap == 0)
        or hard_cap == 0
    ):
        chosen = 0
    else:
        chosen = max(1, chosen)
    chosen = max(0, chosen)

    logging.info(
        "auto_dataloader_num_workers: chose %d (num_fit_workers=%d, vcpus=%d, "
        "ram_gb=%s, cpu_per_fit=%d, cpu_cap=%d, ram_cap=%s, hard_cap=%s)",
        chosen, num_fit_workers, vcpus,
        f"{ram_gb:.1f}" if ram_gb is not None else "?",
        cpu_per_fit, cpu_cap,
        str(ram_cap) if ram_cap is not None else "?",
        hard_cap,
    )
    return chosen


def resolve_dataloader_num_workers(
        value,
        num_fit_workers=None,
        vcpus=None,
        ram_gb=None):
    """Normalize a ``dataloader_num_workers`` value to an int.

    Accepts ``"auto"`` / unset / ``None`` (delegates to
    ``auto_dataloader_num_workers``), or any int-coercible value. Used by
    both the orchestrator-side resolver and the shell helper that injects
    ``dataloader_num_workers`` into the recipe's hyperparameters.yaml.
    """
    if value is None or (isinstance(value, str) and value.strip().lower() == "auto"):
        return auto_dataloader_num_workers(
            num_fit_workers=num_fit_workers,
            vcpus=vcpus,
            ram_gb=ram_gb,
        )
    try:
        out = int(value)
    except (TypeError, ValueError):
        raise ValueError(
            "dataloader_num_workers must be 'auto' or a non-negative integer; "
            "got %r" % (value,)
        )
    if out < 0:
        raise ValueError(
            "dataloader_num_workers must be >= 0; got %d" % out
        )
    return out


def auto_random_negative_pool_epochs(
        num_random_negatives,
        peptide_max_length,
        num_workers,
        ram_gb=None,
        *,
        safety_fraction=None,
        per_pool_epoch_per_worker_bytes=None,
        hard_cap=None,
        base_worker_gb=0.0):
    """Pick ``random_negative_pool_epochs`` from box capacity.

    The pool sits in the heap of every fit-worker process. Per-pool-epoch
    memory cost is dominated by:

    * ``num_random_negatives × peptide_max_length`` int8 indices,
    * intermediate ``pandas.Series[str]`` allocations and encoder buffers
      observed in practice at ~10–40× the int8 size on 2026-04 measurements
      (the old ``pool_epochs=100`` run OOM'd a 944 GB box at ~199 GB / worker
      worth of transient pool cost).

    We budget for the pessimistic ``per_pool_epoch_per_worker_bytes`` figure
    so the auto value is safe under transient peaks; tunable via env when
    a workload is known to behave better than the empirical pessimistic
    figure.

    Returns an int >= 1. ``1`` means fresh random negatives every epoch.
    ``> 1`` amortizes random-negative generation + encoding across N epochs.

    Parameters
    ----------
    num_random_negatives : int
        Number of random-negative peptides per epoch (the planner's
        ``get_total_count()``). The size of one pool-epoch in the cycle.
    peptide_max_length : int
        Longest peptide the encoding allocates space for. With
        the fixed-vector encoding lookup, the
        per-peptide footprint is ``peptide_max_length`` int8 bytes.
    num_workers : int
        Total fit() worker processes that will share the box. Each holds
        its own RN pool, so total RAM cost = ``num_workers × pool_epochs ×
        per_pool_epoch_per_worker_bytes``.
    ram_gb : float, optional
        Total system RAM in GB. ``None`` returns ``1`` (safe default —
        we don't know the budget so don't bump pool_epochs above legacy).
    safety_fraction : float, optional
        Expert fraction of RAM available to RN pools across all workers. By
        default the shared host reserve is used and ``base_worker_gb`` is
        subtracted first. Override via
        ``MHCFLURRY_AUTO_RN_POOL_SAFETY_FRACTION``.
    per_pool_epoch_per_worker_bytes : float, optional
        Empirical per-pool-epoch per-worker RAM cost in bytes. Default
        ``1 GB`` (conservative — captures the int8 indices + transient
        pandas + encoder buffers seen on the 2026-04 run). Override via
        ``MHCFLURRY_AUTO_RN_POOL_PER_EPOCH_PER_WORKER_GB``.
    hard_cap : int, optional
        Maximum pool epochs. Default 10 (expert-overridable); larger pools
        add startup/memory cost after generation overhead is already amortized.

    base_worker_gb : float, optional
        Baseline host memory per fit worker, subtracted before sizing pools.

    Notes
    -----
    Total available bytes for RN pools across the box is usable host memory
    after the shared reserve and fit-worker base RSS. An explicit
    ``safety_fraction`` replaces that calculation.
    Per-worker budget is ``available / max(num_workers, 1)``. The number of
    pool epochs that fit is
    ``per_worker_budget / per_pool_epoch_per_worker_bytes``, clamped to
    ``[1, hard_cap]``.

    **Cross-checks**

    * 8×A100-80GB Verda shares the same reserve and worker-RSS estimate as
      the outer process planner, then stops at the throughput cap.
    * Single A100 80G Lambda uses the shared host reserve minus the two
      workers' base RSS, then fills the remaining per-worker pool budget.
    * Tight and RAM-starved nodes naturally fall back toward one pooled epoch
      as the fit-worker base RSS consumes the shared usable budget.
    """
    if num_workers is None or int(num_workers) <= 0:
        return 1
    if ram_gb is None:
        return 1
    if safety_fraction is None:
        raw_fraction = os.environ.get(
            "MHCFLURRY_AUTO_RN_POOL_SAFETY_FRACTION")
        safety_fraction = (
            env_float(
                "MHCFLURRY_AUTO_RN_POOL_SAFETY_FRACTION",
                raw_fraction,
                bounds=(0.0, 1.0),
            )
            if raw_fraction not in (None, "") else None
        )
    if per_pool_epoch_per_worker_bytes is None:
        per_pool_epoch_per_worker_bytes = env_float(
            "MHCFLURRY_AUTO_RN_POOL_PER_EPOCH_PER_WORKER_GB", "1.0",
            bounds=(0.0, None),
        ) * (1024 ** 3)
    if hard_cap is None:
        hard_cap = env_int(
            "MHCFLURRY_AUTO_RN_POOL_HARD_CAP",
            "10",
            bounds=(1, None),
        )
    from ..memory_budget import HOST_MIN_RESERVE_BYTES, usable_memory_bytes
    available_bytes = float(ram_gb) * (1024 ** 3)
    if safety_fraction is not None:
        pool_budget = available_bytes * float(safety_fraction)
    else:
        pool_budget = usable_memory_bytes(
            available_bytes,
            min_reserve_bytes=HOST_MIN_RESERVE_BYTES,
        )
        pool_budget -= (
            max(float(base_worker_gb), 0.0)
            * max(int(num_workers), 1)
            * (1024 ** 3)
        )
    per_worker_budget = max(pool_budget, 0.0) / max(int(num_workers), 1)
    by_memory = max(1, int(per_worker_budget / max(
        per_pool_epoch_per_worker_bytes, 1.0)))
    # The `num_random_negatives` and `peptide_max_length` inputs are
    # accepted for API symmetry / future extensions (e.g. variable-size
    # encodings); the empirical per-pool-epoch figure already covers them.
    del num_random_negatives, peptide_max_length
    return min(by_memory, max(1, int(hard_cap)))


def resolved_int(value, name):
    if isinstance(value, str) and value.strip().lower() == "auto":
        raise ValueError(
            "%s must be resolved to an int before use; got 'auto'" % name
        )
    return int(value)


def auto_num_jobs(num_gpus, max_workers_per_gpu):
    """Compute total fit-worker count from GPU plan.

    Returns ``num_gpus * max_workers_per_gpu`` for GPU runs, ``0`` when no
    GPUs are visible (caller decides serial vs explicit CPU pool). Treats
    ``"auto"`` ``max_workers_per_gpu`` as not-yet-resolved and raises;
    callers must resolve it first via ``auto_max_workers_per_gpu``.
    """
    if not num_gpus or int(num_gpus) <= 0:
        return 0
    max_workers_per_gpu = resolved_int(
        max_workers_per_gpu, "max_workers_per_gpu")
    return int(num_gpus) * max_workers_per_gpu


def resolve_max_workers_per_gpu(
        args, per_worker_gb=None, num_gpus=None, backend=None):
    """Resolve ``args.max_workers_per_gpu`` to an int, mutating ``args``.

    Accepts the literal string ``"auto"`` (the default) or an int. When
    ``"auto"``, calls ``auto_max_workers_per_gpu`` with the rest of the
    args' parallelism config to pick a value. Idempotent — calling
    twice on the same args is a no-op the second time.

    ``per_worker_gb`` lets workload-specific commands (e.g. calibrate,
    where cached_stages dominates per-worker VRAM at ~15 GB) override
    the train-default. Falls back to env var / the module default when
    not given.

    Returns the resolved int (also stored on ``args.max_workers_per_gpu``
    so subsequent consumers see the int).
    """
    if backend is None:
        backend = getattr(args, "backend", "auto")
    if num_gpus is None:
        num_gpus = getattr(args, "gpus", 0) or 0
    value = getattr(args, "max_workers_per_gpu", None)
    if value is None:
        value = "auto"
    if isinstance(value, str) and value.lower() == "auto":
        resolved = auto_max_workers_per_gpu(
            num_jobs=getattr(args, "num_jobs", 0),
            num_gpus=num_gpus,
            backend=backend,
            per_worker_gb=per_worker_gb,
        )
    else:
        resolved = int(value)
    args.max_workers_per_gpu = resolved
    return resolved


def num_workers_per_gpu_from_args(args):
    """Return resolved ``max_workers_per_gpu`` for model auto-sizing.

    Callers must run ``resolve_local_parallelism_args`` first so workload- and
    hardware-aware defaults have already converted the CLI sentinel ``"auto"``
    into an integer.
    """
    value = getattr(args, "max_workers_per_gpu", 1)
    if value is None:
        return 1
    if isinstance(value, str) and value.strip().lower() == "auto":
        raise ValueError(
            "max_workers_per_gpu is still 'auto'; call "
            "resolve_local_parallelism_args before using it as "
            "num_workers_per_gpu."
        )
    return resolved_int(value, "max_workers_per_gpu")


def gpu_worker_counts(jobs, devices, ceiling):
    """Count round-robin GPU workers, excluding CPU overflow."""
    if not devices:
        return []
    base, extra = divmod(min(jobs, devices * ceiling), devices)
    return [base + int(i < extra) for i in range(devices)]


def refresh_device_memory_budget(args, workers_per_gpu=None):
    """Snapshot and propagate one fixed launch-time entitlement per worker."""
    plan = getattr(args, "workload_plan", None)
    if (
            plan is None
            or plan.backend not in ("auto", "gpu")
            or int(plan.gpus) < 1):
        args.device_memory_budget_bytes = None
        return None

    available_bytes = getattr(
        args, "_device_memory_available_bytes_at_launch", None)
    if available_bytes is None:
        per_gpu = detect_free_vram_per_gpu_gb(plan.gpus)
        if per_gpu:
            available_bytes = int(min(float(value) for value in per_gpu) * GIB)
            args._device_memory_available_bytes_at_launch = available_bytes
    if available_bytes is None:
        args.device_memory_budget_bytes = None
        return None

    budget_bytes = per_worker_memory_budget_bytes(
        available_bytes,
        max(int(plan.max_workers_per_gpu if workers_per_gpu is None else workers_per_gpu), 1),
    )
    args.device_memory_budget_bytes = int(budget_bytes)
    args.workload_plan = replace(
        plan,
        device_memory_available_gb=available_bytes / GIB,
        device_memory_budget_gb=budget_bytes / GIB,
    )
    return int(budget_bytes)


def finalize_pool_plan(args, work_items=None):
    """Apply phase and task limits after worker context and probes are available."""
    plan = args.workload_plan
    peak = int((plan.device_worker_gb or 0) * GIB)
    if not peak:
        peak = int(env_float("MHCFLURRY_AUTO_MAX_WORKERS_PER_GPU_PER_WORKER_GB",
                             0.0, bounds=(0.0, None)) * GIB)
    phases = getattr(args, "phase_envelopes", None)
    if phases is None:
        # Tensor shapes alone omit the runtime, optimizer and validation peaks.
        # Only a full-phase report (or an expert density override) can pack fits.
        unmeasured = plan.workload_name in {
            WORKLOAD_AFFINITY_TRAINING, WORKLOAD_PROCESSING_TRAINING,
            WORKLOAD_AFFINITY_CALIBRATION, WORKLOAD_PRESENTATION_CALIBRATION,
        }
        phases = [PhaseResourceEnvelope(
            plan.workload_name, peak_bytes=peak,
            host_bytes=int(plan.host_worker_gb * GIB),
            provenance="analytic" if peak and not unmeasured else "unknown",
        )]
    host_gb = plan.host_memory_available_gb
    if host_gb is None:
        host_gb = plan.host_memory_total_gb
    decision = phase_concurrency(
        phases, gpu_count=plan.gpus,
        device_bytes=getattr(args, "_device_memory_available_bytes_at_launch", None),
        host_bytes=None if host_gb is None else int(host_gb * GIB),
        cpu_count=os.cpu_count(), requested_jobs=plan.num_jobs,
        requested_density=plan.max_workers_per_gpu, auto_jobs=plan.num_jobs_was_auto,
        auto_density=plan.max_workers_per_gpu_was_auto, work_items=work_items,
    )
    args.num_jobs = decision["num_jobs"]
    args.max_workers_per_gpu = decision["max_workers_per_gpu"]
    plan = replace(plan, num_jobs=args.num_jobs, max_workers_per_gpu=args.max_workers_per_gpu,
                   capacity=min(plan.capacity, args.num_jobs))
    threads, auto_threads = resolve_cpu_thread_budget(plan)
    args.cpu_threads_per_worker = threads
    args.cpu_threads_per_worker_was_auto = auto_threads
    args.workload_plan = replace(plan, cpu_threads_per_worker=threads,
                                cpu_threads_per_worker_was_auto=auto_threads)
    visible = cuda_visible_devices_from_env()
    devices = plan.gpus if visible is None else min(plan.gpus, len(visible))
    counts = gpu_worker_counts(plan.num_jobs, devices, plan.max_workers_per_gpu)
    decision["workers_by_gpu"] = counts
    decision["worker_budget_bytes"] = refresh_device_memory_budget(args, max(counts, default=0))
    available = getattr(args, "_device_memory_available_bytes_at_launch", None)
    args.worker_budgets_by_gpu = [
        per_worker_memory_budget_bytes(available, count) if available is not None and count else None
        for count in counts
    ]
    decision["worker_budgets_by_gpu"] = args.worker_budgets_by_gpu
    decision["workload"] = plan.workload_name
    decision["probe_reports"] = getattr(args, "resource_probe_reports", [])
    directory = (os.environ.get("MHCFLURRY_SIZING_DIR")
                 or getattr(args, "out_models_dir", None)
                 or getattr(args, "worker_log_dir", None))
    if plan.num_jobs:
        from .torch_compile import hoist_torchinductor_compile_threads
        hoist_torchinductor_compile_threads(args)
    if not directory and plan.workload_name.endswith("_calibration"):
        directory = getattr(args, "models_dir", None)
    if directory:
        write_sizing_decision(directory, plan.workload_name, decision)
    return decision


def resolve_local_parallelism_args(
        args,
        cap_auto_num_jobs=True,
        per_worker_gb=None,
        workload_name=WORKLOAD_GENERIC,
        workload_hints=None):
    """Resolve and normalize local parallelism arguments through the planner."""
    if getattr(args, "_local_parallelism_args_resolved", False):
        return args

    plan = plan_local_parallelism(
        args,
        workload_name=workload_name,
        workload_hints=workload_hints,
        per_worker_gb=per_worker_gb,
        cap_auto_num_jobs=cap_auto_num_jobs,
        normalize_backend=normalize_pytorch_backend,
        detect_num_cuda_devices=detect_num_cuda_devices_no_torch,
        auto_max_workers_per_gpu=auto_max_workers_per_gpu,
        auto_num_jobs=auto_num_jobs,
        resolve_dataloader_num_workers=resolve_dataloader_num_workers,
        auto_random_negative_pool_epochs=auto_random_negative_pool_epochs,
    )

    args.backend = plan.backend
    args.gpus = plan.gpus
    args.gpus_was_auto = plan.gpus_was_auto
    args.max_workers_per_gpu = plan.max_workers_per_gpu
    args.max_workers_per_gpu_was_auto = plan.max_workers_per_gpu_was_auto
    args.num_jobs = plan.num_jobs
    args.num_jobs_was_auto = plan.num_jobs_was_auto
    args.dataloader_num_workers = plan.dataloader_num_workers
    args.dataloader_num_workers_was_auto = plan.dataloader_num_workers_was_auto
    args.random_negative_pool_epochs = plan.random_negative_pool_epochs
    args.random_negative_pool_epochs_was_auto = (
        plan.random_negative_pool_epochs_was_auto
    )
    (
        cpu_threads_per_worker,
        cpu_threads_per_worker_was_auto,
    ) = resolve_cpu_thread_budget(plan)
    plan = replace(
        plan,
        cpu_threads_per_worker=cpu_threads_per_worker,
        cpu_threads_per_worker_was_auto=cpu_threads_per_worker_was_auto,
    )
    args.cpu_threads_per_worker = cpu_threads_per_worker
    args.cpu_threads_per_worker_was_auto = (
        cpu_threads_per_worker_was_auto
    )
    args.workload_plan = plan
    refresh_device_memory_budget(args)
    plan = args.workload_plan

    if plan.num_jobs == 0 and not getattr(args, "cluster_parallelism", False):
        # Serial commands execute the work function directly in this process,
        # so worker_init never gets a chance to configure backend or resize
        # native/PyTorch pools that were initialized before planning ran.
        applied_threads = None
        if cpu_threads_per_worker_was_auto:
            from .worker_runtime import configure_worker_cpu_threads
            applied_threads = configure_worker_cpu_threads(
                cpu_threads_per_worker,
                auto_owned=True,
            )
        configure_pytorch(backend=plan.backend, num_threads=applied_threads)

    # Promote orchestrator-owned tuning knobs from CLI to env so the
    # existing call sites (pytorch_training.maybe_compile_network,
    # configure_matmul_precision, class1_training._timing_enabled,
    # hoist_torchinductor_compile_threads) read a single source of truth.
    # Auto -> leave env untouched (preserves backward-compat for env-only
    # deploys); explicit CLI value -> overrides env. Workers inherit
    # via the multiprocessing fork done after this resolver runs.
    if plan.torch_compile in ("0", "1"):
        os.environ["MHCFLURRY_TORCH_COMPILE"] = plan.torch_compile
    if plan.torch_compile_loss in ("0", "1"):
        os.environ["MHCFLURRY_TORCH_COMPILE_LOSS"] = plan.torch_compile_loss
    if plan.matmul_precision != "none":
        os.environ["MHCFLURRY_MATMUL_PRECISION"] = plan.matmul_precision
    if plan.enable_timing:
        os.environ["MHCFLURRY_ENABLE_TIMING"] = "1"

    # Preflight: compare the resolved plan against measured machine capacity
    # (per-GPU free VRAM, available RAM, CPU count) and warn when we are below
    # a safe operating range, so a future OOM/contention is diagnosable.
    preflight = capacity_warnings(
        workload_name=plan.workload_name,
        backend=plan.backend,
        gpus=plan.gpus,
        num_jobs=plan.num_jobs,
        per_gpu_free_vram_gb=detect_free_vram_per_gpu_gb(plan.gpus),
        device_worker_gb=plan.device_worker_gb,
        available_ram_gb=(
            plan.host_memory_available_gb
            if plan.host_memory_available_gb is not None
            else plan.host_memory_total_gb
        ),
        host_worker_gb=plan.host_worker_gb,
        cpu_count=os.cpu_count(),
    )
    for warning in list(plan.warnings) + preflight:
        print("Local parallelism:", warning, file=sys.stderr)
    from .torch_compile import hoist_torchinductor_compile_threads
    from ..workload_planning import (
        WORKLOAD_AFFINITY_INFERENCE,
        WORKLOAD_PRESENTATION_INFERENCE,
        WORKLOAD_PROCESSING_INFERENCE,
    )
    hoist_torchinductor_compile_threads(args)
    if plan.workload_name in (
        WORKLOAD_AFFINITY_INFERENCE,
        WORKLOAD_PRESENTATION_INFERENCE,
        WORKLOAD_PROCESSING_INFERENCE,
    ):
        logging.info("Local workload plan: %s", plan)
    else:
        print("Local workload plan:", plan, file=sys.stderr)
    args._local_parallelism_args_resolved = True
    if plan.num_jobs == 0 and not getattr(args, "cluster_parallelism", False):
        finalize_pool_plan(args, dict(plan.hints).get("num_work_items"))
    return args


def resolve_cpu_threads_per_worker(plan, cpu_count=None):
    """Set unset BLAS/OpenMP thread env vars from the final worker plan."""
    threads, _was_auto = resolve_cpu_thread_budget(plan, cpu_count=cpu_count)
    return threads


def resolve_cpu_thread_budget(plan, cpu_count=None):
    """Resolve native threads per fit worker and environment ownership.

    A uniform runtime resize is safe only when all supported environment
    variables are unset or were written by an earlier mhcflurry auto pass.
    Any caller-owned value makes the environment authoritative; the numeric
    auto estimate is still recorded for diagnostics but must not be applied
    to loaded native or PyTorch pools.
    """
    if cpu_count is None:
        cpu_count = os.cpu_count() or 1
    fit_workers = max(int(plan.num_jobs), 1)
    reserved = 2 + fit_workers * int(plan.dataloader_num_workers)
    available = max(int(cpu_count) - reserved, fit_workers)
    per_worker = max(1, available // fit_workers)
    auto_owned = True
    for name in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        marker = "MHCFLURRY_%s_AUTO" % name
        marker_value = os.environ.get(marker)
        current_value = os.environ.get(name)
        # Record the exact value written by the auto planner. A boolean marker
        # is insufficient: after an earlier auto pass, a caller can replace
        # OMP_NUM_THREADS while the inherited marker remains in the
        # environment. Treat the value as auto-owned only while it still
        # matches what MHCflurry wrote.
        marker_matches = (
            marker_value is not None and marker_value == current_value
        )
        if current_value is None or marker_matches:
            os.environ[name] = str(per_worker)
            os.environ[marker] = str(per_worker)
        else:
            auto_owned = False
    logging.info(
        "CPU thread budget: %d thread(s)/fit-worker "
        "(cpus=%d, fit_workers=%d, dataloader_workers=%d, source=%s)",
        per_worker,
        int(cpu_count),
        fit_workers,
        int(plan.dataloader_num_workers),
        "auto" if auto_owned else "environment",
    )
    return per_worker, auto_owned


def refine_local_parallelism_from_warmup(args, reports):
    """Tighten an automatic plan using representative warmup measurements.

    The analytic estimate remains the floor because a one-batch warmup does
    not contain a full resident dataset or validation. Measured CUDA reserved
    memory and process peak RSS can only increase the estimated working set and
    reduce automatic concurrency. Explicit ``--num-jobs`` and
    ``--max-workers-per-gpu`` values are never changed.
    """
    reports = [report for report in (reports or []) if report]
    plan = getattr(args, "workload_plan", None)
    if plan is None or not reports:
        return args

    gib = float(1 << 30)
    device_values = [
        max(
            int(report.get("driver_peak_bytes") or 0),
            int(report.get("cuda_process_peak_estimate_bytes") or 0),
            int(report.get("cuda_peak_allocated_bytes") or 0),
            int(report.get("cuda_peak_reserved_bytes") or 0),
        ) / gib
        for report in reports
        if (
            report.get("driver_peak_bytes") is not None
            or report.get("cuda_peak_allocated_bytes") is not None
            or report.get("cuda_peak_reserved_bytes") is not None
            or report.get("cuda_process_peak_estimate_bytes") is not None
        )
    ]
    host_values = [
        int(report["host_peak_rss_bytes"]) / gib
        for report in reports
        if report.get("host_peak_rss_bytes") is not None
    ]
    device_peak_gb = max(device_values) if device_values else None
    host_peak_gb = max(host_values) if host_values else None

    # Peak counters are exact for the representative step; the margin covers
    # later allocator fragmentation and small input-shape differences.
    measured_device_worker_gb = (
        device_peak_gb * 1.15 if device_peak_gb is not None else None
    )
    # RUSAGE_SELF measures only the warmed fit worker. Production also starts
    # DataLoader children, so retain their analytic allowance when the
    # measured main-process RSS becomes the binding estimate.
    measured_host_worker_gb = (
        host_peak_gb * 1.10
        + int(plan.dataloader_num_workers) * HOST_RAM_PER_DATALOADER_CHILD_GB
        if host_peak_gb is not None else None
    )
    device_candidates = [
        value for value in (
            plan.device_worker_gb,
            measured_device_worker_gb,
        ) if value is not None
    ]
    host_candidates = [
        value for value in (
            plan.host_worker_gb,
            measured_host_worker_gb,
        ) if value is not None
    ]
    device_worker_gb = (
        max(device_candidates) if device_candidates else None
    )
    host_worker_gb = max(host_candidates) if host_candidates else 0.0

    new_mwpg = int(plan.max_workers_per_gpu)
    if (
            plan.max_workers_per_gpu_was_auto
            and plan.gpus > 0
            and device_worker_gb is not None):
        launch_available_bytes = getattr(
            args, "_device_memory_available_bytes_at_launch", None)
        if launch_available_bytes is not None:
            measured_mwpg = memory_worker_capacity(
                launch_available_bytes / GIB,
                device_worker_gb,
            )
        else:
            measured_mwpg = auto_max_workers_per_gpu(
                num_jobs="auto",
                num_gpus=plan.gpus,
                backend=plan.backend,
                per_worker_gb=device_worker_gb,
            )
        new_mwpg = min(new_mwpg, int(measured_mwpg))

    new_num_jobs = int(plan.num_jobs)
    if plan.num_jobs_was_auto and new_num_jobs > 0 and plan.gpus > 0:
        new_num_jobs = min(new_num_jobs, plan.gpus * new_mwpg)
    host_cap = plan.host_memory_num_jobs_cap
    if (
            plan.host_memory_available_gb is not None
            or plan.host_memory_total_gb is not None):
        host_cap = host_memory_num_jobs_cap(
            {
                "available_gb": plan.host_memory_available_gb,
                "total_gb": plan.host_memory_total_gb,
            },
            host_worker_gb,
        )
        if (
                plan.num_jobs_was_auto
                and host_cap is not None
                and new_num_jobs > 0):
            new_num_jobs = min(new_num_jobs, int(host_cap))
            if plan.max_workers_per_gpu_was_auto and plan.gpus > 0:
                new_mwpg = min(
                    new_mwpg,
                    max(1, (new_num_jobs + plan.gpus - 1) // plan.gpus),
                )

    changed = (
        new_mwpg != plan.max_workers_per_gpu
        or new_num_jobs != plan.num_jobs
    )
    refined = replace(
        plan,
        max_workers_per_gpu=new_mwpg,
        num_jobs=new_num_jobs,
        capacity=(
            min(new_num_jobs, plan.gpus * new_mwpg)
            if new_num_jobs > 0 and plan.gpus > 0 else plan.capacity
        ),
        device_worker_gb=device_worker_gb,
        host_worker_gb=host_worker_gb,
        host_memory_num_jobs_cap=host_cap,
        warmup_device_peak_gb=device_peak_gb,
        warmup_host_peak_gb=host_peak_gb,
    )
    (
        cpu_threads_per_worker,
        cpu_threads_per_worker_was_auto,
    ) = resolve_cpu_thread_budget(refined)
    refined = replace(
        refined,
        cpu_threads_per_worker=cpu_threads_per_worker,
        cpu_threads_per_worker_was_auto=cpu_threads_per_worker_was_auto,
    )
    args.workload_plan = refined
    args.max_workers_per_gpu = new_mwpg
    args.num_jobs = new_num_jobs
    args.cpu_threads_per_worker = cpu_threads_per_worker
    args.cpu_threads_per_worker_was_auto = (
        cpu_threads_per_worker_was_auto
    )
    refresh_device_memory_budget(args)
    refined = args.workload_plan
    if (
            refined.warmup_device_peak_gb is not None
            and refined.device_memory_budget_gb is not None
            and refined.warmup_device_peak_gb
            > refined.device_memory_budget_gb):
        warning = (
            "observed device peak (%.1f GB) exceeds the %.1f GB "
            "per-worker entitlement on the smallest GPU; the resolved "
            "concurrency cannot accommodate the measured workload without "
            "elastic batch shrink or OOM."
            % (
                refined.warmup_device_peak_gb,
                refined.device_memory_budget_gb,
            )
        )
        if warning not in refined.warnings:
            refined = replace(
                refined,
                warnings=refined.warnings + (warning,),
            )
            args.workload_plan = refined
            print("Local parallelism:", warning, file=sys.stderr)
    if changed:
        print(
            "Warmup memory calibration tightened local parallelism: %s" % (
                refined,),
            file=sys.stderr,
        )
    else:
        print(
            "Concurrency after probe refinement: %s" % (
                refined,),
            file=sys.stderr,
        )
    return args


def refine_local_parallelism_from_spawn_context(
        args, context_bytes, memory=None):
    """Cap automatic spawn workers using the loaded per-process context.

    Spawn serializes the full worker initializer context into every process,
    unlike fork's copy-on-write inheritance. Input files may be compressed, so
    their on-disk size is not a reliable host-RAM estimate. This refinement is
    deliberately performed after the dataset/model context has been loaded but
    before any workers start.
    """
    plan = getattr(args, "workload_plan", None)
    if plan is None or int(getattr(args, "num_jobs", 0) or 0) <= 0:
        return args
    context_bytes = int(context_bytes)
    if context_bytes < 0:
        raise ValueError("context_bytes must be non-negative")
    if not context_bytes:
        return args
    if memory is None:
        memory = system_memory_info_gb()
    available_gb = available_or_total_memory_gb(memory)
    if available_gb is None:
        return args

    # Deep object-size accounting captures resident array/string payloads. The
    # multiplier covers pickle reconstruction, indexes, allocator overhead,
    # and transient copies while the child imports its runtime. The runtime
    # floor prevents a tiny context from erasing the workload profile's normal
    # Python/torch allowance.
    context_gb = context_bytes / float(1 << 30)
    context_host_worker_gb = (
        1.0
        + context_gb * 1.5
        + int(plan.dataloader_num_workers)
        * HOST_RAM_PER_DATALOADER_CHILD_GB
    )
    host_worker_gb = max(float(plan.host_worker_gb), context_host_worker_gb)
    host_cap = host_memory_num_jobs_cap(memory, host_worker_gb)
    usable_host_gb = usable_memory_bytes(
        float(available_gb) * (1 << 30),
        min_reserve_bytes=HOST_MIN_RESERVE_BYTES,
    ) / float(1 << 30)
    # The generic host-cap helper deliberately returns at least one worker so
    # GPU planning can attempt a minimally viable launch. Spawn is different:
    # the parent already owns the loaded context, and starting even one child
    # makes another full copy. If the safe remaining budget cannot hold that
    # copy, execute serially in the parent instead of forcing a likely OOM.
    if usable_host_gb < host_worker_gb:
        host_cap = 0
    warnings = list(plan.warnings)
    new_num_jobs = int(plan.num_jobs)
    new_mwpg = int(plan.max_workers_per_gpu)
    host_cap_applied = False
    if (
            host_cap is not None
            and plan.num_jobs_was_auto
            and new_num_jobs > int(host_cap)):
        host_cap_applied = True
        warnings.append(
            "auto num_jobs capped from %d to %d by loaded spawn context "
            "(%.1f GB available from %s, %.1f GB context, %.1f GB/worker)" % (
                new_num_jobs,
                int(host_cap),
                float(available_gb),
                memory.get("source", "unknown"),
                context_gb,
                host_worker_gb,
            )
        )
        new_num_jobs = int(host_cap)
        if plan.max_workers_per_gpu_was_auto and plan.gpus > 0:
            new_mwpg = min(
                new_mwpg,
                max(1, (new_num_jobs + plan.gpus - 1) // plan.gpus),
            )
    elif (
            host_cap is not None
            and not plan.num_jobs_was_auto
            and new_num_jobs > int(host_cap)):
        warnings.append(
            "explicit num_jobs=%d exceeds loaded spawn-context host-memory "
            "estimate %d; honoring CLI override" % (new_num_jobs, host_cap)
        )

    refined = replace(
        plan,
        max_workers_per_gpu=new_mwpg,
        num_jobs=new_num_jobs,
        capacity=(
            new_num_jobs
            if host_cap_applied
            else plan.capacity
        ),
        host_worker_gb=host_worker_gb,
        host_memory_total_gb=memory.get("total_gb"),
        host_memory_available_gb=memory.get("available_gb"),
        host_memory_source=memory.get("source", "unknown"),
        host_memory_num_jobs_cap=host_cap,
        warnings=tuple(warnings),
    )
    (
        cpu_threads_per_worker,
        cpu_threads_per_worker_was_auto,
    ) = resolve_cpu_thread_budget(refined)
    refined = replace(
        refined,
        cpu_threads_per_worker=cpu_threads_per_worker,
        cpu_threads_per_worker_was_auto=cpu_threads_per_worker_was_auto,
    )
    args.workload_plan = refined
    args.max_workers_per_gpu = new_mwpg
    args.num_jobs = new_num_jobs
    args.cpu_threads_per_worker = cpu_threads_per_worker
    args.cpu_threads_per_worker_was_auto = cpu_threads_per_worker_was_auto
    refresh_device_memory_budget(args)
    refined = args.workload_plan
    if new_num_jobs == 0 and int(plan.num_jobs) > 0:
        # Commands decide between their serial and parallel branches
        # immediately after this late, context-aware refinement. Apply the
        # backend and runtime limit here because no worker initializer will run.
        from .worker_runtime import configure_worker_cpu_threads
        applied_threads = configure_worker_cpu_threads(
            cpu_threads_per_worker,
            auto_owned=cpu_threads_per_worker_was_auto,
        )
        configure_pytorch(
            backend=refined.backend,
            num_threads=applied_threads,
        )
    if refined != plan:
        print(
            "Loaded spawn-context memory refinement: %s" % refined,
            file=sys.stderr,
        )
    return args


def apply_random_negative_pool_epochs_to_work_items(
        work_items, pool_epochs, *, log=None):
    """Inject ``random_negative_pool_epochs`` into every work item's hyperparameters.

    Parallel to ``apply_dataloader_num_workers_to_work_items``: the orchestrator
    chooses an auto value once at startup (or honors the CLI int) and writes it
    into every per-work-item hyperparameter dict. fit() reads it from
    ``self.hyperparameters['random_negative_pool_epochs']`` when constructing
    its ``RandomNegativesPool``.

    Parameters
    ----------
    work_items : list of dict
        Each dict has a ``hyperparameters`` sub-dict.
    pool_epochs : int
        The resolved value from ``resolve_local_parallelism_args`` (>= 1).
    log : callable, optional
        Logging hook. Defaults to ``print``.
    """
    if log is None:
        log = print
    pool_epochs_int = int(pool_epochs)
    overridden = 0
    for item in work_items:
        hp = item.get("hyperparameters")
        if hp is None:
            continue
        prev = hp.get("random_negative_pool_epochs")
        hp["random_negative_pool_epochs"] = pool_epochs_int
        if prev is None or int(prev) != pool_epochs_int:
            overridden += 1
    log(
        "apply_random_negative_pool_epochs_to_work_items: set %d/%d items to "
        "random_negative_pool_epochs=%d (overridden=%d)" % (
            len(work_items), len(work_items), pool_epochs_int, overridden,
        )
    )


def apply_dataloader_num_workers_to_work_items(work_items, num_workers, *, log=None):
    """Inject ``dataloader_num_workers`` into every work item's hyperparameters.

    Writes the resolved value into affinity work-item hyperparameters. It is
    consumed by streaming pretraining; in-memory affinity fitting ignores it.
    Processing models do not use this affinity DataLoader hyperparameter.

    Parameters
    ----------
    work_items : list of dict
        Each dict has a ``hyperparameters`` sub-dict (the canonical shape
        produced by ``train_pan_allele_models_command`` /
        ``train_allele_specific_models_command``).
    num_workers : int
        The resolved value from
        ``resolve_local_parallelism_args``. Use 0 to force in-process
        batching (no prefetch children).
    log : callable, optional
        Logging hook for the human-readable summary. Defaults to ``print``.
    """
    if log is None:
        log = print
    overridden = 0
    for item in work_items:
        hp = item.get("hyperparameters")
        if hp is None:
            continue
        prev = hp.get("dataloader_num_workers")
        hp["dataloader_num_workers"] = int(num_workers)
        if prev is None or int(prev) != int(num_workers):
            overridden += 1
    log(
        "apply_dataloader_num_workers_to_work_items: set %d/%d items to "
        "dataloader_num_workers=%d (overridden=%d)" % (
            len(work_items), len(work_items), int(num_workers), overridden,
        )
    )


def apply_resolved_training_hyperparameters_to_work_items(
        work_items, args, *, log=None):
    """Inject resolved per-model training knobs into work item hyperparameters.

    ``resolve_local_parallelism_args`` owns hardware-dependent CLI resolution.
    Trainers should call this once after constructing work items so pan-allele,
    allele-specific, and future affinity trainers all persist the same resolved
    settings in component-model hyperparameters.
    """
    if getattr(args, "dataloader_num_workers", None) is not None:
        apply_dataloader_num_workers_to_work_items(
            work_items, int(args.dataloader_num_workers), log=log,
        )
    if getattr(args, "random_negative_pool_epochs", None) is not None:
        apply_random_negative_pool_epochs_to_work_items(
            work_items, int(args.random_negative_pool_epochs), log=log,
        )
