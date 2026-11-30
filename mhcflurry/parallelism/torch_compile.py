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

"""Torch compile environment and cache-warmup helpers."""

import os
import sys
import time

from ..common import normalize_pytorch_backend
from ..memory_budget import per_worker_memory_budget_bytes
from ..workload_planning import env_int
from .planning import (
    refine_local_parallelism_from_warmup,
    resolve_local_parallelism_args,
)
from .worker_pool import worker_pool_with_gpu_assignments
from .worker_runtime import call_wrapped_kwargs


_INDUCTOR_THREAD_HARD_CAP = 16
_INDUCTOR_WARMUP_THREAD_HARD_CAP = 64
WORKER_CONTEXT = {}


def _run_resource_probe_item(work_function, work_item):
    """Run one resource probe using data installed once in this process."""
    item = dict(work_item)
    if "constant_data" not in item and "constant_data" in WORKER_CONTEXT:
        item["constant_data"] = WORKER_CONTEXT["constant_data"]
    return call_wrapped_kwargs(work_function, item)


def _torch_compile_enabled():
    return os.environ.get("MHCFLURRY_TORCH_COMPILE", "0") == "1"


def _auto_torchinductor_compile_threads(num_jobs, phase="production"):
    """Return auto-sized Inductor compile helper count for this phase."""
    cpu_count_ = os.cpu_count() or 1
    if phase == "warmup":
        threads = min(cpu_count_, _INDUCTOR_WARMUP_THREAD_HARD_CAP)
        cap_name = "MHCFLURRY_TORCHINDUCTOR_WARMUP_COMPILE_THREADS_CAP"
    else:
        threads = min(
            _INDUCTOR_THREAD_HARD_CAP,
            max(1, cpu_count_ // max(int(num_jobs), 1)),
        )
        cap_name = "MHCFLURRY_TORCHINDUCTOR_COMPILE_THREADS_CAP"
    raw_cap = os.environ.get(cap_name)
    if raw_cap not in (None, ""):
        threads = min(
            threads,
            env_int(cap_name, raw_cap, bounds=(1, None)),
        )
    return max(1, threads)


def _compile_threads_env_is_auto_owned():
    current = os.environ.get("TORCHINDUCTOR_COMPILE_THREADS")
    if current == "auto":
        return True
    marker = os.environ.get("MHCFLURRY_TORCHINDUCTOR_COMPILE_THREADS_AUTO")
    if not marker:
        return False
    auto_value = os.environ.get(
        "MHCFLURRY_TORCHINDUCTOR_COMPILE_THREADS_AUTO_VALUE"
    )
    if auto_value is not None:
        return current == auto_value
    return current in (None, "", marker)


def _set_auto_torchinductor_compile_threads(num_jobs, phase="production"):
    """Set ``TORCHINDUCTOR_COMPILE_THREADS`` to the auto value."""
    threads = _auto_torchinductor_compile_threads(num_jobs, phase=phase)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = str(threads)
    os.environ["MHCFLURRY_TORCHINDUCTOR_COMPILE_THREADS_AUTO"] = "1"
    os.environ["MHCFLURRY_TORCHINDUCTOR_COMPILE_THREADS_AUTO_VALUE"] = (
        str(threads)
    )
    return threads


def _compile_threads_num_jobs(num_jobs):
    if num_jobs is None:
        return 1
    if isinstance(num_jobs, str) and num_jobs.strip().lower() == "auto":
        return 1
    return max(int(num_jobs), 1)


def resolve_torchinductor_compile_threads_env(num_jobs=1, phase="production"):
    """Ensure ``TORCHINDUCTOR_COMPILE_THREADS`` is parseable by PyTorch.

    MHCflurry launchers accept ``TORCHINDUCTOR_COMPILE_THREADS=auto`` as an
    orchestrator-owned sentinel so each command can size the Inductor compiler
    helper pool after it knows its local worker count. PyTorch itself does not
    accept that sentinel: Inductor parses the env var with ``int(...)``.

    This helper is for entry points that do not run the full local-parallelism
    resolver before importing or spawning PyTorch work. It leaves unset and
    user-pinned integer values alone, clears empty-string values that would
    crash Inductor's ``int(...)`` parser, resolves orchestrator-owned ``auto``
    to a numeric value, and fails early on other invalid values with a clearer
    message than the downstream Inductor traceback.
    """
    value = os.environ.get("TORCHINDUCTOR_COMPILE_THREADS")
    if value is None:
        return None
    if value == "":
        os.environ.pop("TORCHINDUCTOR_COMPILE_THREADS", None)
        return None
    if _compile_threads_env_is_auto_owned():
        return _set_auto_torchinductor_compile_threads(
            num_jobs=_compile_threads_num_jobs(num_jobs),
            phase=phase,
        )
    try:
        int(value)
    except (TypeError, ValueError):
        raise ValueError(
            "TORCHINDUCTOR_COMPILE_THREADS must be an integer or the "
            "MHCflurry-owned sentinel 'auto'; got %r" % (value,)
        )
    return int(value)


def configure_cluster_worker_torch_compile_threads():
    """Auto-size Inductor helper threads inside one cluster worker process.

    Cluster parallelism submits each work item as its own process, often on
    different nodes. We therefore do not try to share a compile cache across
    the cluster. Each worker process still needs the same local policy: if
    compile is enabled and ``TORCHINDUCTOR_COMPILE_THREADS`` is unset or
    ``auto``, pick a numeric value on that machine before the first
    ``torch.compile`` call.

    If a scheduler packs several mhcflurry work items onto one node, set
    ``MHCFLURRY_CLUSTER_WORKERS_PER_NODE`` so the auto value is divided across
    those co-resident compiler processes. Otherwise the default assumes one
    work process owns its scheduler CPU allocation.
    """
    if not _torch_compile_enabled():
        resolve_torchinductor_compile_threads_env(num_jobs=1)
        return
    if os.environ.get("TORCHINDUCTOR_COMPILE_THREADS") not in (None, "") and not (
            _compile_threads_env_is_auto_owned()):
        resolve_torchinductor_compile_threads_env(num_jobs=1)
        return
    workers_per_node = env_int(
        "MHCFLURRY_CLUSTER_WORKERS_PER_NODE", "1",
        bounds=(1, None),
    )
    threads = _set_auto_torchinductor_compile_threads(
        num_jobs=max(workers_per_node, 1),
        phase="production",
    )
    print(
        "torch.compile: cluster worker auto-set "
        "TORCHINDUCTOR_COMPILE_THREADS=%d "
        "(MHCFLURRY_CLUSTER_WORKERS_PER_NODE=%d)" % (
            threads, workers_per_node,
        ),
        file=sys.stderr,
    )


def hoist_torchinductor_compile_threads(args, phase="production"):
    """Auto-size ``TORCHINDUCTOR_COMPILE_THREADS`` for local training.

    ``torch.compile`` (when enabled via ``MHCFLURRY_TORCH_COMPILE=1``)
    spins up an inductor compile worker pool that defaults to
    ``os.cpu_count()`` threads. With N fit() workers each running their own
    compile pool, that multiplies into an oversubscribed compile storm. The
    production phase uses an auto value derived from available cores and the
    worker count; the warmup phase uses a larger value because only one worker
    is compiling.

    The orchestrator owns "how many workers will exist", so it owns
    the env knob too: set once before forking, every worker inherits.
    Skips the hoist when the user has already pinned the value or when
    ``MHCFLURRY_TORCH_COMPILE`` isn't on. Cluster workers running on
    other hosts must size themselves locally; see
    ``configure_cluster_worker_torch_compile_threads``.

    Lives here (not in any one ``train_*_command`` module) so processing,
    allele-specific, and any future train command can call it the same
    way.
    """
    if not _torch_compile_enabled():
        # No compile = no compile pool to size, but still normalize any
        # inherited MHCflurry-owned sentinel before a worker imports PyTorch.
        resolve_torchinductor_compile_threads_env(
            num_jobs=getattr(args, "num_jobs", 1),
            phase=phase,
        )
        return
    auto_owned = _compile_threads_env_is_auto_owned()
    if os.environ.get("TORCHINDUCTOR_COMPILE_THREADS") not in (None, "") and not auto_owned:
        # User pinned explicitly; don't second-guess.
        resolve_torchinductor_compile_threads_env(
            num_jobs=getattr(args, "num_jobs", 1),
            phase=phase,
        )
        print(
            "torch.compile: TORCHINDUCTOR_COMPILE_THREADS=%s "
            "(user-pinned, orchestrator hoist skipped)"
            % os.environ["TORCHINDUCTOR_COMPILE_THREADS"],
            file=sys.stderr,
        )
        return
    num_jobs = _compile_threads_num_jobs(getattr(args, "num_jobs", 1))
    cpu_count_ = os.cpu_count() or 1
    threads = _auto_torchinductor_compile_threads(num_jobs, phase=phase)
    if (
            auto_owned
            and os.environ.get("TORCHINDUCTOR_COMPILE_THREADS") == str(threads)):
        return
    _set_auto_torchinductor_compile_threads(num_jobs, phase=phase)
    print(
        "torch.compile: hoisted TORCHINDUCTOR_COMPILE_THREADS=%d "
        "(phase=%s, num_jobs=%d, cpu_count=%d)" % (
            threads, phase, num_jobs, cpu_count_,
        ),
        file=sys.stderr,
    )

def _resource_probe_key(hyperparameters):
    """Distinguish all configured architectures, including newly added options."""
    import json
    return json.dumps(hyperparameters, sort_keys=True)


def run_single_worker_resource_probe(
        args,
        work_items,
        work_function,
        constant_data=None):
    """Measure one real peak phase for every resource-distinct architecture.

    The command's ``resource_probe_only`` path must exercise its true resident
    data, configured minibatch, and validation phase for one bounded epoch.
    The single spawned worker records process-level CUDA memory (including the
    context), allocator peaks, and host RSS. Those observations may only tighten
    automatic concurrency before the production pool starts.

    When torch.compile is enabled the same pass also primes its on-disk cache;
    resource safety is intentionally independent of compile being enabled.

    ``work_items`` is not mutated: every task still runs in production.

    Returns ``None`` when skipped, otherwise the number of unique
    architectures warmed.
    """
    if not work_items:
        return None
    from .phase_resources import PhaseResourceEnvelope
    args.phase_envelopes = [PhaseResourceEnvelope("training")]
    resolve_local_parallelism_args(args)
    if getattr(args, "cluster_parallelism", False):
        return None
    if int(getattr(args, "num_jobs", 0) or 0) == 0:
        return None
    if os.environ.get("MHCFLURRY_RESOURCE_PROBE", "1") == "0":
        return None
    compile_enabled = _torch_compile_enabled()

    backend = normalize_pytorch_backend(getattr(args, "backend", "auto") or "auto")
    if backend in ("cpu", "mps") or not getattr(args, "gpus", 0):
        return None

    representatives = {}
    folds = (constant_data or {}).get("folds_df")
    fold_sizes = folds.sum().to_dict() if folds is not None else {}
    for item in work_items:
        hp = item.get("hyperparameters") or {}
        key = _resource_probe_key(hp)
        size = fold_sizes.get("fold_%s" % item.get("fold_num"), 0)
        if key not in representatives or size > representatives[key][0]:
            representatives[key] = (size, item)
    unique_warmup_items = [item for _, item in representatives.values()]

    if not unique_warmup_items:
        return None

    print(
        "Resource probe: measuring %d resource-distinct architecture(s) "
        "of %d work items (full residency + train + validation, "
        "single-worker phase%s)" % (
            len(unique_warmup_items), len(work_items),
            "; also priming torch.compile cache" if compile_enabled else "",
        ),
        file=sys.stderr,
    )

    explicit_threads = compile_enabled and (
        os.environ.get("TORCHINDUCTOR_COMPILE_THREADS") not in (None, "")
        and not _compile_threads_env_is_auto_owned()
    )
    if compile_enabled and not explicit_threads:
        threads = _set_auto_torchinductor_compile_threads(
            num_jobs=1, phase="warmup"
        )
        print(
            "Resource probe: TORCHINDUCTOR_COMPILE_THREADS=%d "
            "(single-worker codegen phase)" % threads,
            file=sys.stderr,
        )

    warmup_pool = None
    reports = []
    try:
        # The probe is the only GPU worker in this phase. Give it the full
        # launch-time usable envelope so it measures the requested production
        # minibatch and validation peak instead of inheriting (and potentially
        # shrinking to) the preliminary N-worker slice we are validating.
        launch_available_bytes = getattr(
            args, "_device_memory_available_bytes_at_launch", None)
        probe_device_budget_bytes = (
            per_worker_memory_budget_bytes(launch_available_bytes, 1)
            if launch_available_bytes is not None
            else None
        )
        warmup_pool = worker_pool_with_gpu_assignments(
            num_jobs=1,
            num_gpus=1 if int(getattr(args, "gpus", 0) or 0) > 0 else 0,
            backend=backend,
            # This phase intentionally has one resident GPU worker. Keep the
            # advertised co-resident count consistent with the full launch
            # entitlement above; otherwise runtime batch sizing divides the
            # probe's budget by the preliminary production density again.
            max_workers_per_gpu=1,
            device_memory_budget_bytes=probe_device_budget_bytes,
            max_tasks_per_worker=len(unique_warmup_items) + 1,
            worker_log_dir=getattr(args, "worker_log_dir", None),
            cpu_threads_per_worker=getattr(
                args, "cpu_threads_per_worker", None),
            cpu_threads_per_worker_was_auto=getattr(
                args, "cpu_threads_per_worker_was_auto", True),
            # Spawn (not fork) for parity with the production pools below;
            # forked CUDA workers break if the parent has touched CUDA.
            start_method="spawn",
            worker_context_module=(__name__ if constant_data is not None else None),
            worker_context_data=(
                {"constant_data": constant_data}
                if constant_data is not None else None
            ),
        )
        warmup_started_at = time.time()
        for warmup_item in unique_warmup_items:
            item_for_worker = dict(warmup_item)
            item_for_worker["resource_probe_only"] = True
            report = warmup_pool.apply(
                _run_resource_probe_item, (work_function, item_for_worker)
            )
            reports.append(report or {})
        warmup_pool.close()
        warmup_pool.join()
        warmup_pool = None
        print(
            "Resource probe: completed %d architecture probe(s) in "
            "%.1f sec." % (
                len(unique_warmup_items), time.time() - warmup_started_at,
            ),
            file=sys.stderr,
        )
        args.resource_probe_reports = reports
        refine_local_parallelism_from_warmup(args, reports)
        envelopes = []
        for item, report in zip(unique_warmup_items, reports, strict=True):
            report["work_item"] = item.get("work_item_name", "training")
            report["hyperparameters"] = item.get("hyperparameters", {})
            measured = bool(report.get("full_phase") and report.get("driver_samples")
                            and report.get("driver_peak_bytes")
                            and not report.get("driver_missing_samples")
                            and "cuda_error" not in report
                            and report.get("cuda_peak_allocated_bytes")
                            and report.get("cuda_peak_reserved_bytes")
                            and report.get("cuda_process_peak_estimate_bytes"))
            peak = max(report.get("driver_peak_bytes", 0),
                       report.get("cuda_process_peak_estimate_bytes") or 0)
            envelopes.append(PhaseResourceEnvelope(
                item.get("work_item_name", "training"),
                resident_bytes=int(report.get("driver_resident_bytes") or 0) if measured else 0,
                peak_bytes=int(peak * 1.15) if measured else 0,
                host_bytes=int(report.get("host_peak_rss_bytes") or 0),
                provenance="measured" if measured else "unknown",
            ))
        args.phase_envelopes = envelopes
    finally:
        if warmup_pool is not None:
            warmup_pool.terminate()
            warmup_pool.join()
        if compile_enabled:
            hoist_torchinductor_compile_threads(args, phase="production")

    return len(unique_warmup_items)
