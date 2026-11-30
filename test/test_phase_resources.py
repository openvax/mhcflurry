"""Phase and pool invariants, including the observed rc20 validation OOM."""

import json
from argparse import Namespace

import pytest

from mhcflurry.parallelism import worker_pool
from mhcflurry.parallelism.phase_resources import PhaseResourceEnvelope, phase_concurrency


GIB = 1 << 30


def decision(phases, **overrides):
    options = dict(gpu_count=4, device_bytes=int(39.49 * GIB), host_bytes=512 * GIB,
                   cpu_count=128, requested_jobs=48, requested_density=12,
                   auto_jobs=True, auto_density=True)
    return phase_concurrency(phases, **dict(options, **overrides))


def test_rc20_process_peaks_limit_concurrency():
    # workflow 20260820T233755Z-91091, affinity/train.log (GPU 0).
    # Allocation failed requesting 756 MiB with 606.94 MiB available.
    observed_gib = [3.38, 3.38, 2.72, 2.85, 3.15, 2.91,
                    3.38, 4.08, 3.07, 3.15, 3.38, 3.38]
    validation = PhaseResourceEnvelope("validation", peak_bytes=round(max(observed_gib) * GIB),
                                       provenance="measured")
    warmup = PhaseResourceEnvelope("compile", peak_bytes=round(0.1 * GIB), provenance="measured")
    result = decision([warmup, validation])
    assert result["max_workers_per_gpu"] < 12
    usable = result["device_bytes"] - result["device_reserve_bytes"]
    assert usable // result["max_workers_per_gpu"] >= validation.peak_bytes
    assert decision([validation, warmup])["num_jobs"] == result["num_jobs"]


def test_resource_caps_are_monotone_and_unknown_is_conservative():
    phase = PhaseResourceEnvelope("fit", peak_bytes=4 * GIB, host_bytes=8 * GIB,
                                  cpu_demand=3, provenance="analytic")
    initial = decision([phase])["num_jobs"]
    for limit in (dict(device_bytes=16 * GIB), dict(host_bytes=32 * GIB),
                  dict(cpu_count=12), dict(work_items=4)):
        assert 0 < decision([phase], **limit)["num_jobs"] < initial
    unknown = PhaseResourceEnvelope("unobserved")
    assert decision([phase, unknown])["max_workers_per_gpu"] == 1
    assert decision([unknown], auto_density=False)["max_workers_per_gpu"] == 12
    assert decision([phase], work_items=0)["num_jobs"] == 0
    with pytest.raises(ValueError):
        PhaseResourceEnvelope("bad", resident_bytes=2, peak_bytes=1)


def test_pool_caps_known_work_before_spawn_and_records_final_decision(tmp_path, monkeypatch):
    args = Namespace(num_jobs=48, max_workers_per_gpu=12, backend="gpu", gpus=4,
                     worker_log_dir=str(tmp_path), max_tasks_per_worker=None)
    monkeypatch.setenv("MHCFLURRY_AUTO_MAX_WORKERS_PER_GPU_FREE_VRAM_GB", "40")
    monkeypatch.setattr(worker_pool, "worker_pool_with_gpu_assignments", lambda **kwargs: kwargs)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    launch = worker_pool.worker_pool_with_gpu_assignments_from_args(args, num_work_items=4)
    assert launch["num_jobs"] == 4
    report = json.loads((tmp_path / "sizing-generic.json").read_text())
    assert report["num_jobs"] == launch["num_jobs"]
    assert report["work_items"] == 4
    assert report["worker_budget_bytes"] == launch["device_memory_budget_bytes"] == 36 * GIB
    assert report["max_workers_per_gpu"] == 12
    assert report["workers_by_gpu"] == [1] * 4
    assert launch["worker_budgets_by_gpu"] == [36 * GIB] * 4
    workers = worker_pool.worker_init_kwargs_for_scheduler(
        num_jobs=5, num_gpus=4, max_workers_per_gpu=12, device_memory_budget_bytes=18 * GIB,
        worker_budgets_by_gpu=[18 * GIB] + [36 * GIB] * 3)
    assert [w["max_workers_per_gpu"] for w in workers] == [2, 1, 1, 1, 2]
    assert [w["device_memory_budget_bytes"] // GIB for w in workers] == [18, 36, 36, 36, 18]
