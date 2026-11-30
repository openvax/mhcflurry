"""Resource limits shared by phases whose workers occupy the same devices."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..memory_budget import HOST_MIN_RESERVE_BYTES, memory_reserve_bytes, usable_memory_bytes


@dataclass(frozen=True)
class PhaseResourceEnvelope:
    """One worker's resources in bytes. The device peak includes resident bytes."""

    phase: str
    resident_bytes: int = 0
    peak_bytes: int = 0
    host_bytes: int = 0
    cpu_demand: int = 1
    provenance: str = "unknown"

    def __post_init__(self):
        if self.provenance not in {"measured", "analytic", "unknown"}:
            raise ValueError("Invalid phase resource provenance")
        if not self.phase or min(self.resident_bytes, self.peak_bytes, self.host_bytes) < 0:
            raise ValueError("A named phase and nonnegative memory sizes are required")
        if self.cpu_demand < 1 or self.peak_bytes < self.resident_bytes:
            raise ValueError("Invalid CPU demand or peak below resident memory")


def phase_concurrency(phases, *, gpu_count, device_bytes, host_bytes, cpu_count,
                      requested_jobs, requested_density, auto_jobs, auto_density,
                      work_items=None):
    """Bound pool size by the worst phase, preserving explicit resource overrides."""
    phases = tuple(phases)
    peak = max((p.peak_bytes for p in phases), default=0)
    host_peak = max((p.host_bytes for p in phases), default=0)
    cpu_demand = max((p.cpu_demand for p in phases), default=1)
    unknown = not phases or any(p.provenance == "unknown" or not p.peak_bytes for p in phases)
    density = requested_density
    jobs = requested_jobs
    if gpu_count and auto_density:
        by_device = 1 if unknown or not device_bytes else max(
            1, usable_memory_bytes(device_bytes) // peak)
        density = min(density, by_device)
    if auto_jobs:
        if gpu_count:
            jobs = min(jobs, gpu_count * density)
        if host_bytes is not None and host_peak:
            jobs = min(jobs, max(1, usable_memory_bytes(
                host_bytes, min_reserve_bytes=HOST_MIN_RESERVE_BYTES) // host_peak))
        if cpu_count:
            jobs = min(jobs, max(1, cpu_count // cpu_demand))
    if work_items is not None:
        if work_items < 0:
            raise ValueError("Number of work items must be nonnegative")
        jobs = min(jobs, work_items)
    if auto_density and gpu_count and jobs:
        density = min(density, (jobs + gpu_count - 1) // gpu_count)
    return {
        "schema_version": 1,
        "phases": [asdict(p) for p in phases],
        "gpu_count": gpu_count, "device_bytes": device_bytes,
        "device_reserve_bytes": memory_reserve_bytes(device_bytes or 0),
        "host_bytes": host_bytes, "cpu_count": cpu_count, "work_items": work_items,
        "requested_jobs": requested_jobs, "requested_density": requested_density,
        "auto_jobs": auto_jobs, "auto_density": auto_density,
        "num_jobs": jobs, "max_workers_per_gpu": density,
    }


def write_sizing_decision(directory, workload, decision):
    """Publish a complete JSON snapshot on the same filesystem as the run."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        staged = Path(temp) / "decision.json"
        staged.write_text(json.dumps(decision, sort_keys=True, indent=2) + "\n")
        staged.replace(directory / ("sizing-%s.json" % workload))
