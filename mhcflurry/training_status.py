"""Training status shared by the release driver, model queues and offline CLI."""

from __future__ import annotations

from contextlib import contextmanager
import csv
from datetime import timedelta
import fcntl
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)


def gpu_snapshot():
    """Return per-device utilization, memory and power, or an empty list without NVIDIA."""
    if os.environ.get("MHCFLURRY_GPU_TELEMETRY") == "0":
        return []
    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    devices = []
    for row in csv.reader(output.splitlines()):
        if len(row) != 4 or not row[0].strip().isdigit():
            continue
        device = {"index": int(row[0])}
        for field, raw in zip(("utilization_percent", "memory_mib", "power_watts"), row[1:]):
            try:
                value = float(raw)
                device[field] = value if math.isfinite(value) else None
            except ValueError:
                device[field] = None
        devices.append(device)
    return devices


def update_status(
    run_dir,
    *,
    stage=None,
    variant=None,
    backend=None,
    exit_code=None,
    completed=None,
    total=None,
    item_name=None,
    cell=None,
    gpus=None,
    now=None,
):
    """Publish one status transition under a single writer lock.

    Parameters
    ----------
    run_dir : path-like
        Release directory. Each stage transition resets the model queue.
    stage, variant, backend : str, optional
        Stage and optional processing variant, and where they execute.
    exit_code : int, optional
        Terminal command status. Zero denotes success.
    completed, total : int, optional
        Durable completion count and planned work. Supply total when opening
        a queue, including on resume, to reset the timing window.
    item_name : str, optional
        Work item starting or finishing a fit.
    cell : dict, optional
        Worker's settings at the start of a fit.
    gpus : list, optional
        Latest worker telemetry. Heartbeats never reopen a finished stage.
    now : float, optional
        UTC timestamp in seconds since the Unix epoch.
    """
    directory = Path(run_dir) / "status"
    directory.mkdir(parents=True, exist_ok=True)
    current = directory / "current.json"
    with (directory / "events.jsonl").open("a") as events:
        fcntl.flock(events, fcntl.LOCK_EX)
        now = time.time() if now is None else now
        previous = json.loads(current.read_text()) if current.exists() else {}
        if stage is not None:
            same_stage = previous.get("stage") == stage and previous["state"] == "running"
            data: dict[str, Any] = dict(
                schema_version=1,
                backend=backend or previous.get("backend", "local"),
                run_id=os.environ.get("RUNPLZ_RUN_ID")
                or os.environ.get("MHCFLURRY_RELEASE_WORKFLOW_ID"),
                instance=os.environ.get("RUNPLZ_WORKER_ID") or os.environ.get("SLURM_JOB_ID"),
                instance_state=os.environ.get("MHCFLURRY_INSTANCE_STATE"),
                state="running",
                stage=stage,
                variant=variant,
                error=None,
                stage_started_at=previous["stage_started_at"] if same_stage else now,
                variant_started_at=now if variant else None,
                gpus=previous.get("gpus", []) if previous.get("state") == "running" else [],
                progress=None,
            )
        elif previous.get("state") != "running":
            return
        else:
            data = previous
        if gpus is not None:
            data["gpus"] = gpus
        if total is not None:
            data["progress"] = {"total": total, "samples": [], "active": {}}
        progress = data["progress"]
        if progress and item_name is not None:
            if cell is not None:
                progress["active"][item_name] = cell
            else:
                progress["active"].pop(item_name, None)
        if completed is not None and progress is not None:
            samples = progress["samples"]
            samples.append([now, completed])
            del samples[:-21]
            progress.update(completed=completed, last_progress_at=now)
        if progress:
            start, count = progress["samples"][0]
            duration = now - start
            rate = (progress["completed"] - count) / duration if duration > 0 else 0
            remaining = progress["total"] - progress["completed"]
            progress.update(
                models_per_hour=rate * 3600,
                eta_seconds=0 if not remaining else (round(remaining / rate) if rate else None),
                stalled=remaining > 0 and now - progress["last_progress_at"] >= 1800,
            )
        if exit_code is not None:
            data["state"] = "failed" if exit_code else "succeeded"
            if exit_code:
                data["error"] = f"{data['stage']} exited with status {exit_code}"
        data["updated_at"] = now
        data["stage_elapsed_seconds"] = max(0, round(now - data["stage_started_at"]))
        data["variant_elapsed_seconds"] = (
            max(0, round(now - data["variant_started_at"])) if data["variant"] else None
        )
        payload = json.dumps(data, allow_nan=False)
        # All writers hold the events lock. Respect the worker umask so
        # the host can read a snapshot produced inside a container.
        temporary = directory / f".current-{os.getpid()}.tmp"
        try:
            with temporary.open("x") as stream:
                stream.write(payload + "\n")
            temporary.replace(current)
        finally:
            temporary.unlink(missing_ok=True)
        if gpus is None or stage is not None:
            event = dict(
                time=now,
                stage=data["stage"],
                variant=data["variant"],
                state=data["state"],
                item_name=item_name,
                cell=cell,
                completed=completed,
                total=total,
                exit_code=exit_code,
            )
            events.write(json.dumps(event) + "\n")
            events.flush()


def record_status(run_dir, **fields):
    """Record telemetry without masking an error or changing a training result."""
    try:
        update_status(run_dir, **fields)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        logger.warning("Could not update training status: %s", exc)


@contextmanager
def monitored_stage(run_dir, stage):
    """Report a Python postprocessing stage until its command returns or raises."""
    stop = threading.Event()

    def heartbeat():
        while not stop.wait(30):
            record_status(run_dir, gpus=gpu_snapshot())

    record_status(run_dir, stage=stage, gpus=gpu_snapshot())
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    code = 1
    try:
        yield
        code = 0
    except subprocess.CalledProcessError as exc:
        code = exc.returncode
        raise
    finally:
        stop.set()
        thread.join()
        record_status(run_dir, exit_code=code)


def model_progress(work_items, pending):
    """Start a queue at the resumed count and return its save callback.

    Parameters
    ----------
    work_items, pending : list of dict
        Full work plan and unfinished subset before dispatch.

    Returns
    -------
    callable
        Call with a saved work item name. Outside a release this is a no-op.
    """
    directory = os.environ.get("MHCFLURRY_STATUS_DIR")
    if not directory:
        return lambda name: None
    completed = len(work_items) - len(pending)
    record_status(directory, completed=completed, total=len(work_items))

    def saved(name):
        nonlocal completed
        completed += 1
        record_status(directory, completed=completed, item_name=name)

    return saved


def model_started(name, hyperparameters):
    """Register an active fit, excluding disposable resource probes.

    Parameters
    ----------
    name : str
        The work item identifier used in the saved model.
    hyperparameters : dict
        Settings for this worker. Record only public numeric training controls.
    """
    directory = os.environ.get("MHCFLURRY_STATUS_DIR")
    if not directory:
        return
    from .pytorch_sizing import RESOURCE_PROBE_ACTIVE

    if RESOURCE_PROBE_ACTIVE.get() is not None:
        return
    cell = {
        key: hyperparameters[key]
        for key in ("minibatch_size", "learning_rate")
        if key in hyperparameters
    }
    held_out = os.environ.get("MHCFLURRY_STATUS_HELD_OUT", "")
    if held_out.isdecimal():
        cell["held_out_samples"] = int(held_out)
    record_status(directory, item_name=name, cell=cell)


def training_status(run_dir, *, now=None):
    """Read a local or copied snapshot without querying the host.

    Parameters
    ----------
    run_dir : path-like
        Run containing status/current.json.
    now : float, optional
        UTC timestamp for detecting stale snapshots.

    Returns
    -------
    dict
        Snapshot including a stale flag for missing heartbeats.
    """
    path = Path(run_dir) / "status" / "current.json"
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError(f"Unsupported training status in {path}")
    now = time.time() if now is None else now
    data["stale"] = data["state"] == "running" and now - data["updated_at"] > 120
    return data


def format_training_status(data):
    """Render the training_status result for a terminal."""
    lines = [
        f"{data['backend']}  {data['state'].upper()}  {data['stage']}  "
        f"{timedelta(seconds=data['stage_elapsed_seconds'])} elapsed"
    ]
    if data["instance"] or data["instance_state"]:
        lines.append(f"Instance {data['instance'] or ''} {data['instance_state'] or ''}".strip())
    if data["variant"]:
        lines.append(
            f"{data['variant']}  {timedelta(seconds=data['variant_elapsed_seconds'])} elapsed"
        )
    if data["stale"]:
        lines.append("Stale snapshot. Check the worker or sync the run directory.")
    progress = data["progress"]
    if progress:
        completed, total = progress["completed"], progress["total"]
        percent = f" ({completed / total:.0%})" if total else ""
        lines.append(
            f"{completed}/{total} models{percent}  {progress['models_per_hour']:.1f} models/hour"
        )
        if progress["active"] and data["state"] == "running":
            latest = next(reversed(progress["active"].values()))
            settings = "  ".join(f"{k}={v}" for k, v in latest.items())
            lines.append(f"{len(progress['active'])} active  {settings}".rstrip())
        if progress["eta_seconds"] is not None and data["state"] == "running":
            lines.append(f"Estimated time remaining {timedelta(seconds=progress['eta_seconds'])}")
        if progress["stalled"]:
            lines.append("No model saved for at least 30 minutes.")
    for gpu in data["gpus"]:
        metrics = [f"GPU{gpu['index']}"]
        for key, unit in (
            ("utilization_percent", "%"),
            ("memory_mib", " MiB"),
            ("power_watts", " W"),
        ):
            if gpu[key] is not None:
                metrics.append(f"{gpu[key]:g}{unit}")
        lines.append("  ".join(metrics))
    if data["error"]:
        lines.append(data["error"])
    return "\n".join(lines)


if __name__ == "__main__":
    # The release shell calls this file directly, including from staged checkouts.
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("--stage")
    parser.add_argument("--variant")
    parser.add_argument("--exit-code", type=int)
    parser.add_argument("--watch-pid", type=int)
    args = parser.parse_args()
    if args.watch_pid:
        while os.getppid() == args.watch_pid:
            record_status(args.directory, gpus=gpu_snapshot())
            time.sleep(30)
    else:
        record_status(
            args.directory,
            stage=args.stage,
            variant=args.variant,
            backend=os.environ.get("MHCFLURRY_STATUS_BACKEND"),
            exit_code=args.exit_code,
        )
