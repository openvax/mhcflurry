"""Measure one isolated production fit, including initialization and validation."""

import math
from functools import partial
from threading import Event, Thread
from typing import Any

from .. import pytorch_sizing


def _device_used_bytes(device):
    """Read a conservative upper bound from the isolated worker's CUDA device."""
    import torch

    try:
        free, total = torch.cuda.mem_get_info(device)
    except (RuntimeError, OSError):
        return None
    return total - free if 0 <= free < total else None


def _isolated_driver_reader(device):
    """Keep a single accounting scope throughout the disposable probe."""
    read = pytorch_sizing.cuda_process_memory_bytes
    initial = read()
    if initial:
        return "process", read, initial
    # Some virtualized drivers alias every PID. Device-wide used bytes also
    # bound this worker, including its context and non-PyTorch allocations.
    read = partial(_device_used_bytes, device)
    return "device_upper_bound", read, read()


def measure_training_item(work_function, arguments):
    """Run a disposable fit with one optimizer step per configured training phase."""
    item = dict(arguments)
    item.update(resource_probe_only=False, predictor=None, save_to=None, verbose=0)
    hp: dict[str, Any] = dict(item["hyperparameters"])
    hp["max_epochs"] = 1
    train_data = dict(hp.get("train_data") or {})
    if train_data.get("pretrain"):
        train_data.update(pretrain_steps_per_epoch=1, pretrain_max_epochs=1,
                          pretrain_min_epochs=0, pretrain_max_val_loss=None)
        hp["train_data"] = train_data
    item["hyperparameters"] = hp

    stop = Event()
    samples = 0
    peak = 0
    resident = 0
    scope = None
    missing_samples = 0

    def sample_driver():
        nonlocal peak, samples, missing_samples
        while not stop.is_set():
            observation = read_driver()
            if observation:
                peak = max(peak, observation)
                samples += 1
            else:
                missing_samples += 1
            stop.wait(0.1)

    memory = pytorch_sizing.begin_peak_memory_measurement()
    predictor = None
    monitor = None
    if "cuda_device" in memory:
        scope, read_driver, initial = _isolated_driver_reader(memory["cuda_device"])
        resident = initial or 0
        missing_samples = int(not resident)
        peak = resident
        monitor = Thread(target=sample_driver, daemon=True)
        monitor.start()
    bounded = pytorch_sizing.RESOURCE_PROBE_ACTIVE.set(memory)
    try:
        predictor = work_function(**item)
        report = pytorch_sizing.end_peak_memory_measurement(memory)
        models = (predictor.class1_pan_allele_models
                  if hasattr(predictor, "class1_pan_allele_models") else predictor.models)
        fits = []
        for info in models[0].fit_info:
            fits.append({
                "phase": info.get("training_info", {}).get("phase", "processing"),
                "trained": bool(info.get("loss")),
                "optimizer_steps": info.get("optimizer_steps", []),
                "validation_rows": int(info.get("validation_rows", 0)),
                "validated": any(math.isfinite(v) for v in info.get("val_loss", [])),
            })
        report["fits"] = fits
        report["full_phase"] = bool(fits) and all(
            f["trained"] and (f["validated"] or (
                not f["validation_rows"] and models[0].hyperparameters["validation_split"] == 0
            )) for f in fits)
        if train_data.get("pretrain"):
            report["full_phase"] &= {f["phase"] for f in fits} >= {"pretrain", "finetune"}
        report["fold_num"] = item["fold_num"]
    finally:
        pytorch_sizing.RESOURCE_PROBE_ACTIVE.reset(bounded)
        stop.set()
        if monitor is not None:
            monitor.join()
        del predictor
        pytorch_sizing.release_unused_torch_memory()
    report["driver_scope"] = scope
    report["driver_missing_samples"] = missing_samples
    report["driver_resident_bytes"] = resident
    report["driver_samples"] = samples
    report["driver_peak_bytes"] = peak
    return report
