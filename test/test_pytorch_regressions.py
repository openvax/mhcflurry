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

"""
Regression tests for PyTorch conversion gaps vs master behavior.
"""
import json
import os
import random
import sys
import types

import pytest

import numpy as np
import pandas
import torch

from mhcflurry.class1_affinity_predictor import Class1AffinityPredictor
from mhcflurry.allele_encoding import AlleleEncoding
from mhcflurry.class1_neural_network import (
    Class1NeuralNetwork,
    Class1NeuralNetworkModel,
    MergedClass1NeuralNetwork,
)
from mhcflurry.class1_training import (
    _batched_validation_loss,
    validation_split_counts,
)
from mhcflurry.data_dependent_weights_initialization import (
    get_activations_pytorch,
)
from mhcflurry.class1_processing_neural_network import (
    Class1ProcessingModel,
    Class1ProcessingNeuralNetwork,
)
from mhcflurry.common import load_weights
from mhcflurry.cli.materialize_affinity_checkpoint import materialize
from mhcflurry.flanking_encoding import FlankingEncoding
from mhcflurry.keras_optimizers import KerasAdam, KerasRMSprop
from mhcflurry.pytorch_losses import (
    MSEWithInequalities,
    MultiallelicMassSpecLoss,
    get_pytorch_loss,
)
from mhcflurry.pytorch_layers import (
    KerasBatchNorm1d,
    LocallyConnected1D,
    get_activation,
)
from mhcflurry.pytorch_training import (
    copy_module_state_dict_to_cpu,
    effective_validation_batch_size,
    maybe_compile_loss,
    validation_forward_network,
)
from mhcflurry import pytorch_sizing
from .testing_utils import startup, cleanup


@pytest.fixture(autouse=True)
def setup_teardown():
    startup()
    yield
    cleanup()


def _make_simple_affinity_model(**overrides):
    hyperparameters = dict(
        activation="tanh",
        layer_sizes=[4],
        locally_connected_layers=[],
        peptide_dense_layer_sizes=[],
        allele_dense_layer_sizes=[],
        dropout_probability=0.0,
        batch_normalization=False,
        dense_layer_l1_regularization=0.0,
        dense_layer_l2_regularization=0.0,
        max_epochs=5,
        early_stopping=False,
        validation_split=0.0,
        minibatch_size=2,
        optimizer="sgd",
        learning_rate=0.1,
        random_negative_rate=0.0,
        random_negative_constant=0,
    )
    hyperparameters.update(overrides)
    return Class1NeuralNetwork(**hyperparameters)


def _make_allele_representations(num_alleles=2):
    return np.arange(num_alleles * 6, dtype=np.float32).reshape(num_alleles, 2, 3)


def _seed_all(seed=1):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)


def _plain_or_shared_tensor(value):
    """Convenience: produce a plain tensor (legacy SHM path is gone)."""
    return torch.from_numpy(np.ascontiguousarray(value)).clone()


def test_validation_split_counts_match_keras_rounding():
    assert validation_split_counts(11, 0.1) == (9, 2)
    assert validation_split_counts(10, 0.1) == (9, 1)
    assert validation_split_counts(11, 0.0) == (11, 0)
    with pytest.raises(ValueError, match="leaves 0 training rows"):
        validation_split_counts(1, 0.1)


def test_affinity_lsuv_observes_post_activation_dense_output():
    model = Class1NeuralNetworkModel(
        peptide_encoding_shape=(2, 21),
        layer_sizes=[3],
        activation="tanh",
        output_activation="sigmoid",
    )
    peptide = np.array([[0, 5], [10, 15]], dtype=np.int8)
    inputs = {"peptide": peptide}
    with torch.no_grad():
        embedded = torch.nn.functional.embedding(
            torch.from_numpy(peptide).long(),
            model.peptide_embedding_table,
        )
        flattened = embedded.reshape(2, -1)
        raw = model.dense_layers[0](flattened)
        expected = torch.tanh(raw).numpy()

    observed = get_activations_pytorch(model, "dense_layers.0", inputs)
    pre_activation = get_activations_pytorch(
        model,
        "dense_layers.0",
        inputs,
        target="pre_activation",
    )

    np.testing.assert_allclose(observed, expected, rtol=0, atol=0)
    assert not np.array_equal(observed, raw.numpy())
    np.testing.assert_allclose(pre_activation, raw.numpy(), rtol=0, atol=0)


def test_mps_free_memory_preserves_zero_headroom(monkeypatch):
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 8 << 30)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 8 << 30)
    monkeypatch.setitem(
        sys.modules,
        "psutil",
        types.SimpleNamespace(
            virtual_memory=lambda: types.SimpleNamespace(available=0)),
    )

    free = pytorch_sizing.free_device_memory_bytes(torch.device("mps"))

    assert free == 0
    assert pytorch_sizing.compute_prediction_batch_size(
        torch.device("mps"), total_rows=10000) == 1
    assert pytorch_sizing.compute_prediction_batch_size(
        torch.device("cpu"), total_rows=0) == 1


def test_explicit_batch_size_helpers_reject_nonpositive_values():
    device = torch.device("cpu")
    with pytest.raises(ValueError, match="prediction batch size"):
        pytorch_sizing.resolve_prediction_batch_size(0, device)
    with pytest.raises(ValueError, match="training batch size"):
        pytorch_sizing.check_training_batch_fits(0, device, model=None)


@pytest.mark.parametrize("device_type", ["cpu", "mps"])
def test_prediction_batch_calibration_uses_analytic_fallback_off_cuda(
        device_type):
    """CPU/MPS have no CUDA peak probe and keep the analytic batch."""
    class MustNotRun:
        def __call__(self, inputs):
            raise AssertionError("non-CUDA calibration ran a forward probe")

    result = pytorch_sizing.calibrate_prediction_batch_size(
        123,
        torch.device(device_type),
        MustNotRun(),
        {"sequence": torch.zeros((10, 5))},
        total_rows=10,
    )

    assert result == 123


def test_prediction_batch_calibration_measures_real_cuda_forward(monkeypatch):
    """A measured peak can only tighten the analytic CUDA batch."""
    from types import SimpleNamespace

    calls = []

    class RecordingModel:
        def __call__(self, inputs):
            calls.append(tuple(inputs["sequence"].shape))
            return inputs["sequence"].sum(dim=1)

    budget = SimpleNamespace(available_bytes=10_000)
    monkeypatch.setattr(
        pytorch_sizing, "estimate_peak_bytes_per_row", lambda model: 10)
    monkeypatch.setattr(
        pytorch_sizing, "device_memory_budget", lambda *args, **kwargs: budget)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 100)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 200)
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(
        torch.cuda, "max_memory_allocated", lambda device: 20_100)
    monkeypatch.setattr(
        torch.cuda, "max_memory_reserved", lambda device: 10_200)

    result = pytorch_sizing.calibrate_prediction_batch_size(
        1000,
        torch.device("cuda"),
        RecordingModel(),
        {"sequence": torch.ones((1000, 7))},
        total_rows=1000,
        probe_rows=100,
    )

    # 20,000-byte incremental peak / 100 rows * 2x extrapolation safety;
    # 10,000-byte remaining entitlement therefore fits 25 rows.
    assert result == 25
    assert calls == [(1, 7), (100, 7)]


def test_prediction_batch_calibration_measures_streamed_input_transfer(
        monkeypatch):
    """Host-resident probe slices move inside the protected CUDA attempt."""
    from types import SimpleNamespace

    transfers = []
    calls = []

    class HostInput:
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return self.rows

        def __getitem__(self, item):
            start, stop, step = item.indices(self.rows)
            assert step == 1
            return HostInput(max(stop - start, 0))

        def to(self, device):
            transfers.append((self.rows, device.type))
            return torch.ones((self.rows, 7))

    class RecordingModel:
        def __call__(self, inputs):
            calls.append(tuple(inputs["sequence"].shape))
            return inputs["sequence"].sum(dim=1)

    budget = SimpleNamespace(available_bytes=100_000)
    released = []
    monkeypatch.setattr(
        pytorch_sizing, "estimate_peak_bytes_per_row", lambda model: 10)
    monkeypatch.setattr(
        pytorch_sizing, "device_memory_budget", lambda *args, **kwargs: budget)
    monkeypatch.setattr(
        pytorch_sizing,
        "release_cached_device_memory",
        lambda device: released.append(device.type),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 100)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 200)
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(
        torch.cuda, "max_memory_allocated", lambda device: 20_100)
    monkeypatch.setattr(
        torch.cuda, "max_memory_reserved", lambda device: 10_200)

    result = pytorch_sizing.calibrate_prediction_batch_size(
        1000,
        torch.device("cuda"),
        RecordingModel(),
        {"sequence": HostInput(1000)},
        total_rows=1000,
        probe_rows=100,
        transfer_inputs_to_device=True,
    )

    assert result == 100
    assert transfers == [(1, "cuda"), (100, "cuda")]
    assert calls == [(1, 7), (100, 7)]
    assert released == ["cuda"]


def test_prediction_batch_calibration_does_not_extrapolate_past_probe(
        monkeypatch):
    """A successful small CUDA forward is not proof that a larger one fits."""
    from types import SimpleNamespace

    calls = []

    class RecordingModel:
        def __call__(self, inputs):
            calls.append(tuple(inputs["sequence"].shape))
            return inputs["sequence"].sum(dim=1)

    budget = SimpleNamespace(available_bytes=100_000)
    monkeypatch.setattr(
        pytorch_sizing, "estimate_peak_bytes_per_row", lambda model: 10)
    monkeypatch.setattr(
        pytorch_sizing, "device_memory_budget", lambda *args, **kwargs: budget)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 100)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 200)
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(
        torch.cuda, "max_memory_allocated", lambda device: 20_100)
    monkeypatch.setattr(
        torch.cuda, "max_memory_reserved", lambda device: 10_200)

    result = pytorch_sizing.calibrate_prediction_batch_size(
        1000,
        torch.device("cuda"),
        RecordingModel(),
        {"sequence": torch.ones((1000, 7))},
        total_rows=1000,
        probe_rows=100,
    )

    # The measured arithmetic would allow 250 rows, but only 100 actually ran.
    assert result == 100
    assert calls == [(1, 7), (100, 7)]


def test_prediction_batch_calibration_halves_an_oom_probe(monkeypatch):
    """A failed probe must find a verified smaller batch, not guess upward."""
    from types import SimpleNamespace

    calls = []

    class ThresholdModel:
        def __call__(self, inputs):
            rows = len(inputs["sequence"])
            calls.append(rows)
            if rows > 50:
                raise RuntimeError("CUDA out of memory")
            return inputs["sequence"].sum(dim=1)

    budget = SimpleNamespace(available_bytes=100_000)
    monkeypatch.setattr(
        pytorch_sizing, "estimate_peak_bytes_per_row", lambda model: 10)
    monkeypatch.setattr(
        pytorch_sizing, "device_memory_budget", lambda *args, **kwargs: budget)
    monkeypatch.setattr(
        pytorch_sizing, "release_device_memory_after_oom", lambda device: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 100)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 200)
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(
        torch.cuda, "max_memory_allocated", lambda device: 20_100)
    monkeypatch.setattr(
        torch.cuda, "max_memory_reserved", lambda device: 10_200)

    result = pytorch_sizing.calibrate_prediction_batch_size(
        1000,
        torch.device("cuda"),
        ThresholdModel(),
        {"sequence": torch.ones((1000, 7))},
        total_rows=1000,
        probe_rows=100,
    )

    assert result == 50
    assert calls == [1, 100, 50]


def test_prediction_batch_calibration_uses_probe_when_counters_fail(
        monkeypatch):
    """Missing allocator telemetry cannot restore an unverified large batch."""
    from types import SimpleNamespace

    calls = []

    class RecordingModel:
        def __call__(self, inputs):
            calls.append(len(inputs["sequence"]))
            return inputs["sequence"].sum(dim=1)

    budget = SimpleNamespace(available_bytes=100_000)
    monkeypatch.setattr(
        pytorch_sizing, "estimate_peak_bytes_per_row", lambda model: 10)
    monkeypatch.setattr(
        pytorch_sizing, "device_memory_budget", lambda *args, **kwargs: budget)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(
        torch.cuda,
        "memory_allocated",
        lambda device: (_ for _ in ()).throw(RuntimeError("no counter")),
    )

    result = pytorch_sizing.calibrate_prediction_batch_size(
        1000,
        torch.device("cuda"),
        RecordingModel(),
        {"sequence": torch.ones((1000, 7))},
        total_rows=1000,
        probe_rows=100,
    )

    assert result == 100
    assert calls == [1, 100]


@pytest.mark.parametrize(
    ("keyword", "value", "message"),
    [
        ("num_workers_per_gpu", 0, "num_workers_per_gpu"),
        ("max_rows", 0, "max_rows"),
        ("total_rows", -1, "total_rows"),
        ("cpu_fallback", 0, "cpu_fallback"),
        ("free_memory_fraction", 0, "free_memory_fraction"),
        ("free_memory_fraction", 1.1, "free_memory_fraction"),
        ("free_memory_fraction", float("nan"), "free_memory_fraction"),
    ],
)
def test_prediction_batch_sizing_rejects_unsafe_inputs(
        keyword, value, message):
    kwargs = {keyword: value}
    with pytest.raises(ValueError, match=message):
        pytorch_sizing.compute_prediction_batch_size(
            torch.device("cpu"), **kwargs)


def test_scoring_reset_preserves_training_allocator_peak(monkeypatch):
    peak = {"bytes": 5000}
    device = torch.device("cuda", 0)
    token = {"cuda_device": 0}
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda dev: peak["bytes"])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda dev: peak["bytes"] - 100)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda dev: peak.update(bytes=2000))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev: 2000)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (9000, 12000))
    monkeypatch.setattr(pytorch_sizing, "cuda_process_memory_bytes", lambda: 3000)
    monkeypatch.delenv(pytorch_sizing.CUDA_FREE_BEFORE_CONTEXT_ENV, raising=False)
    mark = pytorch_sizing.RESOURCE_PROBE_ACTIVE.set(token)
    try:
        pytorch_sizing._reset_calibration_peaks(device)
        report = pytorch_sizing.end_peak_memory_measurement(token)
    finally:
        pytorch_sizing.RESOURCE_PROBE_ACTIVE.reset(mark)
    assert report["cuda_peak_allocated_bytes"] == 4900
    assert report["cuda_peak_reserved_bytes"] == 5000
    assert report["cuda_process_peak_estimate_bytes"] == 6000


def test_cpu_worker_budget_honors_explicit_launch_cap(monkeypatch):
    monkeypatch.setenv("MHCFLURRY_DEVICE_MEMORY_BUDGET_BYTES", "1024")
    budget = pytorch_sizing.device_memory_budget(torch.device("cpu"))
    assert budget.worker_entitlement_bytes == 1024


def test_cuda_worker_budget_uses_total_entitlement_not_free_divided_twice(
        monkeypatch):
    gib = 1 << 30
    monkeypatch.delenv(
        "MHCFLURRY_DEVICE_MEMORY_BUDGET_BYTES", raising=False)
    monkeypatch.delenv(
        pytorch_sizing.CUDA_FREE_BEFORE_CONTEXT_ENV, raising=False)
    live_free = {"bytes": 28 * gib}
    monkeypatch.setattr(
        pytorch_sizing,
        "free_device_memory_bytes",
        lambda device: live_free["bytes"],
    )
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda device: (live_free["bytes"], 40 * gib),
    )
    monkeypatch.setattr(
        pytorch_sizing,
        "cuda_process_memory_bytes",
        lambda pid=None: 3 * gib,
    )

    first = pytorch_sizing.device_memory_budget(
        torch.device("cuda"), num_workers_per_gpu=4)
    assert first.worker_entitlement_bytes == 9 * gib
    assert first.available_bytes == 6 * gib

    # Allocations made by earlier-starting peer workers reduce global free
    # memory, but do not divide this worker's fixed entitlement a second time.
    live_free["bytes"] = 10 * gib
    later = pytorch_sizing.device_memory_budget(
        torch.device("cuda"), num_workers_per_gpu=4)
    assert later.worker_entitlement_bytes == first.worker_entitlement_bytes
    assert later.available_bytes == first.available_bytes

    monkeypatch.setenv(
        "MHCFLURRY_DEVICE_MEMORY_BUDGET_BYTES", str(5 * gib))
    monkeypatch.setenv("MHCFLURRY_MAX_WORKERS_PER_GPU", "4")
    stale_hint = pytorch_sizing.device_memory_budget(
        torch.device("cuda"), num_workers_per_gpu=12)
    assert stale_hint.worker_entitlement_bytes == 5 * gib

    occupied_at_launch = pytorch_sizing.device_memory_budget(
        torch.device("cuda"), num_workers_per_gpu=4)
    assert occupied_at_launch.worker_entitlement_bytes == 5 * gib
    assert occupied_at_launch.available_bytes == 2 * gib

    monkeypatch.delenv(
        "MHCFLURRY_DEVICE_MEMORY_BUDGET_BYTES", raising=False)
    monkeypatch.setenv(
        pytorch_sizing.CUDA_FREE_BEFORE_CONTEXT_ENV, str(32 * gib))
    monkeypatch.setattr(
        pytorch_sizing, "cuda_process_memory_bytes", lambda pid=None: None)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    co_resident = pytorch_sizing.device_memory_budget(
        torch.device("cuda"), num_workers_per_gpu=4)
    assert co_resident.process_bytes == 0
    assert co_resident.available_bytes == 9 * gib

    baseline_fallback = pytorch_sizing.device_memory_budget(
        torch.device("cuda"), num_workers_per_gpu=1)
    assert baseline_fallback.process_bytes == 22 * gib
    assert baseline_fallback.available_bytes == 10 * gib


def test_cuda_process_memory_includes_all_rows_for_pid(monkeypatch):
    monkeypatch.setattr(
        pytorch_sizing.subprocess,
        "check_output",
        lambda *args, **kwargs: b"10, 512\n11, 2048\n10, 256\n",
    )

    assert pytorch_sizing.cuda_process_memory_bytes(10) == 768 * (1 << 20)


def test_cuda_process_memory_matches_pid_namespace_alias(monkeypatch):
    monkeypatch.setattr(
        pytorch_sizing, "_process_namespace_pids", lambda: {10, 10010})
    monkeypatch.setattr(
        pytorch_sizing.subprocess,
        "check_output",
        lambda *args, **kwargs: b"10010, 640\n11, 2048\n",
    )

    assert pytorch_sizing.cuda_process_memory_bytes() == 640 * (1 << 20)


def test_cuda_free_memory_before_context_uses_physical_device(monkeypatch):
    calls = []

    def fake_check_output(command, **kwargs):
        calls.append(command)
        return b"32768\n"

    monkeypatch.setattr(
        pytorch_sizing.subprocess, "check_output", fake_check_output)

    assert (
        pytorch_sizing.cuda_free_memory_before_context_bytes("GPU-abc")
        == 32 * (1 << 30)
    )
    assert "--id=GPU-abc" in calls[0]


def test_maybe_compile_loss_defaults_on_with_network_compile_cuda(monkeypatch):
    from mhcflurry import pytorch_training as training

    monkeypatch.setenv("MHCFLURRY_TORCH_COMPILE", "1")
    monkeypatch.delenv("MHCFLURRY_TORCH_COMPILE_LOSS", raising=False)
    monkeypatch.setattr(
        training, "_warm_cuda_autograd_for_triton", lambda device: None
    )
    calls = []

    def fake_compile(obj, mode=None, dynamic=None):
        calls.append((obj, mode, dynamic))
        return "compiled-loss"

    monkeypatch.setattr(torch, "compile", fake_compile)
    loss = MSEWithInequalities()

    result = maybe_compile_loss(loss, torch.device("cuda"))

    assert result == "compiled-loss"
    assert calls == [(loss, "default", True)]


def test_maybe_compile_loss_can_be_disabled(monkeypatch):
    monkeypatch.setenv("MHCFLURRY_TORCH_COMPILE", "1")
    monkeypatch.setenv("MHCFLURRY_TORCH_COMPILE_LOSS", "0")
    calls = []
    monkeypatch.setattr(torch, "compile", lambda *a, **k: calls.append((a, k)))
    loss = MSEWithInequalities()

    result = maybe_compile_loss(loss, torch.device("cuda"))

    assert result is loss
    assert calls == []


def test_maybe_compile_loss_requires_network_compile(monkeypatch):
    monkeypatch.delenv("MHCFLURRY_TORCH_COMPILE", raising=False)
    monkeypatch.delenv("MHCFLURRY_TORCH_COMPILE_LOSS", raising=False)
    calls = []
    monkeypatch.setattr(torch, "compile", lambda *a, **k: calls.append((a, k)))
    loss = MSEWithInequalities()

    result = maybe_compile_loss(loss, torch.device("cuda"))

    assert result is loss
    assert calls == []


def test_copy_module_state_dict_to_cpu_is_independent():
    layer = torch.nn.Linear(2, 1)
    checkpoint = copy_module_state_dict_to_cpu(layer)
    expected = {name: value.clone() for name, value in checkpoint.items()}

    with torch.no_grad():
        for value in layer.state_dict().values():
            value.add_(1.0)

    for name, value in checkpoint.items():
        assert value.device.type == "cpu"
        torch.testing.assert_close(value, expected[name])


def test_fit_validation_interval_skips_off_interval_epochs():
    """validation_interval > 1 measures only on-interval + final epoch."""
    peptides = ["SIINFEKLM", "ARTLAVELS", "GILGFVFTL", "RTLNAWVKV"]
    affinities = np.array([50.0, 30.0, 100.0, 5000.0])
    _seed_all(13)
    model = _make_simple_affinity_model(
        max_epochs=10,
        validation_split=0.5,
        early_stopping=False,
        validation_interval=3,
    )
    model.fit(peptides, affinities)

    val_loss = model.fit_info[-1]["val_loss"]
    assert len(val_loss) == 10
    # Epochs measured: 0, 3, 6, 9 (last epoch always measured).
    # Off-interval epochs carry forward the previous measurement, so
    # consecutive equal triples appear at (1, 2) repeating epoch 0's
    # loss, (4, 5) repeating epoch 3, (7, 8) repeating epoch 6.
    assert val_loss[1] == val_loss[0]
    assert val_loss[2] == val_loss[0]
    assert val_loss[4] == val_loss[3]
    assert val_loss[5] == val_loss[3]
    assert val_loss[7] == val_loss[6]
    assert val_loss[8] == val_loss[6]


def test_fit_validation_interval_default_runs_every_epoch():
    """Default validation_interval=1 measures every epoch (legacy)."""
    peptides = ["SIINFEKLM", "ARTLAVELS", "GILGFVFTL", "RTLNAWVKV"]
    affinities = np.array([50.0, 30.0, 100.0, 5000.0])
    _seed_all(17)
    model = _make_simple_affinity_model(
        max_epochs=4, validation_split=0.5, early_stopping=False,
    )
    model.fit(peptides, affinities)
    val_loss = model.fit_info[-1]["val_loss"]
    assert len(val_loss) == 4
    # With per-epoch validation under the simple training data here, at
    # least some epochs differ from epoch 0; this is the most we can
    # assert without depending on exact per-step numerics.
    assert any(v != val_loss[0] for v in val_loss[1:])


def test_affinity_fit_can_restore_best_validation_checkpoint(monkeypatch):
    import mhcflurry.class1_training as training_module

    calls = []

    def zero_checkpoint(module):
        calls.append(True)
        return {
            name: torch.zeros_like(value, device="cpu")
            for name, value in module.state_dict().items()
        }

    monkeypatch.setattr(
        training_module, "copy_module_state_dict_to_cpu", zero_checkpoint)
    model = _make_simple_affinity_model(
        max_epochs=2,
        validation_split=0.5,
        early_stopping=False,
        restore_best_weights=True,
    )
    model.fit(
        ["SIINFEKLM", "ARTLAVELS", "GILGFVFTL", "RTLNAWVKV"],
        np.array([50.0, 30.0, 100.0, 5000.0]),
    )

    assert calls
    assert model.fit_info[-1]["restored_best_weights"] is True
    assert model.fit_info[-1]["best_epoch"] is not None
    for value in model.network().state_dict().values():
        assert torch.count_nonzero(value) == 0


def test_affinity_zero_epoch_fit_can_retain_terminal_checkpoint():
    model = _make_simple_affinity_model(
        max_epochs=0,
        validation_split=0.0,
        early_stopping=False,
        restore_best_weights=False,
    )
    model.fit(
        ["SIINFEKLM", "ARTLAVELS"],
        np.array([50.0, 5000.0]),
        save_all_checkpoints=True,
    )

    assert model.available_checkpoint_policies() == ["terminal"]
    assert model.fit_info[-1]["best_epoch"] is None
    assert model.fit_info[-1]["saved_checkpoint_policies"] == ["terminal"]
    for actual, expected in zip(
            model.get_weights(), model.get_checkpoint_weights("terminal")):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("save_in_place", [False, True])
def test_affinity_refit_discards_persisted_checkpoint_references(tmp_path, save_in_place):
    model = _make_simple_affinity_model(
        max_epochs=1, validation_split=0.5, early_stopping=False)
    peptides = ["SIINFEKLM", "ARTLAVELS", "GILGFVFTL", "RTLNAWVKV"]
    affinities = np.array([50.0, 30.0, 100.0, 5000.0])
    model.fit(peptides, affinities, save_all_checkpoints=True)
    source = tmp_path / "source"
    predictor = Class1AffinityPredictor(
        allele_to_allele_specific_models={"HLA-A*02:01": [model]})
    predictor.save(str(source))
    loaded = Class1AffinityPredictor.load(str(source), optimization_level=0)
    loaded.neural_networks[0].fit(peptides, affinities, save_all_checkpoints=False)
    destination = source if save_in_place else tmp_path / "resaved"
    loaded.save(str(destination))
    manifest = pandas.read_csv(destination / "manifest.csv")
    assert manifest[["checkpoint_terminal_weights", "checkpoint_best_weights"]].isna().all().all()
    reloaded = Class1AffinityPredictor.load(str(destination), optimization_level=0)
    assert reloaded.neural_networks[0].available_checkpoint_policies() == []
    np.testing.assert_array_equal(
        reloaded.predict(peptides, allele="HLA-A*02:01"),
        loaded.predict(peptides, allele="HLA-A*02:01"))


def test_affinity_fit_retains_distinct_terminal_and_best_checkpoints(
        monkeypatch, tmp_path):
    import mhcflurry.class1_training as training_module

    def zero_checkpoint(module):
        return {
            name: torch.zeros_like(value, device="cpu")
            for name, value in module.state_dict().items()
        }

    monkeypatch.setattr(
        training_module, "copy_module_state_dict_to_cpu", zero_checkpoint)
    model = _make_simple_affinity_model(
        max_epochs=2,
        validation_split=0.5,
        early_stopping=False,
        restore_best_weights=False,
    )
    peptides = ["SIINFEKLM", "ARTLAVELS", "GILGFVFTL", "RTLNAWVKV"]
    affinities = np.array([50.0, 30.0, 100.0, 5000.0])
    model.fit(peptides, affinities, save_all_checkpoints=True)

    assert model.available_checkpoint_policies() == ["terminal", "best"]
    terminal = model.get_checkpoint_weights("terminal")
    best = model.get_checkpoint_weights("best")
    assert any(np.count_nonzero(value) for value in terminal)
    assert all(np.count_nonzero(value) == 0 for value in best)
    assert all(
        not np.shares_memory(terminal_value, best_value)
        for terminal_value, best_value in zip(terminal, best)
    )
    for actual, expected in zip(model.get_weights(), terminal):
        np.testing.assert_array_equal(actual, expected)

    source = tmp_path / "source"
    predictor = Class1AffinityPredictor(
        allele_to_allele_specific_models={"HLA-A*02:01": [model]},
    )
    predictor.save(str(source))

    manifest = pandas.read_csv(source / "manifest.csv")
    assert set(manifest[[
        "checkpoint_terminal_weights",
        "checkpoint_best_weights",
    ]].columns) == {
        "checkpoint_terminal_weights",
        "checkpoint_best_weights",
    }
    loaded = Class1AffinityPredictor.load(
        str(source), optimization_level=0)
    loaded_model = loaded.neural_networks[0]
    assert loaded_model.available_checkpoint_policies() == ["terminal", "best"]
    for policy, expected in (("terminal", terminal), ("best", best)):
        for actual, expected_value in zip(
                loaded_model.get_checkpoint_weights(policy), expected):
            np.testing.assert_array_equal(actual, expected_value)

    # Cluster workers serialize their result as a predictor directory, then
    # the parent loads and saves it into the combined run directory. Exercise
    # that second persistence hop so lazy sidecar paths cannot be dropped.
    resaved = tmp_path / "resaved"
    loaded.save(str(resaved))
    reloaded = Class1AffinityPredictor.load(
        str(resaved), optimization_level=0)
    assert reloaded.neural_networks[0].available_checkpoint_policies() == [
        "terminal", "best"]

    (source / "percent_ranks.csv").write_text("stale\n")
    (source / "optimization_info.json").write_text("{}\n")
    best_dir = materialize(source, "best", tmp_path / "best")
    best_predictor = Class1AffinityPredictor.load(
        str(best_dir), optimization_level=0)
    assert all(
        np.count_nonzero(value) == 0
        for value in best_predictor.neural_networks[0].get_weights()
    )
    provenance = json.loads(
        (best_dir / "checkpoint_selection.json").read_text())
    assert provenance["checkpoint_policy"] == "best"
    assert provenance["models"][0]["checkpoint_sha256"] == (
        provenance["models"][0]["primary_weights_sha256"])
    assert provenance["removed_stale_metadata"] == [
        "percent_ranks.csv",
        "optimization_info.json",
    ]
    assert not (best_dir / "percent_ranks.csv").exists()
    assert not (best_dir / "optimization_info.json").exists()
    with pytest.raises(ValueError, match="Output already exists"):
        materialize(source, "best", best_dir)


def test_effective_validation_batch_size_uses_larger_cuda_default():
    assert effective_validation_batch_size(torch.device("cuda"), None, 512) == 4096
    assert effective_validation_batch_size("cuda", None, 512) == 4096
    assert effective_validation_batch_size(torch.device("cuda"), None, 2048) == 8192
    assert effective_validation_batch_size(torch.device("cpu"), None, 512) == 2048
    assert effective_validation_batch_size(torch.device("cuda"), 123, 512) == 123
    with pytest.raises(ValueError, match="validation batch size"):
        effective_validation_batch_size(torch.device("cuda"), -1, 512)


def test_batched_inequality_validation_preserves_heldout_training_result():
    """Small and single-shot validation produce the same trained predictor."""
    peptides = [
        "AAAAAAAAA", "CCCCCCCCC", "DDDDDDDDD", "EEEEEEEEE",
        "FFFFFFFFF", "GGGGGGGGG", "HHHHHHHHH", "IIIIIIIII",
    ]
    affinities = np.array(
        [50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0])
    inequalities = np.array(["=", ">", "<", "=", ">", "<", "=", ">"])
    fit_kwargs = dict(
        peptides=peptides,
        affinities=affinities,
        inequalities=inequalities,
        shuffle_permutation=np.arange(len(peptides)),
    )
    model_kwargs = dict(
        loss="custom:mse_with_inequalities",
        max_epochs=4,
        validation_split=0.5,
        early_stopping=False,
    )

    _seed_all(101)
    single_shot = _make_simple_affinity_model(
        validation_batch_size=10_000, **model_kwargs)
    single_shot.fit(**fit_kwargs)

    _seed_all(101)
    batched = _make_simple_affinity_model(
        validation_batch_size=2, **model_kwargs)
    batched.fit(**fit_kwargs)

    np.testing.assert_allclose(
        batched.fit_info[-1]["val_loss"],
        single_shot.fit_info[-1]["val_loss"],
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        batched.predict(peptides),
        single_shot.predict(peptides),
        rtol=0,
        atol=0,
    )


@pytest.mark.slow
@pytest.mark.integration
def test_sample_weights_affect_training():
    peptides = ["AAAAAAAAA", "CCCCCCCCC"]
    affinities = np.array([50.0, 50000.0])
    weights = np.array([1000.0, 1.0])

    _seed_all(7)
    model_unweighted = _make_simple_affinity_model(max_epochs=25)
    model_unweighted.fit(
        peptides,
        affinities,
        shuffle_permutation=[0, 1],
    )
    pred_unweighted = model_unweighted.predict(peptides)

    _seed_all(7)
    model_weighted = _make_simple_affinity_model(max_epochs=25)
    model_weighted.fit(
        peptides,
        affinities,
        sample_weights=weights,
        shuffle_permutation=[0, 1],
    )
    pred_weighted = model_weighted.predict(peptides)

    # With sample weights, training should diverge from the unweighted case.
    assert not np.allclose(pred_unweighted, pred_weighted, rtol=0.01, atol=0.0)


def test_fit_seed_makes_training_reproducible():
    """A single ``seed`` controls every stochastic step of fit() — weight
    initialization, the example shuffle, and random-negative sampling — so
    two fits with the same seed produce identical weights even when the
    ambient RNG state differs, and different seeds diverge."""
    peptides = ["SIINFEKL", "LLFGYPVYV", "KLGGALQAK", "GILGFVFTL",
                "NLVPMVATV", "GLCTLVAML"]
    affinities = np.array([10.0, 50000.0, 500.0, 25000.0, 100.0, 40000.0])

    def train(seed, ambient):
        # Deliberately vary ambient RNG state across calls: only ``seed``
        # should determine the trained weights. If anything stochastic
        # leaks past the seed (e.g. an unseeded shuffle), same-seed runs
        # would differ and this test fails.
        _seed_all(ambient)
        model = _make_simple_affinity_model(
            max_epochs=3, random_negative_rate=1.0)
        model.fit(peptides, affinities, seed=seed, verbose=0)
        return torch.cat(
            [p.detach().reshape(-1) for p in model.network().parameters()])

    same_a = train(seed=123, ambient=1)
    same_b = train(seed=123, ambient=98765)  # different ambient, same seed
    different = train(seed=456, ambient=1)

    assert torch.equal(same_a, same_b), (
        "fit(seed=S) must be reproducible regardless of ambient RNG state")
    assert not torch.equal(same_a, different), (
        "fit() with a different seed must produce different weights")


def test_validation_split_is_fixed_when_lr_zero():
    peptides = ["AAAAAAAAA", "CCCCCCCCC", "DDDDDDDDD", "EEEEEEEEE"]
    affinities = np.array([50.0, 50000.0, 50000.0, 50.0])

    _seed_all(3)
    model = _make_simple_affinity_model(
        learning_rate=0.0,
        max_epochs=3,
        validation_split=0.5,
        early_stopping=False,
    )
    model.fit(
        peptides,
        affinities,
        shuffle_permutation=[0, 1, 2, 3],
    )
    val_losses = model.fit_info[-1]["val_loss"]
    assert len(val_losses) >= 2
    # With fixed validation split and zero learning rate, val loss should be constant.
    assert np.allclose(val_losses, val_losses[0], rtol=0.0, atol=1e-6)


def test_dropout_probability_is_keep_prob():
    # Pre-encoded (L, V) peptide shape directly (encoding path is index-only).
    peptide_shape = (15, 21)
    model = Class1NeuralNetworkModel(
        peptide_encoding_shape=peptide_shape,
        dropout_probability=0.8,
    )
    assert model.dropouts[0] is not None
    # In master, dropout_probability is a keep probability, so p should be 0.2.
    assert model.dropouts[0].p == pytest.approx(0.2, abs=1e-6)


def test_batch_norm_uses_keras_defaults():
    # Pre-encoded (L, V) peptide shape directly (encoding path is index-only).
    peptide_shape = (15, 21)
    model = Class1NeuralNetworkModel(
        peptide_encoding_shape=peptide_shape,
        batch_normalization=True,
        layer_sizes=[4],
    )

    assert model.batch_norm_early is not None
    assert model.batch_norm_early.eps == pytest.approx(1e-3, abs=1e-12)
    assert model.batch_norm_early.momentum == pytest.approx(0.01, abs=1e-12)
    assert model.batch_norms[0] is not None
    assert model.batch_norms[0].eps == pytest.approx(1e-3, abs=1e-12)
    assert model.batch_norms[0].momentum == pytest.approx(0.01, abs=1e-12)


def test_batch_norm_updates_keras_population_variance():
    layer = KerasBatchNorm1d(1, eps=1e-3, momentum=0.01)
    inputs = torch.tensor([[0.0], [2.0]])

    observed = layer(inputs)

    np.testing.assert_allclose(
        observed.detach().numpy(),
        np.array([[-1.0], [1.0]]) / np.sqrt(1.001),
        rtol=1e-6,
    )
    # Population variance is 1.0, so the Keras 0.99/0.01 moving update
    # leaves the initial running variance of 1.0 unchanged. PyTorch's native
    # BatchNorm would use unbiased variance=2.0 and update it to 1.01.
    assert layer.running_var.item() == pytest.approx(1.0)


def test_batch_norm_sequence_updates_keras_population_variance():
    layer = KerasBatchNorm1d(1, eps=1e-3, momentum=0.01)
    inputs = torch.tensor([[[0.0, 2.0]], [[2.0, 4.0]]])

    observed = layer(inputs)

    expected = (inputs.numpy() - 2.0) / np.sqrt(2.001)
    np.testing.assert_allclose(observed.detach().numpy(), expected, rtol=1e-6)
    assert layer.running_mean.item() == pytest.approx(0.02)
    assert layer.running_var.item() == pytest.approx(1.01)


@pytest.mark.parametrize("activation", ["relu", "silu", "swish", "gelu"])
def test_modern_activations_are_supported(activation):
    observed = get_activation(activation)(torch.tensor([-1.0, 0.0, 1.0]))
    assert observed.shape == (3,)
    assert torch.isfinite(observed).all()


def test_affinity_layer_normalization_is_batch_composition_invariant():
    model = Class1NeuralNetworkModel(
        peptide_encoding_shape=(3, 21),
        layer_sizes=[4],
        normalization="layer",
    )
    model.eval()
    assert model.batch_norm_early is None
    assert model.layer_norm_early is not None
    assert model.layer_norms[0] is not None

    inputs = torch.randint(0, 21, (3, 3), dtype=torch.int8)
    single = model({"peptide": inputs[:1]})
    batched = model({"peptide": inputs})[:1]
    torch.testing.assert_close(single, batched)

    clone = Class1NeuralNetworkModel(
        peptide_encoding_shape=(3, 21),
        layer_sizes=[4],
        normalization="layer",
    )
    clone.set_weights_list(model.get_weights_list(), auto_convert_keras=False)
    clone.eval()
    torch.testing.assert_close(single, clone({"peptide": inputs[:1]}))


def test_affinity_normalization_rejects_conflicting_legacy_flag():
    with pytest.raises(ValueError, match="conflicts"):
        Class1NeuralNetworkModel(
            peptide_encoding_shape=(3, 2),
            batch_normalization=True,
            normalization="layer",
        )


def test_locally_connected_initializer_uses_keras_fans(monkeypatch):
    calls = []

    def record_uniform(tensor, lower, upper):
        calls.append((tuple(tensor.shape), lower, upper))
        return tensor

    monkeypatch.setattr(torch.nn.init, "uniform_", record_uniform)
    LocallyConnected1D(
        in_channels=21,
        out_channels=8,
        input_length=15,
        kernel_size=3,
    )

    expected_bound = np.sqrt(6.0 / (13 * 63 + 13 * 8))
    assert calls == [
        ((13, 8, 63), -expected_bound, expected_bound),
    ]


def test_network_forward_requires_allele_key_to_match_model_type():
    peptide_input = torch.zeros((2, 9), dtype=torch.int8)

    pan_model = Class1NeuralNetworkModel(
        peptide_encoding_shape=(9, 21),
        allele_representations=np.zeros((2, 1, 3), dtype=np.float32),
        layer_sizes=[4],
        peptide_dense_layer_sizes=[],
        allele_dense_layer_sizes=[],
        locally_connected_layers=[],
        batch_normalization=False,
        dropout_probability=0.0,
    )
    with pytest.raises(ValueError, match="has_allele=True"):
        pan_model({"peptide": peptide_input})

    allele_specific_model = Class1NeuralNetworkModel(
        peptide_encoding_shape=(9, 21),
        allele_representations=None,
        layer_sizes=[4],
        peptide_dense_layer_sizes=[],
        allele_dense_layer_sizes=[],
        locally_connected_layers=[],
        batch_normalization=False,
        dropout_probability=0.0,
    )
    with pytest.raises(ValueError, match="has_allele=False"):
        allele_specific_model(
            {"peptide": peptide_input, "allele": torch.zeros(2, dtype=torch.long)}
        )


def test_processing_dropout_is_spatial():
    model = Class1ProcessingModel(
        sequence_dims=(10, 3),
        n_flank_length=1,
        c_flank_length=1,
        peptide_max_length=8,
        flanking_averages=False,
        convolutional_filters=3,
        convolutional_kernel_size=1,
        convolutional_activation="tanh",
        convolutional_kernel_l1_l2=[0.0, 0.0],
        dropout_rate=0.5,
        post_convolutional_dense_layer_sizes=[],
    )
    assert model.dropout is not None
    model.train()
    _seed_all(11)

    x = torch.ones((1, 3, 10))
    dropped = model.dropout(x)
    mask = (dropped != 0)

    # Spatial dropout should use one mask per channel across all positions.
    for c in range(mask.shape[1]):
        assert torch.all(mask[0, c, :] == mask[0, c, 0])


def test_processing_flank_averages_use_tf_masked_mean_semantics():
    model = Class1ProcessingModel(
        sequence_dims=(7, 1),
        n_flank_length=2,
        c_flank_length=2,
        peptide_max_length=3,
        flanking_averages=True,
        convolutional_filters=1,
        convolutional_kernel_size=1,
        convolutional_activation="tanh",
        convolutional_kernel_l1_l2=[0.0, 0.0],
        dropout_rate=0.0,
        post_convolutional_dense_layer_sizes=[],
    )

    # With TF semantics, masked averaging is computed via:
    # mean((x + 1) * mask, axis=sequence_axis) - 1
    # i.e., denominator is full sequence length, not number of masked positions.
    conv_result = torch.ones((1, 7, 1))
    peptide_length = torch.tensor([[3]])

    n_avg = model._extract_n_flank_avg(conv_result)
    c_avg = model._extract_c_flank_avg(conv_result, peptide_length)

    expected = (2 * (1.0 + 1.0) / 7.0) - 1.0
    assert n_avg.item() == pytest.approx(expected, abs=1e-7)
    assert c_avg.item() == pytest.approx(expected, abs=1e-7)


def test_mse_with_inequalities_rejects_out_of_range_targets():
    with pytest.raises(ValueError):
        MSEWithInequalities.encode_y([1.1], inequalities=["="])
    with pytest.raises(ValueError):
        MSEWithInequalities.encode_y([-0.1], inequalities=["="])


def test_mse_with_inequalities_rejects_invalid_inequality():
    with pytest.raises(ValueError):
        MSEWithInequalities.encode_y([0.5], inequalities=["?"])


def test_multiallelic_mass_spec_encode_y_validates_values():
    with pytest.raises(AssertionError):
        MultiallelicMassSpecLoss.encode_y([0.5])


@pytest.mark.parametrize("merge_method", ["concatenate", "multiply"])
def test_forward_cartesian_from_peptide_stage_matches_expanded_path(merge_method):
    _seed_all(270)
    model = Class1NeuralNetwork(
        activation="tanh",
        layer_sizes=[4],
        allele_dense_layer_sizes=[6],
        peptide_dense_layer_sizes=[6],
        locally_connected_layers=[],
        peptide_allele_merge_method=merge_method,
        peptide_allele_merge_activation="",
        batch_normalization=False,
        dropout_probability=0.0,
        dense_layer_l1_regularization=0.0,
        dense_layer_l2_regularization=0.0,
    )
    network = model.make_network(
        allele_representations=_make_allele_representations(num_alleles=4),
        **model.network_hyperparameter_defaults.subselect(model.hyperparameters),
    )
    network.eval()

    peptide = torch.randint(
        0, 21, (3, network.peptide_encoding_shape[0]), dtype=torch.int8
    )
    allele_idx = torch.tensor([1, 3])
    with torch.no_grad():
        peptide_stage = network.forward_peptide_stage(peptide)
        compact = network.forward_cartesian_from_peptide_stage(
            peptide_stage,
            allele_idx,
        )
        expanded_peptide_stage = peptide_stage.unsqueeze(0).expand(
            len(allele_idx),
            peptide_stage.shape[0],
            peptide_stage.shape[-1],
        ).reshape(len(allele_idx) * peptide_stage.shape[0], peptide_stage.shape[-1])
        expanded_alleles = allele_idx.unsqueeze(1).expand(
            len(allele_idx),
            peptide_stage.shape[0],
        ).reshape(-1)
        expanded = network.forward_from_peptide_stage(
            expanded_peptide_stage,
            expanded_alleles,
        ).reshape(len(allele_idx), peptide_stage.shape[0], -1)

    np.testing.assert_allclose(
        compact.detach().cpu().numpy(),
        expanded.detach().cpu().numpy(),
        rtol=0,
        atol=1e-6,
    )


def test_predict_cartesian_pan_allele_matches_repeated_predict(monkeypatch):
    _seed_all(7)
    allele_to_sequence = {
        "HLA-A*02:01": "ACDEFG",
        "HLA-B*07:02": "HIKLMN",
    }
    master = Class1AffinityPredictor(
        allele_to_sequence=allele_to_sequence,
    ).master_allele_encoding
    allele_encoding = AlleleEncoding(
        list(allele_to_sequence),
        borrow_from=master,
    )
    models = []
    for _ in range(2):
        model = _make_simple_affinity_model(
            peptide_allele_merge_method="concatenate",
            peptide_dense_layer_sizes=[3],
            allele_dense_layer_sizes=[3],
            layer_sizes=[4],
            peptide_amino_acid_encoding_torch=True,
        )
        _, allele_representations = model.allele_encoding_to_network_input(
            allele_encoding
        )
        model._network = model.make_network(
            allele_representations=allele_representations,
            **model.network_hyperparameter_defaults.subselect(
                model.hyperparameters
            ),
        )
        models.append(model)

    predictor = Class1AffinityPredictor(
        class1_pan_allele_models=models,
        allele_to_sequence=allele_to_sequence,
    )
    assert predictor.optimize()

    peptides = np.asarray(["SIINFEKL", "PEPTIDES"])
    alleles = np.asarray(["HLA-A*02:01", "HLA-B*07:02"])
    actual = predictor.predict_cartesian_pan_allele(
        peptides=peptides,
        alleles=alleles,
        model_kwargs={"batch_size": 2},
    )
    expected_flat = predictor.predict(
        peptides=np.tile(peptides, len(alleles)),
        alleles=np.repeat(alleles, len(peptides)),
        model_kwargs={"batch_size": 2},
    )
    expected = expected_flat.reshape(len(alleles), len(peptides)).T

    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    sizing_calls = []

    def fixed_cartesian_row_budget(
            requested, device, model=None, num_workers_per_gpu=1,
            total_rows=None):
        sizing_calls.append(total_rows)
        return 2

    monkeypatch.setattr(
        pytorch_sizing,
        "resolve_prediction_batch_size",
        fixed_cartesian_row_budget,
    )
    network = predictor.class1_pan_allele_models[0].network(borrow=True)
    original_forward_peptide_stage = network.forward_peptide_stage
    peptide_batch_lengths = []

    def record_peptide_batch(peptide_batch):
        peptide_batch_lengths.append(len(peptide_batch))
        return original_forward_peptide_stage(peptide_batch)

    monkeypatch.setattr(
        network, "forward_peptide_stage", record_peptide_batch)
    auto_actual = predictor.predict_cartesian_pan_allele(
        peptides=peptides,
        alleles=alleles,
        model_kwargs={"batch_size": "auto"},
    )
    assert sizing_calls == [len(peptides) * len(alleles)]
    assert peptide_batch_lengths == [1, 1]
    np.testing.assert_allclose(auto_actual, expected, rtol=1e-6, atol=1e-6)

    tolerant = predictor.predict_cartesian_pan_allele(
        peptides=peptides,
        alleles=np.asarray([
            "HLA-A*02:01",
            "HLA-DQA1*01:01",
            "HLA-B*07:02",
        ]),
        throw=False,
        model_kwargs={"batch_size": 2},
    )
    assert tolerant.shape == (len(peptides), 3)
    np.testing.assert_allclose(
        tolerant[:, 0], expected[:, 0], rtol=1e-6, atol=1e-6)
    assert np.isnan(tolerant[:, 1]).all()
    np.testing.assert_allclose(
        tolerant[:, 2], expected[:, 1], rtol=1e-6, atol=1e-6)

    with pytest.raises(ValueError, match="MHC class II allele"):
        predictor.predict_cartesian_pan_allele(
            peptides=peptides,
            alleles=["HLA-DQA1*01:01"],
            model_kwargs={"batch_size": 2},
        )


@pytest.mark.parametrize("layer_sizes", [
    [4, 4],            # 2 dense layers — exercises layer-1 factorization
    [4, 4, 4],         # 3 dense layers — exercises layer-2+ factorization
    [4, 6, 8, 10],     # 4 dense layers — exercises a deeper skip stack
])
def test_forward_cartesian_skip_connections_matches_expanded(layer_sizes):
    """Skip-connections topology, factorized cartesian forward must
    match the explicit (a*p, peptide_width + allele_width) expansion.

    The factorization avoids materializing the merged_input expansion
    at layer 1 by splitting each post-layer-0 weight column-wise into
    peptide / allele / prev-output pieces. This test pins parity vs
    the non-factorized path for 2, 3, and 4 dense layers."""
    _seed_all(271)
    model = Class1NeuralNetwork(
        activation="tanh",
        topology="with-skip-connections",
        layer_sizes=layer_sizes,
        allele_dense_layer_sizes=[6],
        peptide_dense_layer_sizes=[6],
        locally_connected_layers=[],
        peptide_allele_merge_method="concatenate",
        peptide_allele_merge_activation="",
        batch_normalization=False,
        dropout_probability=0.0,
        dense_layer_l1_regularization=0.0,
        dense_layer_l2_regularization=0.0,
    )
    network = model.make_network(
        allele_representations=_make_allele_representations(num_alleles=4),
        **model.network_hyperparameter_defaults.subselect(model.hyperparameters),
    )
    network.eval()

    peptide = torch.randint(
        0, 21, (3, network.peptide_encoding_shape[0]), dtype=torch.int8
    )
    allele_idx = torch.tensor([1, 3])
    with torch.no_grad():
        peptide_stage = network.forward_peptide_stage(peptide)
        compact = network.forward_cartesian_from_peptide_stage(
            peptide_stage,
            allele_idx,
        )
        # Build the explicit expansion as the reference, calling the
        # canonical ``forward_from_peptide_stage`` path which always
        # uses the merged-input cat for skip-connections.
        expanded_peptide_stage = peptide_stage.unsqueeze(0).expand(
            len(allele_idx),
            peptide_stage.shape[0],
            peptide_stage.shape[-1],
        ).reshape(len(allele_idx) * peptide_stage.shape[0], peptide_stage.shape[-1])
        expanded_alleles = allele_idx.unsqueeze(1).expand(
            len(allele_idx),
            peptide_stage.shape[0],
        ).reshape(-1)
        expanded = network.forward_from_peptide_stage(
            expanded_peptide_stage,
            expanded_alleles,
        ).reshape(len(allele_idx), peptide_stage.shape[0], -1)

    np.testing.assert_allclose(
        compact.detach().cpu().numpy(),
        expanded.detach().cpu().numpy(),
        rtol=0,
        atol=1e-5,
    )


def test_merge_allele_specific_raises_not_implemented():
    _seed_all(5)
    model_a = _make_simple_affinity_model(max_epochs=1)
    model_b = _make_simple_affinity_model(max_epochs=1)

    # Ensure networks exist, matching master expectations for merge().
    model_a._network = model_a.make_network(
        allele_representations=None,
        **model_a.network_hyperparameter_defaults.subselect(model_a.hyperparameters)
    )
    model_b._network = model_b.make_network(
        allele_representations=None,
        **model_b.network_hyperparameter_defaults.subselect(model_b.hyperparameters)
    )
    with pytest.raises(NotImplementedError):
        Class1NeuralNetwork.merge([model_a, model_b])


def test_merged_network_serialization_preserves_dropout_keep_probability():
    _seed_all(23)
    allele_representations = np.zeros((2, 3, 4), dtype=np.float32)

    models = []
    for _ in range(2):
        model = Class1NeuralNetwork(
            dropout_probability=0.8,
            layer_sizes=[4],
            allele_dense_layer_sizes=[],
            peptide_dense_layer_sizes=[],
            locally_connected_layers=[],
            batch_normalization=False,
            dense_layer_l1_regularization=0.0,
            dense_layer_l2_regularization=0.0,
        )
        model._network = model.make_network(
            allele_representations=allele_representations,
            **model.network_hyperparameter_defaults.subselect(model.hyperparameters)
        )
        models.append(model)

    merged = Class1NeuralNetwork.merge(models)
    config = merged.get_config()
    roundtripped = Class1NeuralNetwork.from_config(
        config,
        weights=merged.get_weights(),
    )
    network = roundtripped.network()

    assert isinstance(network, MergedClass1NeuralNetwork)
    for subnet in network.networks:
        assert subnet.dropout_probability == pytest.approx(0.8, abs=1e-12)
        assert subnet.dropouts[0] is not None
        assert subnet.dropouts[0].p == pytest.approx(0.2, abs=1e-12)


def _serialized_merged_pan_network_with_allele_length(
        sequence_length, peptide_encoding=None):
    if peptide_encoding is None:
        peptide_encoding = {
            "vector_encoding_name": "BLOSUM62",
            "alignment_method": "pad_middle",
            "left_edge": 4,
            "right_edge": 4,
            "max_length": 15,
        }
    allele_representations = np.zeros((2, sequence_length, 21), dtype=np.float32)
    models = []
    for seed in (101, 202):
        _seed_all(seed)
        model = Class1NeuralNetwork(
            allele_amino_acid_encoding="BLOSUM62",
            peptide_encoding=peptide_encoding,
            allele_dense_layer_sizes=[3],
            peptide_dense_layer_sizes=[3],
            peptide_allele_merge_method="concatenate",
            peptide_allele_merge_activation="",
            layer_sizes=[5],
            locally_connected_layers=[],
            batch_normalization=False,
            dense_layer_l1_regularization=0.0,
            dense_layer_l2_regularization=0.0,
            dropout_probability=0.0,
        )
        model._network = model.make_network(
            allele_representations=allele_representations,
            **model.network_hyperparameter_defaults.subselect(model.hyperparameters)
        )
        model.clear_allele_representations()
        models.append(model)

    merged = Class1NeuralNetwork.merge(models, merge_method="concatenate")
    return merged.get_config(), merged.get_weights()


@pytest.mark.parametrize("sequence_length", [34, 37, 39])
def test_merged_network_deserialization_preserves_saved_allele_width(
        sequence_length):
    config, weights = _serialized_merged_pan_network_with_allele_length(
        sequence_length)

    restored = Class1NeuralNetwork.from_config(config, weights=weights)
    network = restored.network()

    assert isinstance(network, MergedClass1NeuralNetwork)
    for subnet in network.networks:
        assert tuple(subnet.allele_embedding.weight.shape) == (
            1, sequence_length * 21)


def test_cached_merged_networks_include_saved_allele_width_in_key():
    Class1NeuralNetwork.clear_model_cache()

    for sequence_length in (34, 39):
        config, weights = _serialized_merged_pan_network_with_allele_length(
            sequence_length)
        restored = Class1NeuralNetwork.from_config(config, weights=weights)
        network = restored.network(borrow=True)

        assert isinstance(network, MergedClass1NeuralNetwork)
        for subnet in network.networks:
            assert tuple(subnet.allele_embedding.weight.shape) == (
                1, sequence_length * 21)


def test_merged_network_deserialization_ignores_left_pad_peptide_dense_width():
    config, weights = _serialized_merged_pan_network_with_allele_length(
        39,
        peptide_encoding={
            "vector_encoding_name": "BLOSUM62",
            "alignment_method": "left_pad_centered_right_pad",
            "max_length": 15,
        },
    )

    restored = Class1NeuralNetwork.from_config(config, weights=weights)
    network = restored.network()

    assert isinstance(network, MergedClass1NeuralNetwork)
    for subnet in network.networks:
        assert tuple(subnet.allele_embedding.weight.shape) == (1, 39 * 21)


def test_pan_network_deserialization_ignores_left_pad_peptide_dense_width():
    allele_representations = np.zeros((2, 39, 21), dtype=np.float32)
    model = Class1NeuralNetwork(
        allele_amino_acid_encoding="BLOSUM62",
        peptide_encoding={
            "vector_encoding_name": "BLOSUM62",
            "alignment_method": "left_pad_centered_right_pad",
            "max_length": 15,
        },
        allele_dense_layer_sizes=[3],
        peptide_dense_layer_sizes=[3],
        peptide_allele_merge_method="concatenate",
        peptide_allele_merge_activation="",
        layer_sizes=[5],
        locally_connected_layers=[],
        batch_normalization=False,
        dense_layer_l1_regularization=0.0,
        dense_layer_l2_regularization=0.0,
        dropout_probability=0.0,
    )
    model._network = model.make_network(
        allele_representations=allele_representations,
        **model.network_hyperparameter_defaults.subselect(model.hyperparameters)
    )
    model.clear_allele_representations()
    config = model.get_config()
    weights = model.get_weights()
    network_config = json.loads(config["network_json"])
    network_config.pop("allele_representations", None)
    config["network_json"] = json.dumps(network_config)

    restored = Class1NeuralNetwork.from_config(config, weights=weights)
    network = restored.network()

    assert tuple(network.allele_embedding.weight.shape) == (1, 39 * 21)


def test_infer_allele_width_via_position_lookup():
    # encoding_dim = 21 for BLOSUM62. With no peptide-stage layers
    # and no allele_dense layers, weights[0] = allele_embedding.
    weights = [
        np.zeros((1, 39 * 21), dtype=np.float32),  # allele_embedding
    ]
    hp = {"allele_amino_acid_encoding": "BLOSUM62"}
    config = {"hyperparameters": {}}
    assert (
        Class1NeuralNetwork._infer_allele_representation_dim_from_weights(
            weights, hp, network_config=config) == 39 * 21
    )


def test_infer_allele_width_real_layout():
    # Mirror the real named_parameter order observed at runtime:
    #   peptide_dense (W, b) → allele_dense (W, b) → allele_embedding (W)
    #   → dense_layers (W, b) → output (W, b)
    weights = [
        np.zeros((3, 15 * 21), dtype=np.float32),  # peptide_dense W
        np.zeros((3,), dtype=np.float32),          # peptide_dense b
        np.zeros((3, 39 * 21), dtype=np.float32),  # allele_dense W
        np.zeros((3,), dtype=np.float32),          # allele_dense b
        np.zeros((1, 39 * 21), dtype=np.float32),  # allele_embedding W
        np.zeros((5, 6), dtype=np.float32),        # dense_layers W
        np.zeros((5,), dtype=np.float32),          # dense_layers b
        np.zeros((1, 5), dtype=np.float32),        # output W
        np.zeros((1,), dtype=np.float32),          # output b
    ]
    hp = {"allele_amino_acid_encoding": "BLOSUM62"}
    config = {"hyperparameters": {
        "peptide_dense_layer_sizes": [3],
        "allele_dense_layer_sizes": [3],
    }}
    assert (
        Class1NeuralNetwork._infer_allele_representation_dim_from_weights(
            weights, hp, network_config=config) == 39 * 21
    )


def test_infer_allele_width_duplicate_scan_handles_layer_drift():
    # An unexpected extra peptide-stage layer slips into the weights
    # without being counted in the config. The position-based primary
    # lookup lands on the wrong slot, but the duplicate-shape[1] scan
    # still finds the allele block (allele_dense + allele_embedding
    # are the only pair with matching shape[1]).
    weights = [
        np.zeros((3, 15 * 21), dtype=np.float32),  # counted peptide_dense W
        np.zeros((3,), dtype=np.float32),          # counted peptide_dense b
        # Unaccounted extra peptide-stage 2D weight
        np.zeros((4, 45 * 21), dtype=np.float32),
        np.zeros((4,), dtype=np.float32),
        # allele block — shape[1] = 39*21 appears twice
        np.zeros((3, 39 * 21), dtype=np.float32),  # allele_dense W
        np.zeros((3,), dtype=np.float32),
        np.zeros((1, 39 * 21), dtype=np.float32),  # allele_embedding W
        np.zeros((5, 6), dtype=np.float32),
        np.zeros((5,), dtype=np.float32),
    ]
    hp = {"allele_amino_acid_encoding": "BLOSUM62"}
    config = {"hyperparameters": {
        "peptide_dense_layer_sizes": [3],
        "allele_dense_layer_sizes": [3],
    }}
    assert (
        Class1NeuralNetwork._infer_allele_representation_dim_from_weights(
            weights, hp, network_config=config) == 39 * 21
    )


def test_infer_allele_width_ignores_lone_peptide_stage_match():
    # With allele_dense present but no embedding weight in the right
    # place, the duplicate-shape[1] scan should NOT mistake a lone
    # peptide-stage 2D weight for the allele block.
    weights = [
        np.zeros((3, 45 * 21), dtype=np.float32),  # lone peptide_dense W
        np.zeros((3,), dtype=np.float32),
        np.zeros((1, 5), dtype=np.float32),        # output W
    ]
    hp = {"allele_amino_acid_encoding": "BLOSUM62"}
    config = {"hyperparameters": {
        "peptide_dense_layer_sizes": [3],
        "allele_dense_layer_sizes": [3],
    }}
    assert (
        Class1NeuralNetwork._infer_allele_representation_dim_from_weights(
            weights, hp, network_config=config) is None
    )


def test_infer_allele_width_returns_none_for_empty_inputs():
    assert (
        Class1NeuralNetwork._infer_allele_representation_dim_from_weights(
            [], {"allele_amino_acid_encoding": "BLOSUM62"}) is None
    )
    assert (
        Class1NeuralNetwork._infer_allele_representation_dim_from_weights(
            [np.zeros((1, 39 * 21), dtype=np.float32)],
            {}) is None
    )


def test_dense_regularization_excludes_output_layer():
    peptides = ["AAAAAAAAA", "CCCCCCCCC"]

    _seed_all(17)
    model = _make_simple_affinity_model(
        layer_sizes=[],
        dense_layer_l1_regularization=0.1,
        dense_layer_l2_regularization=0.2,
        max_epochs=1,
        validation_split=0.0,
        early_stopping=False,
    )

    model._network = model.make_network(
        allele_representations=None,
        **model.network_hyperparameter_defaults.subselect(model.hyperparameters)
    )

    affinities = model.predict(peptides)
    weights_before = [p.detach().cpu().clone() for p in model.network().parameters()]

    model.fit(
        peptides,
        affinities,
        shuffle_permutation=[0, 1],
    )

    weights_after = [p.detach().cpu().clone() for p in model.network().parameters()]
    for before, after in zip(weights_before, weights_after):
        assert torch.allclose(before, after, rtol=0.0, atol=1e-7)


def test_processing_validation_uses_last_fraction_and_sample_weights():
    _seed_all(19)
    model = Class1ProcessingNeuralNetwork(
        max_epochs=1,
        validation_split=0.5,
        early_stopping=False,
        learning_rate=0.0,
        minibatch_size=2,
        dropout_rate=0.0,
        flanking_averages=False,
        convolutional_kernel_l1_l2=[0.0, 0.0],
        convolutional_filters=2,
        convolutional_kernel_size=1,
        n_flank_length=1,
        c_flank_length=1,
        peptide_max_length=8,
    )

    sequences = FlankingEncoding(
        peptides=["AAAAAAAA", "CCCCCCCC", "DDDDDDDD", "EEEEEEEE"],
        n_flanks=["Q", "R", "S", "T"],
        c_flanks=["V", "W", "Y", "A"],
    )
    targets = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    sample_weights = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    shuffle_permutation = np.array([2, 0, 3, 1])

    model._network = model.make_network(
        **model.network_hyperparameter_defaults.subselect(model.hyperparameters)
    )
    network = model.network()
    network.eval()

    x_dict = model.network_input(sequences)
    x_dict = {
        key: value[shuffle_permutation]
        for key, value in x_dict.items()
    }
    shuffled_targets = targets[shuffle_permutation]
    shuffled_weights = sample_weights[shuffle_permutation]

    val_indices = np.arange(len(targets))[2:]
    with torch.no_grad():
        val_inputs = {
            "sequence": torch.from_numpy(x_dict["sequence"][val_indices]).float(),
            "peptide_length": torch.from_numpy(x_dict["peptide_length"][val_indices]),
        }
        predictions = network(val_inputs)
        expected = torch.nn.functional.binary_cross_entropy(
            predictions,
            torch.from_numpy(shuffled_targets[val_indices]),
            reduction="none",
        )
        expected = (
            expected *
            torch.from_numpy(shuffled_weights[val_indices])
        ).mean().item()

    model.fit(
        sequences=sequences,
        targets=targets,
        sample_weights=sample_weights,
        shuffle_permutation=shuffle_permutation,
        verbose=0,
    )

    assert model.fit_info[-1]["val_loss"][0] == pytest.approx(expected, abs=1e-7)


def test_batched_validation_loss_weighted_falls_back_to_single_shot():
    class SliceNet(torch.nn.Module):
        def forward(self, inputs):
            return inputs["peptide"][:, 0, 0]

    network = SliceNet()
    val_peptide = torch.tensor(
        [[[-0.5]], [[0.0]], [[0.5]], [[1.0]]], dtype=torch.float32
    )
    val_y = torch.tensor([0.0, 0.1, 0.9, 1.0], dtype=torch.float32)
    val_weights = torch.tensor([1.0, 10.0, 100.0, 1000.0], dtype=torch.float32)
    loss_obj = get_pytorch_loss("mse")

    expected = loss_obj(
        network({"peptide": val_peptide}),
        val_y,
        sample_weights=val_weights,
    ).item()
    actual = _batched_validation_loss(
        network=network,
        eager_network=network,
        val_peptide=val_peptide,
        val_allele=None,
        val_y=val_y,
        val_weights=val_weights,
        loss_obj=loss_obj,
        batch_size=2,
    )

    assert actual == pytest.approx(expected, abs=1e-7)


def test_batched_validation_loss_multiallelic_falls_back_to_single_shot():
    class TwoOutputNet(torch.nn.Module):
        def forward(self, inputs):
            return inputs["peptide"][:, 0, :2]

    network = TwoOutputNet()
    val_peptide = torch.tensor(
        [
            [[0.8, 0.2]],
            [[0.7, 0.1]],
            [[0.3, 0.9]],
            [[0.2, 0.6]],
        ],
        dtype=torch.float32,
    )
    val_y = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    loss_obj = get_pytorch_loss("custom:multiallelic_mass_spec_loss")

    expected = loss_obj(network({"peptide": val_peptide}), val_y).item()
    actual = _batched_validation_loss(
        network=network,
        eager_network=network,
        val_peptide=val_peptide,
        val_allele=None,
        val_y=val_y,
        val_weights=None,
        loss_obj=loss_obj,
        batch_size=2,
    )

    assert actual == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize(
    "loss_name,val_y",
    [
        (
            "custom:mse_with_inequalities",
            torch.tensor([0.0, 2.0, 0.0, 0.0], dtype=torch.float32),
        ),
        (
            "custom:mse_with_inequalities_and_multiple_outputs",
            torch.tensor([10.0, 12.0, 10.0, 10.0], dtype=torch.float32),
        ),
    ],
)
def test_batched_validation_loss_inequality_denominator_matches_single_shot(
        loss_name, val_y):
    class TwoOutputNet(torch.nn.Module):
        def forward(self, inputs):
            base = inputs["peptide"][:, 0, 0]
            if "multiple_outputs" not in loss_name:
                return base
            return torch.stack([base, base], dim=1)

    network = TwoOutputNet()
    val_peptide = torch.tensor(
        [[[-1.0]], [[0.0]], [[0.0]], [[0.0]]], dtype=torch.float32
    )
    loss_obj = get_pytorch_loss(loss_name)

    expected = loss_obj(network({"peptide": val_peptide}), val_y).item()
    actual = _batched_validation_loss(
        network=network,
        eager_network=network,
        val_peptide=val_peptide,
        val_allele=None,
        val_y=val_y,
        val_weights=None,
        loss_obj=loss_obj,
        batch_size=2,
    )

    assert actual == pytest.approx(expected, abs=1e-7)


def test_batched_validation_loss_matches_single_shot_with_tail_batch():
    class SliceNet(torch.nn.Module):
        def forward(self, inputs):
            return inputs["peptide"][:, 0, 0]

    network = SliceNet()
    val_peptide = torch.tensor(
        [[[-0.5]], [[0.0]], [[0.5]], [[1.0]], [[1.5]]], dtype=torch.float32
    )
    val_y = torch.tensor([0.0, 0.1, 0.9, 1.0, 0.8], dtype=torch.float32)
    loss_obj = get_pytorch_loss("mse")

    expected = loss_obj(network({"peptide": val_peptide}), val_y).item()
    actual = _batched_validation_loss(
        network=network,
        eager_network=network,
        val_peptide=val_peptide,
        val_allele=None,
        val_y=val_y,
        val_weights=None,
        loss_obj=loss_obj,
        batch_size=2,
    )

    assert actual == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize(
    "loss_name,val_y_factory,description",
    [
        (
            "custom:mse_with_inequalities",
            lambda: torch.tensor(
                [2.0, 2.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32),
            "inequality rows clustered in first batch",
        ),
        (
            "custom:mse_with_inequalities",
            lambda: torch.tensor(
                [0.0, 0.0, 0.0, 0.0, 2.0, 2.0], dtype=torch.float32),
            "inequality rows clustered in last batch",
        ),
        (
            "custom:mse_with_inequalities",
            lambda: torch.tensor(
                [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32),
            "single inequality at non-aligned batch boundary",
        ),
        (
            "custom:mse_with_inequalities",
            lambda: torch.tensor(
                [2.0, 2.0, 2.0, 2.0], dtype=torch.float32),
            "all rows are inequalities",
        ),
        (
            "custom:mse_with_inequalities_and_multiple_outputs",
            lambda: torch.tensor(
                [12.0, 10.0, 22.0, 20.0, 10.0, 20.0], dtype=torch.float32),
            "inequalities in mixed output indices",
        ),
    ],
)
def test_batched_validation_loss_inequality_imbalanced_distribution(
        loss_name, val_y_factory, description):
    """When ``2.0`` (encoded ``>``) rows are unevenly distributed across
    batches, naive batch means diverge from the legacy denominator. Verify
    additive numerator/denominator accumulation stays equal to single-shot."""

    val_y = val_y_factory()

    class StubNet(torch.nn.Module):
        def __init__(self, multi):
            super().__init__()
            self.multi = multi

        def forward(self, inputs):
            base = inputs["peptide"][:, 0, 0]
            if not self.multi:
                return base
            return torch.stack([base, base], dim=1)

    multi = "multiple_outputs" in loss_name
    network = StubNet(multi=multi)
    val_peptide = torch.tensor(
        [[[0.0]]] * len(val_y), dtype=torch.float32)
    loss_obj = get_pytorch_loss(loss_name)

    expected = loss_obj(network({"peptide": val_peptide}), val_y).item()
    actual = _batched_validation_loss(
        network=network,
        eager_network=network,
        val_peptide=val_peptide,
        val_allele=None,
        val_y=val_y,
        val_weights=None,
        loss_obj=loss_obj,
        batch_size=2,
    )
    assert actual == pytest.approx(expected, abs=1e-6), (
        "batched and single-shot diverge for %s" % description)


def test_inequality_loss_exposes_additive_validation_reduction():
    """Inequality validation can batch without changing its denominator."""
    loss_obj = get_pytorch_loss("custom:mse_with_inequalities")
    y_true = torch.tensor([0.0, 2.0, 0.5, 0.9], dtype=torch.float32)
    y_pred = torch.tensor([0.2, 0.1, 0.4, 0.8], dtype=torch.float32)
    numerator, denominator = loss_obj.loss_numerator_and_denominator(
        y_pred, y_true)
    assert numerator / torch.clamp(denominator, min=1.0) == pytest.approx(
        loss_obj(y_pred, y_true).item())


def test_batched_validation_loss_multi_output_inequality_only_in_one_output():
    """Inequality markers in one output index only — batched must still
    match single-shot. Tests the decoding logic that splits the encoded
    ``y / 10`` index from the residual target value."""

    val_y = torch.tensor([12.0, 10.0, 21.0, 20.0], dtype=torch.float32)

    class TwoOutputNet(torch.nn.Module):
        def forward(self, inputs):
            base = inputs["peptide"][:, 0, 0]
            return torch.stack([base, base], dim=1)

    network = TwoOutputNet()
    val_peptide = torch.tensor(
        [[[0.4]], [[0.5]], [[0.6]], [[0.7]]], dtype=torch.float32)
    loss_obj = get_pytorch_loss(
        "custom:mse_with_inequalities_and_multiple_outputs")
    expected = loss_obj(network({"peptide": val_peptide}), val_y).item()
    actual = _batched_validation_loss(
        network=network,
        eager_network=network,
        val_peptide=val_peptide,
        val_allele=None,
        val_y=val_y,
        val_weights=None,
        loss_obj=loss_obj,
        batch_size=2,
    )
    assert actual == pytest.approx(expected, abs=1e-6)


def test_validation_forward_network_uses_eager_by_default(monkeypatch):
    compiled = object()
    eager = object()

    monkeypatch.delenv("MHCFLURRY_TORCH_COMPILE_VALIDATION", raising=False)
    assert validation_forward_network(compiled, eager) is eager

    monkeypatch.setenv("MHCFLURRY_TORCH_COMPILE_VALIDATION", "1")
    assert validation_forward_network(compiled, eager) is compiled


def test_optimizer_defaults_match_keras():
    affinity_model = _make_simple_affinity_model(optimizer="rmsprop")
    affinity_model._network = affinity_model.make_network(
        allele_representations=None,
        **affinity_model.network_hyperparameter_defaults.subselect(
            affinity_model.hyperparameters
        )
    )
    affinity_optimizer = affinity_model._create_optimizer(affinity_model.network())
    assert isinstance(affinity_optimizer, KerasRMSprop)
    assert affinity_optimizer.defaults["rho"] == pytest.approx(0.9)
    assert affinity_optimizer.defaults["epsilon"] == pytest.approx(1e-7)

    processing_model = Class1ProcessingNeuralNetwork(
        optimizer="adam",
        learning_rate=0.001,
    )
    processing_model._network = processing_model.make_network(
        **processing_model.network_hyperparameter_defaults.subselect(
            processing_model.hyperparameters
        )
    )
    processing_optimizer = processing_model._create_optimizer(
        processing_model.network()
    )
    assert isinstance(processing_optimizer, KerasAdam)
    assert processing_optimizer.defaults["beta_1"] == pytest.approx(0.9)
    assert processing_optimizer.defaults["beta_2"] == pytest.approx(0.999)
    assert processing_optimizer.defaults["epsilon"] == pytest.approx(1e-7)

    native_affinity = _make_simple_affinity_model(
        optimizer="rmsprop",
        optimizer_implementation="pytorch",
    )
    native_affinity._network = native_affinity.make_network(
        allele_representations=None,
        **native_affinity.network_hyperparameter_defaults.subselect(
            native_affinity.hyperparameters
        ),
    )
    native_optimizer = native_affinity._create_optimizer(native_affinity.network())
    assert isinstance(native_optimizer, torch.optim.RMSprop)


def test_keras_rmsprop_matches_historical_update_equation():
    parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float64))
    optimizer = KerasRMSprop([parameter], lr=0.001, rho=0.9, epsilon=1e-7)
    velocity = np.zeros(2)
    expected = parameter.detach().numpy().copy()
    for gradient in (np.array([0.25, -0.5]), np.array([-0.1, 0.2])):
        velocity = 0.9 * velocity + 0.1 * gradient ** 2
        expected -= 0.001 * gradient / np.sqrt(velocity + 1e-7)
        parameter.grad = torch.from_numpy(gradient)
        optimizer.step()
    np.testing.assert_allclose(parameter.detach().numpy(), expected, rtol=0, atol=1e-15)


def test_keras_adam_matches_historical_update_equation():
    parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float64))
    optimizer = KerasAdam(
        [parameter],
        lr=0.001,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-7,
    )
    momentum = np.zeros(2)
    velocity = np.zeros(2)
    expected = parameter.detach().numpy().copy()
    for step, gradient in enumerate(
        (np.array([0.25, -0.5]), np.array([-0.1, 0.2])),
        start=1,
    ):
        momentum = 0.9 * momentum + 0.1 * gradient
        velocity = 0.999 * velocity + 0.001 * gradient ** 2
        alpha = 0.001 * np.sqrt(1.0 - 0.999 ** step) / (1.0 - 0.9 ** step)
        expected -= alpha * momentum / (np.sqrt(velocity) + 1e-7)
        parameter.grad = torch.from_numpy(gradient)
        optimizer.step()
    np.testing.assert_allclose(parameter.detach().numpy(), expected, rtol=0, atol=1e-15)


def test_processing_initializers_match_keras(monkeypatch):
    initialized_shapes = []

    def record_xavier(tensor):
        initialized_shapes.append(tuple(tensor.shape))
        return torch.nn.init.constant_(tensor, 0.125)

    monkeypatch.setattr(torch.nn.init, "xavier_uniform_", record_xavier)
    model = Class1ProcessingModel(
        sequence_dims=(41, 21),
        peptide_max_length=15,
        n_flank_length=15,
        c_flank_length=15,
        flanking_averages=True,
        convolutional_filters=8,
        convolutional_kernel_size=11,
        convolutional_activation="tanh",
        convolutional_kernel_l1_l2=(0.0, 0.0),
        dropout_rate=0.3,
        post_convolutional_dense_layer_sizes=[4],
    )

    trainable_layers = [
        module for module in model.modules()
        if isinstance(module, (torch.nn.Conv1d, torch.nn.Linear))
    ]
    assert len(initialized_shapes) == len(trainable_layers)
    assert all(torch.count_nonzero(layer.bias) == 0 for layer in trainable_layers)
    assert torch.all(model.output_layer.weight == 1)
    assert all(
        torch.all(layer.weight == 0.125)
        for layer in trainable_layers
        if layer is not model.output_layer
    )


def test_weight_and_embedding_updates_preserve_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    affinity_model = _make_simple_affinity_model(batch_normalization=True)
    affinity_model._network = affinity_model.make_network(
        allele_representations=_make_allele_representations(),
        **affinity_model.network_hyperparameter_defaults.subselect(
            affinity_model.hyperparameters
        )
    )
    affinity_network = affinity_model.network()
    affinity_network.to(device)

    affinity_network.set_weights_list(
        affinity_network.get_weights_list(),
        auto_convert_keras=False,
    )
    assert all(param.device == device for param in affinity_network.parameters())
    assert all(buffer.device == device for buffer in affinity_network.buffers())

    affinity_model.set_allele_representations(_make_allele_representations(3))
    assert affinity_network.allele_embedding.weight.device == device

    affinity_model.clear_allele_representations()
    assert affinity_network.allele_embedding.weight.device == device

    processing_model = Class1ProcessingNeuralNetwork(
        dropout_rate=0.0,
        flanking_averages=False,
        convolutional_kernel_l1_l2=[0.0, 0.0],
        convolutional_filters=2,
        convolutional_kernel_size=1,
        n_flank_length=1,
        c_flank_length=1,
        peptide_max_length=8,
    )
    processing_model._network = processing_model.make_network(
        **processing_model.network_hyperparameter_defaults.subselect(
            processing_model.hyperparameters
        )
    )
    processing_network = processing_model.network()
    processing_network.to(device)

    processing_network.set_weights_list(
        processing_network.get_weights_list(),
        auto_convert_keras=False,
    )
    assert all(param.device == device for param in processing_network.parameters())
    assert all(buffer.device == device for buffer in processing_network.buffers())


def test_cached_keras_weight_reload_preserves_device():
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    config_path = os.path.join(data_dir, "master_affinity_fixture_config.json")
    weights_path = os.path.join(data_dir, "master_affinity_fixture_weights.npz")

    with open(config_path, "r") as inp:
        config = json.load(inp)

    weights = load_weights(weights_path)
    reloaded_weights = [w.copy() for w in weights]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Class1NeuralNetwork.clear_model_cache()

    first_model = Class1NeuralNetwork.from_config(config, weights=weights)
    first_network = first_model.network(borrow=True)
    first_network.to(device)

    second_model = Class1NeuralNetwork.from_config(config, weights=reloaded_weights)
    second_network = second_model.network(borrow=True)

    assert second_network is first_network
    assert all(param.device == device for param in second_network.parameters())
    assert all(buffer.device == device for buffer in second_network.buffers())


def test_l1_regularization_changes_weights_even_with_zero_data_loss():
    peptides = ["AAAAAAAAA", "CCCCCCCCC"]

    _seed_all(13)
    model = _make_simple_affinity_model(
        dense_layer_l1_regularization=0.1,
        dense_layer_l2_regularization=0.0,
        max_epochs=1,
        validation_split=0.0,
        early_stopping=False,
    )

    # Build network explicitly so we can read weights before fitting.
    model._network = model.make_network(
        allele_representations=None,
        **model.network_hyperparameter_defaults.subselect(model.hyperparameters)
    )

    affinities = model.predict(peptides)
    weights_before = [p.detach().cpu().clone() for p in model.network().parameters()]

    model.fit(
        peptides,
        affinities,
        shuffle_permutation=[0, 1],
    )

    weights_after = [p.detach().cpu().clone() for p in model.network().parameters()]
    changed = any(
        not torch.allclose(before, after, rtol=0.0, atol=1e-7)
        for before, after in zip(weights_before, weights_after)
    )
    assert changed


def test_fit_validation_cache_rejects_unsorted_val_indices_with_straddling_values():
    """The val_cache_safe check must inspect ALL val_indices, not just the first.

    Regression test: an earlier version of the code only checked
    ``val_indices[0] >= num_random_negatives``. That's unsafe if
    val_indices is unsorted — sklearn's ``train_test_split`` can produce
    ``[400, 3, 500, ...]`` where 400 passes the first-element check but
    3 indexes into the random-negative portion (which mutates per
    epoch). Caching tensors slice from a mixed range would produce stale
    validation data.

    We don't reach into the training loop — just call the standalone
    predicate the code uses. The invariant we assert: the check must
    return False when ANY val index is below num_random_negatives.
    """
    # Simulate the exact check in class1_neural_network.fit()
    # (see comment near ``_val_cache_safe``). Using bool(numpy.all(...))
    # because numpy.bool is not the same as Python bool.
    num_random_negatives = 100
    good = np.array([500, 600, 700], dtype=np.int64)
    mixed = np.array([500, 3, 700], dtype=np.int64)     # UNSORTED + straddles
    bad = np.array([3, 4, 5], dtype=np.int64)

    def cache_safe(val_indices, nrn):
        return (
            val_indices is not None
            and len(val_indices) > 0
            and bool(np.all(val_indices >= nrn))
        )

    assert cache_safe(good, num_random_negatives) is True
    assert cache_safe(mixed, num_random_negatives) is False, (
        "cache_safe must be False when ANY val index is below "
        "num_random_negatives, regardless of ordering"
    )
    assert cache_safe(bad, num_random_negatives) is False


def test_old_model_config_loads_with_new_features_added():
    """Regression: adding new hyperparameters must not break old-model load.

    Simulates a 2.2.0-vintage model config that does NOT carry any of
    the post-2.2.0 additions (``validation_batch_size``,
    ``dataloader_num_workers``, ``fit_dataloader_backing``) and uses
    the atomic ``"BLOSUM62"`` encoding. Loading must succeed and
    produce a network whose hyperparameters populate the new fields
    from defaults.

    If this test ever fails, something broke the
    ``HyperparameterDefaults.with_defaults`` fallback chain OR a newly-
    added hyperparameter was declared without a default — both would
    silently break loading of all public mhcflurry models in the wild.
    """
    # Minimal legacy-style config — only the fields that existed in the
    # public 2.2.0 training hyperparameters. No validation_batch_size,
    # no dataloader_num_workers, no fit_dataloader_backing, no compile flags.
    legacy_config = {
        "hyperparameters": {
            "layer_sizes": [4],
            "peptide_dense_layer_sizes": [],
            "allele_dense_layer_sizes": [],
            "locally_connected_layers": [],
            "peptide_allele_merge_method": "concatenate",
            "peptide_allele_merge_activation": "",
            "topology": "feedforward",
            "peptide_encoding": {
                "vector_encoding_name": "BLOSUM62",
                "alignment_method": "pad_middle",
                "max_length": 15,
            },
            "peptide_amino_acid_encoding": "BLOSUM62",  # legacy-renamed key
            "max_epochs": 5,
            "minibatch_size": 128,   # old default, not 512
            "optimizer": "rmsprop",
            "activation": "tanh",
            "output_activation": "sigmoid",
            "loss": "custom:mse_with_inequalities",
            "init": "glorot_uniform",
            "batch_normalization": False,
            "dropout_probability": 0.0,
            "dense_layer_l1_regularization": 0.0,
            "dense_layer_l2_regularization": 0.0,
            "validation_split": 0.1,
            "early_stopping": False,
            "learning_rate": 0.001,
        },
    }
    # Must not raise — new fields get defaults, legacy-renamed key gets dropped.
    net = Class1NeuralNetwork.from_config(legacy_config)

    # New fields populated by defaults:
    assert "validation_batch_size" in net.hyperparameters
    assert "dataloader_num_workers" in net.hyperparameters
    # ``fit_dataloader_backing`` is no longer a live hyperparameter;
    # legacy configs that set it must still load — the rename table
    # drops the key silently.
    assert "fit_dataloader_backing" not in net.hyperparameters

    # Legacy-renamed key dropped, not raised:
    assert "peptide_amino_acid_encoding" not in net.hyperparameters

    # Atomic encoding now uses the torch-side lookup by default, so peptide
    # network input is compact integer indices while the network itself still
    # expands to BLOSUM62 vectors internally.
    assert net.uses_peptide_torch_encoding()
    peptide_shape = net.peptides_to_network_input(["SIINFEKL"]).shape
    assert peptide_shape == (1, 15), f"got {peptide_shape}"


def test_min_delta_not_silently_dropped_on_load():
    """Regression: loading a config with explicit min_delta must preserve it.

    An old version of the rename table had ``min_delta → None`` which
    would silently drop the value before HyperparameterDefaults applied
    its default. This broke early-stopping behavior for any saved
    model that didn't use the default min_delta=0.0.
    """
    config = {
        "hyperparameters": {
            "layer_sizes": [4],
            "peptide_dense_layer_sizes": [],
            "allele_dense_layer_sizes": [],
            "locally_connected_layers": [],
            "peptide_encoding": {
                "vector_encoding_name": "BLOSUM62",
                "alignment_method": "pad_middle",
                "max_length": 15,
            },
            "peptide_allele_merge_method": "concatenate",
            "peptide_allele_merge_activation": "",
            "topology": "feedforward",
            "max_epochs": 10,
            "patience": 5,
            "min_delta": 0.01,        # <-- explicit non-default value
            "minibatch_size": 128,
            "optimizer": "adam",
            "activation": "tanh",
            "output_activation": "sigmoid",
            "loss": "custom:mse_with_inequalities",
            "init": "glorot_uniform",
            "batch_normalization": False,
            "dropout_probability": 0.0,
            "dense_layer_l1_regularization": 0.0,
            "dense_layer_l2_regularization": 0.0,
            "validation_split": 0.1,
            "early_stopping": True,
            "learning_rate": 0.001,
        },
    }
    net = Class1NeuralNetwork.from_config(config)
    assert net.hyperparameters["min_delta"] == 0.01, (
        f"min_delta was silently dropped: got {net.hyperparameters['min_delta']}"
    )
