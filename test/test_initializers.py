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
Tests for the Keras-compatible initializers in mhcflurry.initializers
(issue #376).
"""

import json
import math

import pytest
import torch

from mhcflurry.class1_neural_network import (
    Class1NeuralNetwork,
    Class1NeuralNetworkModel,
)
from mhcflurry.initializers import (
    SUPPORTED_INITIALIZERS,
    TRUNCATED_NORMAL_STD_CORRECTION,
    apply_initializer,
    calculate_fans,
    glorot_uniform_,
    keras_glorot_normal_,
    keras_he_normal_,
    truncated_normal_,
    variance_scaling_stddev,
)
from mhcflurry.pytorch_layers import LocallyConnected1D


@pytest.fixture(autouse=True)
def seeded_draws():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        yield


def test_variance_scaling_stddev_equations():
    # GlorotNormal: scale 1.0, fan_avg.
    expected = math.sqrt(1.0 / 400) / TRUNCATED_NORMAL_STD_CORRECTION
    assert variance_scaling_stddev(1.0, "fan_avg", 300, 500) == pytest.approx(expected)
    # HeNormal: scale 2.0, fan_in.
    expected = math.sqrt(2.0 / 300) / TRUNCATED_NORMAL_STD_CORRECTION
    assert variance_scaling_stddev(2.0, "fan_in", 300, 500) == pytest.approx(expected)
    # fan_out mode.
    expected = math.sqrt(2.0 / 500) / TRUNCATED_NORMAL_STD_CORRECTION
    assert variance_scaling_stddev(2.0, "fan_out", 300, 500) == pytest.approx(expected)
    with pytest.raises(ValueError):
        variance_scaling_stddev(1.0, "fan_max", 300, 500)


def test_calculate_fans_dense_and_conv():
    # Dense weight (out_features, in_features).
    assert calculate_fans(torch.empty(30, 20)) == (20, 30)
    # Conv1d weight (out_channels, in_channels, kernel_size): Keras
    # computes the same fans on its (kernel, in, out) kernel.
    assert calculate_fans(torch.empty(8, 4, 3)) == (12, 24)
    # Conv2d weight (out_channels, in_channels, kh, kw).
    assert calculate_fans(torch.empty(8, 4, 3, 3)) == (36, 72)
    # Explicit fans override the calculated values.
    assert calculate_fans(torch.empty(8, 4, 3), fan_in=5, fan_out=6) == (5, 6)
    with pytest.raises(ValueError):
        calculate_fans(torch.empty(4, 4), fan_in=0)


def test_locally_connected_fans_match_keras():
    layer = LocallyConnected1D(
        in_channels=5, out_channels=7, input_length=10, kernel_size=3
    )
    # output_length = 8; Keras fans on (8, 5 * 3, 7) are
    # fan_in = 8 * 15 and fan_out = 8 * 7.
    assert layer.fan_in == 120
    assert layer.fan_out == 56
    # Standalone construction keeps the GlorotUniform default.
    bound = math.sqrt(6.0 / (120 + 56))
    assert layer.weight.abs().max() <= bound


@pytest.mark.parametrize(
    "initializer,target_variance,fan_in,fan_out",
    [
        (keras_glorot_normal_, 1.0 / 400, 400, 400),
        (keras_he_normal_, 2.0 / 300, 300, 500),
    ],
)
def test_keras_normal_variance_and_truncation(
    initializer, target_variance, fan_in, fan_out
):
    weight = torch.empty(1000, 1000)
    initializer(weight, fan_in=fan_in, fan_out=fan_out)
    # Sample variance matches the Keras target variance. With 1e6
    # samples the standard error of the variance estimate is well
    # under 1%, so 3% is a conservative tolerance.
    assert weight.var().item() == pytest.approx(target_variance, rel=0.03)
    assert weight.mean().item() == pytest.approx(0.0, abs=0.005)
    # No sample lies beyond the +/-2 sigma truncation bound.
    scale = 1.0 if initializer is keras_glorot_normal_ else 2.0
    mode = "fan_avg" if initializer is keras_glorot_normal_ else "fan_in"
    std = variance_scaling_stddev(scale, mode, fan_in, fan_out)
    assert weight.abs().max().item() <= 2.0 * std


def test_truncated_normal_bounds_and_determinism():
    torch.manual_seed(7)
    first = truncated_normal_(torch.empty(500, 500), mean=1.0, std=0.5)
    torch.manual_seed(7)
    second = truncated_normal_(torch.empty(500, 500), mean=1.0, std=0.5)
    assert torch.equal(first, second)
    assert first.min().item() >= 0.0
    assert first.max().item() <= 2.0

    torch.manual_seed(8)
    different = truncated_normal_(torch.empty(500, 500), mean=1.0, std=0.5)
    assert not torch.equal(first, different)


def test_glorot_uniform_bound_with_explicit_fans():
    weight = glorot_uniform_(torch.empty(200, 200), fan_in=120, fan_out=56)
    bound = math.sqrt(6.0 / (120 + 56))
    assert weight.abs().max().item() <= bound
    # Uniform on [-bound, bound] has variance bound**2 / 3.
    assert weight.var().item() == pytest.approx(bound**2 / 3, rel=0.03)


def test_initializers_preserve_device_and_dtype():
    weight = torch.empty(50, 50, dtype=torch.float64)
    keras_glorot_normal_(weight)
    assert weight.dtype == torch.float64
    assert weight.device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_keras_normal_on_cuda():
    weight = torch.empty(400, 400, device="cuda")
    keras_he_normal_(weight)
    std = variance_scaling_stddev(2.0, "fan_in", 400, 400)
    assert weight.device.type == "cuda"
    assert weight.abs().max().item() <= 2.0 * std


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_keras_normal_on_mps():
    weight = torch.empty(400, 400, device="mps")
    keras_glorot_normal_(weight)
    std = variance_scaling_stddev(1.0, "fan_avg", 400, 400)
    assert weight.device.type == "mps"
    assert weight.abs().max().item() <= 2.0 * std


def _make_model(init):
    torch.manual_seed(99)
    return Class1NeuralNetworkModel(
        peptide_encoding_shape=(15, 21),
        layer_sizes=[16],
        locally_connected_layers=[
            {"filters": 4, "kernel_size": 3, "activation": "tanh"}
        ],
        init=init,
    )


@pytest.mark.parametrize("init", SUPPORTED_INITIALIZERS)
def test_model_accepts_supported_initializers(init):
    model = _make_model(init)
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            assert torch.isfinite(module.weight).all()
            assert (module.bias == 0).all()


def test_model_glorot_normal_weights_are_truncated():
    model = _make_model("glorot_normal")
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            fan_in, fan_out = calculate_fans(module.weight)
            std = variance_scaling_stddev(1.0, "fan_avg", fan_in, fan_out)
            assert module.weight.abs().max().item() <= 2.0 * std
        elif isinstance(module, LocallyConnected1D):
            std = variance_scaling_stddev(1.0, "fan_avg", module.fan_in, module.fan_out)
            assert module.weight.abs().max().item() <= 2.0 * std


def test_model_he_normal_weights_are_truncated():
    model = _make_model("he_normal")
    local = model.lc_layers[0]
    std = math.sqrt(2.0 / (13 * 21 * 3)) / 0.87962566103423978
    assert local.weight.abs().max().item() <= 2.0 * std
    assert not torch.equal(
        local.weight, _make_model("glorot_uniform").lc_layers[0].weight
    )
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            fan_in, fan_out = calculate_fans(module.weight)
            std = variance_scaling_stddev(2.0, "fan_in", fan_in, fan_out)
            assert module.weight.abs().max().item() <= 2.0 * std


@pytest.mark.parametrize(
    "init",
    [
        "glorot_uniform",
        "he_uniform",
        "orthogonal",
        "glorot_normal_pytorch",
        "he_normal_pytorch",
    ],
)
def test_legacy_modes_preserve_seeded_local_weights_and_rng(init):
    # Reproduce the construction order in 2.5.46, including the dense
    # constructors, to catch a second draw that shifts later weights.
    model = _make_model(init)
    torch.manual_seed(99)
    local = LocallyConnected1D(21, 4, 15, 3)
    dense = torch.nn.Linear(13 * 4, 16)
    output = torch.nn.Linear(16, 1)
    initialize = {
        "glorot_uniform": torch.nn.init.xavier_uniform_,
        "he_uniform": torch.nn.init.kaiming_uniform_,
        "orthogonal": torch.nn.init.orthogonal_,
        "glorot_normal_pytorch": torch.nn.init.xavier_normal_,
        "he_normal_pytorch": torch.nn.init.kaiming_normal_,
    }[init]
    initialize(dense.weight)
    initialize(output.weight)
    assert torch.equal(model.lc_layers[0].weight, local.weight)
    assert torch.equal(model.dense_layers[0].weight, dense.weight)
    assert torch.equal(model.output_layer.weight, output.weight)


def test_model_glorot_uniform_unchanged():
    # The release-grid default keeps its previous bound.
    model = _make_model("glorot_uniform")
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            fan_in, fan_out = calculate_fans(module.weight)
            bound = math.sqrt(6.0 / (fan_in + fan_out))
            assert module.weight.abs().max().item() <= bound
        elif isinstance(module, LocallyConnected1D):
            bound = math.sqrt(6.0 / (module.fan_in + module.fan_out))
            assert module.weight.abs().max().item() <= bound


def test_pytorch_variants_are_untruncated():
    # The explicit PyTorch variants keep native untruncated sampling:
    # with a fixed seed, a large sample exceeds the Keras bound.
    weight = torch.empty(400, 400)
    apply_initializer(weight, "glorot_normal_pytorch")
    std = variance_scaling_stddev(1.0, "fan_avg", 400, 400)
    assert weight.abs().max().item() > 2.0 * std


def test_unknown_initializer_raises():
    with pytest.raises(ValueError, match="Unsupported initializer"):
        apply_initializer(torch.empty(4, 4), "glorot_norml")
    with pytest.raises(ValueError, match="Unsupported initializer"):
        _make_model("glorot_norml")


@pytest.mark.parametrize("init", SUPPORTED_INITIALIZERS)
def test_initializer_choice_survives_grid_and_json_round_trip(init):
    from mhcflurry.cli.generate_training_hyperparameters import build_affinity_grid

    grid = build_affinity_grid(init=init)
    assert grid and all(entry["init"] == init for entry in grid)
    predictor = Class1NeuralNetwork(init=init)
    restored = Class1NeuralNetwork.from_config(
        json.loads(json.dumps(predictor.get_config()))
    )
    assert restored.hyperparameters["init"] == init
