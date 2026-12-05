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
Keras-compatible weight initializers.

Keras ``GlorotNormal`` and ``HeNormal`` are variance-scaling initializers
that sample from a *truncated* normal distribution: draws more than two
standard deviations from the mean are resampled, and the standard
deviation is divided by the standard deviation of a standard normal
truncated to [-2, 2] (0.87962566103423978) so that the resulting
distribution still has the target variance. PyTorch's ``xavier_normal_``
and ``kaiming_normal_`` sample untruncated normals, so they do not
reproduce the Keras distribution even though they target the same
variance.

The helpers in this module implement the Keras equations directly:

- GlorotNormal: scale 1.0, fan_avg mode, so the target variance is
  ``1 / ((fan_in + fan_out) / 2)``.
- HeNormal: scale 2.0, fan_in mode, so the target variance is
  ``2 / fan_in``.

Both draw from a normal with mean 0, standard deviation
``sqrt(target_variance) / 0.87962566103423978``, truncated to two of
those standard deviations on either side of the mean.

Initializers only run when a network is constructed, before any trained
weights are loaded, so switching to these helpers does not change the
predictions of loaded historical models.
"""

import math

from torch import nn

TRUNCATED_NORMAL_STD_CORRECTION = 0.87962566103423978
"""
Standard deviation of a standard normal truncated to [-2, 2].

Keras divides the target standard deviation by this constant so the
truncated distribution keeps the target variance.
"""

SUPPORTED_INITIALIZERS = (
    "glorot_uniform",
    "glorot_normal",
    "glorot_normal_pytorch",
    "he_uniform",
    "he_normal",
    "he_normal_pytorch",
    "orthogonal",
)
"""
Initializer names accepted by ``Class1NeuralNetworkModel``.

``glorot_normal`` and ``he_normal`` use the Keras-compatible
truncated-normal helpers in this module. The ``_pytorch`` variants keep
the native PyTorch untruncated normal initializers available as an
explicit, serialized choice (the name is stored in the model's ``init``
hyperparameter) rather than an implicit framework-dependent behavior.
"""


def calculate_fans(tensor, fan_in=None, fan_out=None):
    """
    Return the fan-in and fan-out of a weight tensor.

    Parameters
    ----------
    tensor : torch.Tensor
        Weight tensor with at least two dimensions.
    fan_in : int, optional
        Explicit fan-in, overriding the value calculated from ``tensor``.
    fan_out : int, optional
        Explicit fan-out, overriding the value calculated from ``tensor``.

    Returns
    -------
    tuple of int
        ``(fan_in, fan_out)``.

    Notes
    -----
    For dense weights of shape ``(out_features, in_features)`` and
    convolution weights of shape ``(out_channels, in_channels, ...)``
    the calculated values match Keras' ``compute_fans`` for the
    equivalent Keras kernel shapes: the receptive field size multiplies
    both the input and output channel counts. Layers whose storage
    layout differs from both conventions (for example
    ``LocallyConnected1D``, which stores weights transposed relative to
    Keras) should pass explicit fan values.
    """
    if fan_in is None or fan_out is None:
        calculated_in, calculated_out = (
            nn.init._calculate_fan_in_and_fan_out(tensor)
        )
        if fan_in is None:
            fan_in = calculated_in
        if fan_out is None:
            fan_out = calculated_out
    if fan_in <= 0 or fan_out <= 0:
        raise ValueError(
            "fan_in and fan_out must be positive, got (%r, %r)"
            % (fan_in, fan_out)
        )
    return fan_in, fan_out


def variance_scaling_stddev(scale, mode, fan_in, fan_out):
    """
    Standard deviation for a Keras truncated-normal variance scaler.

    Parameters
    ----------
    scale : float
        Variance scale factor (1.0 for Glorot, 2.0 for He).
    mode : str
        One of ``"fan_in"``, ``"fan_out"``, or ``"fan_avg"``.
    fan_in : int
        Number of input units.
    fan_out : int
        Number of output units.

    Returns
    -------
    float
        ``sqrt(scale / fan) / TRUNCATED_NORMAL_STD_CORRECTION`` where
        ``fan`` is selected by ``mode``. Sampling a normal with this
        standard deviation truncated to +/-2 standard deviations gives
        variance ``scale / fan``.
    """
    if mode == "fan_in":
        fan = fan_in
    elif mode == "fan_out":
        fan = fan_out
    elif mode == "fan_avg":
        fan = (fan_in + fan_out) / 2.0
    else:
        raise ValueError("Unsupported variance scaling mode: %r" % (mode,))
    return math.sqrt(scale / fan) / TRUNCATED_NORMAL_STD_CORRECTION


def truncated_normal_(tensor, mean=0.0, std=1.0, generator=None):
    """
    Fill ``tensor`` with Keras-style truncated normal samples.

    Samples are drawn from a normal distribution with the given mean
    and standard deviation, truncated to ``mean +/- 2 * std``.

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor to fill in place. The result is on the same device and
        has the same dtype as ``tensor``.
    mean : float
        Mean of the distribution.
    std : float
        Standard deviation of the untruncated distribution.
    generator : torch.Generator, optional
        Random number generator for deterministic seeding.

    Returns
    -------
    torch.Tensor
        ``tensor``, filled in place.
    """
    return nn.init.trunc_normal_(
        tensor,
        mean=mean,
        std=std,
        a=mean - 2.0 * std,
        b=mean + 2.0 * std,
        generator=generator,
    )


def glorot_uniform_(tensor, fan_in=None, fan_out=None, generator=None):
    """
    Fill ``tensor`` with Glorot (Xavier) uniform samples.

    Samples are uniform on ``[-limit, limit]`` with
    ``limit = sqrt(6 / (fan_in + fan_out))``, matching Keras
    ``GlorotUniform`` and PyTorch ``xavier_uniform_``. Explicit fan
    values support layers whose storage layout differs from the dense
    and convolution conventions.

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor to fill in place.
    fan_in : int, optional
        Explicit fan-in (see :func:`calculate_fans`).
    fan_out : int, optional
        Explicit fan-out (see :func:`calculate_fans`).
    generator : torch.Generator, optional
        Random number generator for deterministic seeding.

    Returns
    -------
    torch.Tensor
        ``tensor``, filled in place.
    """
    fan_in, fan_out = calculate_fans(tensor, fan_in=fan_in, fan_out=fan_out)
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    if generator is None:
        return nn.init.uniform_(tensor, -limit, limit)
    return nn.init.uniform_(tensor, -limit, limit, generator=generator)


def keras_glorot_normal_(tensor, fan_in=None, fan_out=None, generator=None):
    """
    Fill ``tensor`` with Keras ``GlorotNormal`` samples.

    Truncated normal with target variance
    ``1 / ((fan_in + fan_out) / 2)``; see the module docstring for the
    exact equation.

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor to fill in place.
    fan_in : int, optional
        Explicit fan-in (see :func:`calculate_fans`).
    fan_out : int, optional
        Explicit fan-out (see :func:`calculate_fans`).
    generator : torch.Generator, optional
        Random number generator for deterministic seeding.

    Returns
    -------
    torch.Tensor
        ``tensor``, filled in place.
    """
    fan_in, fan_out = calculate_fans(tensor, fan_in=fan_in, fan_out=fan_out)
    std = variance_scaling_stddev(1.0, "fan_avg", fan_in, fan_out)
    return truncated_normal_(tensor, mean=0.0, std=std, generator=generator)


def keras_he_normal_(tensor, fan_in=None, fan_out=None, generator=None):
    """
    Fill ``tensor`` with Keras ``HeNormal`` samples.

    Truncated normal with target variance ``2 / fan_in``; see the
    module docstring for the exact equation.

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor to fill in place.
    fan_in : int, optional
        Explicit fan-in (see :func:`calculate_fans`).
    fan_out : int, optional
        Explicit fan-out (see :func:`calculate_fans`).
    generator : torch.Generator, optional
        Random number generator for deterministic seeding.

    Returns
    -------
    torch.Tensor
        ``tensor``, filled in place.
    """
    fan_in, fan_out = calculate_fans(tensor, fan_in=fan_in, fan_out=fan_out)
    std = variance_scaling_stddev(2.0, "fan_in", fan_in, fan_out)
    return truncated_normal_(tensor, mean=0.0, std=std, generator=generator)


def apply_initializer(weight, init, fan_in=None, fan_out=None, generator=None):
    """
    Initialize ``weight`` with the named initializer.

    Parameters
    ----------
    weight : torch.Tensor
        Weight tensor to fill in place.
    init : str
        One of :data:`SUPPORTED_INITIALIZERS`. ``glorot_normal`` and
        ``he_normal`` use the Keras-compatible truncated-normal
        helpers; ``glorot_normal_pytorch`` and ``he_normal_pytorch``
        use the native PyTorch untruncated normal initializers.
    fan_in : int, optional
        Explicit fan-in (see :func:`calculate_fans`).
    fan_out : int, optional
        Explicit fan-out (see :func:`calculate_fans`).
    generator : torch.Generator, optional
        Random number generator for deterministic seeding. The native
        PyTorch orthogonal initializer does not accept a generator in
        older PyTorch versions; it is only passed through when given
        and supported by the branch.

    Returns
    -------
    torch.Tensor
        ``weight``, filled in place.
    """
    if init == "glorot_uniform":
        return glorot_uniform_(
            weight, fan_in=fan_in, fan_out=fan_out, generator=generator)
    if init == "glorot_normal":
        return keras_glorot_normal_(
            weight, fan_in=fan_in, fan_out=fan_out, generator=generator)
    if init == "glorot_normal_pytorch":
        return nn.init.xavier_normal_(weight, generator=generator)
    if init == "he_uniform":
        return nn.init.kaiming_uniform_(weight, generator=generator)
    if init == "he_normal":
        return keras_he_normal_(
            weight, fan_in=fan_in, fan_out=fan_out, generator=generator)
    if init == "he_normal_pytorch":
        return nn.init.kaiming_normal_(weight, generator=generator)
    if init == "orthogonal":
        return nn.init.orthogonal_(weight, generator=generator)
    raise ValueError(
        "Unsupported initializer: %r. Supported initializers are: %s"
        % (init, ", ".join(SUPPORTED_INITIALIZERS))
    )
