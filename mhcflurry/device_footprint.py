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

"""Architecture-dependent GPU memory estimates in GiB."""

import json
from os.path import join

import pandas

_GIB = 1024.0 ** 3
_FLOAT32_BYTES = 4

# ---- Affinity calibration (cached peptide-stage tensor) --------------------
# ---- Affinity training -----------------------------------------------------
# Peptides are stored device-resident as compact (N, L) int8 indices
# (``peptide_amino_acid_encoding_torch``, default True) and embedded to float32
# vectors per-batch via a frozen table. So the resident dataset is tiny; the
# footprint is dominated by a fixed base + per-batch activations, NOT by dataset
# size. The dataset term only matters at extreme row counts.
#
# Per resident row beyond the peptide: allele index + target + sample weight.
_TRAINING_PER_ROW_SCALAR_BYTES = 12
# The device fit materializes real rows AND a random-negative slice in one
# combined buffer (~2x rows). Conservative.
_TRAINING_RANDOM_NEGATIVE_FACTOR = 2.0
# Forward activations + gradients + backward working set, as a multiple of the
# single-forward minibatch activation bytes.
_TRAINING_ACTIVATION_BACKWARD_FACTOR = 3.0
_PEPTIDE_INDEX_BYTES = 1  # int8 per position (peptides are always index-encoded)
_TRAINING_DEFAULT_MINIBATCH = 128
_TRAINING_DEFAULT_MERGE_WIDTH = 1024      # when layer widths can't be derived
# Applied to the whole estimate; keeps margin over the measured peak.
_TRAINING_SAFETY_MARGIN = 1.3


def _peptide_vector_encoding_width(name):
    """Per-amino-acid feature width of a vector encoding, or None if unknown."""
    if not name:
        return None
    try:
        from .amino_acid import get_vector_encoding_df
        return int(get_vector_encoding_df(name).shape[1])
    except Exception:
        return None


def _peptide_stage_dim(hyperparameters):
    """Derive one network's cached feature width from its actual input shape."""
    from .class1_encoding import peptide_sequences_to_network_input
    from .class1_neural_network import Class1NeuralNetwork

    hp = dict(Class1NeuralNetwork.network_hyperparameter_defaults.defaults, **hyperparameters)
    if hp["peptide_dense_layer_sizes"]:
        return int(hp["peptide_dense_layer_sizes"][-1])
    encoding = hp["peptide_encoding"]
    length = peptide_sequences_to_network_input(
        [], peptide_encoding=encoding, peptide_amino_acid_encoding_torch=True
    ).shape[1]
    width = _peptide_vector_encoding_width(encoding["vector_encoding_name"])
    for layer in hp["locally_connected_layers"]:
        length -= int(layer.get("kernel_size", 3)) - 1
        width = int(layer.get("filters", 8))
    if width and length > 0:
        return int(length * width)
    return None


def _peptide_embedded_row_bytes(hyperparameters):
    """Bytes for one peptide's embedded ``(L, V) float32`` representation (the
    per-batch activation; peptides are stored resident as int8 indices and
    embedded on the fly), or None."""
    encoding = hyperparameters.get("peptide_encoding", {})
    max_length = int(encoding.get("max_length", 0) or 0)
    width = _peptide_vector_encoding_width(encoding.get("vector_encoding_name"))
    if max_length and width:
        return max_length * width * _FLOAT32_BYTES
    return None


def _peptide_resident_row_bytes(hyperparameters):
    """Bytes for one peptide's device-resident encoding, or None.

    Peptides are always index-encoded: ``L`` int8 bytes (one per position).
    """
    encoding = hyperparameters.get("peptide_encoding", {})
    max_length = int(encoding.get("max_length", 0) or 0)
    if not max_length:
        return None
    return max_length * _PEPTIDE_INDEX_BYTES


def _merge_width(hyperparameters):
    """Rough peak hidden-layer width for the activation estimate."""
    candidates = []
    for key in ("layer_sizes", "peptide_dense_layer_sizes",
                "allele_dense_layer_sizes"):
        candidates.extend(int(x) for x in (hyperparameters.get(key) or []))
    stage = _peptide_stage_dim(hyperparameters)
    if stage:
        candidates.append(int(stage))
    return max(candidates) if candidates else _TRAINING_DEFAULT_MERGE_WIDTH


def estimate_affinity_calibration_device_worker_gb(models_dir, prediction_rows):
    """Per-worker VRAM (GB) for affinity percentile-rank calibration, or None.

    Dominant consumer: the cached peptide-stage tensor (peptide-side activations
    precomputed for the whole peptide universe and reused across allele
    batches), ``~ num_networks x stage_dim x num_peptides x 4``.
    """
    if not prediction_rows:
        return None
    try:
        manifest = pandas.read_csv(join(models_dir, "manifest.csv"), usecols=["config_json"])
        total_width = 0
        for config, count in manifest.config_json.value_counts(dropna=False).items():
            if not isinstance(config, str):
                return None
            width = _peptide_stage_dim(json.loads(config)["hyperparameters"])
            if width is None:
                return None
            total_width += width * int(count)
    except (OSError, TypeError, ValueError, KeyError, AttributeError, IndexError):
        return None
    if not total_width:
        return None
    return total_width * int(prediction_rows) * _FLOAT32_BYTES / _GIB


def estimate_affinity_training_device_worker_gb(
        hyperparameters, num_rows, minibatch_size=None):
    """Estimate shape-dependent dataset and minibatch memory in GiB.

    Optimizer, CUDA runtime and validation peaks are measured by the
    production-shaped probe before worker processes share a GPU.
    """
    if not num_rows or hyperparameters is None:
        return None

    resident_row_bytes = _peptide_resident_row_bytes(hyperparameters)
    embedded_row_bytes = _peptide_embedded_row_bytes(hyperparameters)
    if resident_row_bytes is None or embedded_row_bytes is None:
        return None

    minibatch = int(minibatch_size or hyperparameters.get("minibatch_size")
                    or _TRAINING_DEFAULT_MINIBATCH)
    merge_width = _merge_width(hyperparameters)

    resident_gb = (
        _TRAINING_RANDOM_NEGATIVE_FACTOR * int(num_rows)
        * (resident_row_bytes + _TRAINING_PER_ROW_SCALAR_BYTES) / _GIB
    )
    activation_gb = (
        minibatch * (embedded_row_bytes + merge_width * _FLOAT32_BYTES)
        * _TRAINING_ACTIVATION_BACKWARD_FACTOR / _GIB
    )
    return (resident_gb + activation_gb) * _TRAINING_SAFETY_MARGIN


def estimate_device_worker_gb(workload_name, hints, models_dir=None):
    """Unified per-worker VRAM (GB) estimate, or None to use the profile default.

    Dispatches per workload. ``hints`` is a dict that may carry:
      * calibration: ``prediction_rows`` (+ ``models_dir`` for the trained model).
      * training: ``training_rows``, ``hyperparameters`` (the model isn't trained
        yet, so the architecture comes from the hyperparameters dict),
        ``minibatch_size``.
    """
    hints = hints or {}
    # Imported lazily to avoid a circular import at module load.
    from .workload_planning import (
        WORKLOAD_AFFINITY_CALIBRATION,
        WORKLOAD_AFFINITY_TRAINING,
    )
    if workload_name == WORKLOAD_AFFINITY_CALIBRATION:
        if models_dir is None:
            return None
        return estimate_affinity_calibration_device_worker_gb(
            models_dir, hints.get("prediction_rows"))
    if workload_name == WORKLOAD_AFFINITY_TRAINING:
        return estimate_affinity_training_device_worker_gb(
            hints.get("hyperparameters"), hints.get("training_rows"),
            minibatch_size=hints.get("minibatch_size"))
    return None
