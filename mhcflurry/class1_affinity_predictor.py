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

import collections
import hashlib
import json
import logging
import shlex
import time
import warnings
from functools import cached_property
from os.path import join, abspath, dirname
from os import environ
import numpy
import pandas


from .class1_neural_network import (
    Class1NeuralNetwork,
    cartesian_network_output,
    cartesian_output_log_ic50_sum,
)
from .motif_summary import (
    prepare_motif_summary_state_gpu,
    motif_summary_chunk_gpu,
)
from .common import (
    derive_seed,
    random_peptides,
    positional_frequency_matrix,
    normalize_allele_name,
    AlleleKeyResolver,
)
from .encodable_sequences import EncodableSequences
from .histogram_percent_rank_transform import HistogramPercentRankTransform
from .percentile_calibration import (
    calibration_method, factorize_calibration_groups, fit_percent_rank_transform)
from .regression_target import to_ic50
from .version import __version__
from .ensemble_centrality import CENTRALITY_MEASURES
from .allele_encoding import AlleleEncoding
from .affinity import calibration_sizing, model_selection, persistence


# Default function for combining predictions across models in an ensemble.
# See ensemble_centrality.py for other options.
DEFAULT_CENTRALITY_MEASURE = "mean"

# Any value > 0 will result in attempting to optimize models after loading.
OPTIMIZATION_LEVEL = int(environ.get("MHCFLURRY_OPTIMIZATION_LEVEL", "1"))


class Class1AffinityPredictor(object):
    """
    High-level interface for peptide/MHC I binding affinity prediction.

    This class manages low-level `Class1NeuralNetwork` instances, each of which
    wraps a single PyTorch network. The purpose of `Class1AffinityPredictor` is to
    implement ensembles, handling of multiple alleles, and predictor loading and
    saving. It also keeps per-allele percentile calibration transforms:
    compact curves for new calibration, or historical histogram mappings.
    """
    def __init__(
            self,
            allele_to_allele_specific_models=None,
            class1_pan_allele_models=None,
            allele_to_sequence=None,
            manifest_df=None,
            allele_to_percent_rank_transform=None,
            metadata_dataframes=None,
            provenance_string=None,
            optimization_info=None,
            models_dir=None):
        """
        Parameters
        ----------
        allele_to_allele_specific_models : dict of string -> list of `Class1NeuralNetwork`
            Ensemble of single-allele models to use for each allele.

        class1_pan_allele_models : list of `Class1NeuralNetwork`
            Ensemble of pan-allele models.

        allele_to_sequence : dict of string -> string
            MHC allele name to fixed-length pseudosequence. Required only if
            class1_pan_allele_models is specified.

        manifest_df : `pandas.DataFrame`, optional
            Must have columns: model_name, allele, config_json, model.
            Only required if you want to update an existing serialization of a
            Class1AffinityPredictor. Otherwise this dataframe will be generated
            automatically based on the supplied models.

        allele_to_percent_rank_transform : dict of string -> transform, optional
            HistogramPercentRankTransform or CompactPercentRankTransform for
            each allele. Loading preserves the stored calibration method.

        metadata_dataframes : dict of string -> pandas.DataFrame, optional
            Optional additional dataframes to write to the models dir when
            save() is called. Useful for tracking provenance.

        provenance_string : string, optional
            Optional info string to use in __str__.

        optimization_info : dict, optional
            Dict describing any optimizations already performed on the model.
            The only currently supported optimization is to merge ensembles
            together into one PyTorch model.

        models_dir : string, optional
            Directory this predictor was loaded from. Used for diagnostics.
        """

        if allele_to_allele_specific_models is None:
            allele_to_allele_specific_models = {}
        if class1_pan_allele_models is None:
            class1_pan_allele_models = []

        if isinstance(allele_to_sequence, persistence.PanAlleleTable):
            self._pan_table = allele_to_sequence
        else:
            self.allele_to_sequence = (
                dict(allele_to_sequence) if allele_to_sequence is not None else None)
            self.allele_to_canonical = {}
            if class1_pan_allele_models:
                assert self.allele_to_sequence
        self._master_allele_encoding = None

        self.allele_to_allele_specific_models = allele_to_allele_specific_models
        self.class1_pan_allele_models = class1_pan_allele_models
        self._manifest_df = manifest_df

        if allele_to_percent_rank_transform is None:
            allele_to_percent_rank_transform = {}
        self.allele_to_percent_rank_transform = allele_to_percent_rank_transform
        self.metadata_dataframes = (
            dict(metadata_dataframes) if metadata_dataframes else {})
        self._cache = {}
        self.optimization_info = optimization_info if optimization_info else {}

        assert isinstance(self.allele_to_allele_specific_models, dict)
        assert isinstance(self.class1_pan_allele_models, list)

        self.provenance_string = provenance_string
        self.models_dir = models_dir

    _pan_table = None
    _stream_models = False

    @cached_property
    def allele_to_sequence(self):
        """The complete normalized mapping, materialized on public access."""
        assert self._pan_table is not None
        return self._pan_table.normalized[0]

    @cached_property
    def allele_to_canonical(self):
        """The reverse aliases for the complete normalized mapping."""
        assert self._pan_table is not None
        return self._pan_table.normalized[1]

    def _prediction_sequences(self):
        """Use only verified keys until a lookup needs the complete table."""
        if self._pan_table is not None and "allele_to_sequence" not in vars(self):
            return self._pan_table.verified
        return self.allele_to_sequence or {}

    def _predict_pan_member(self, model, *args, **kwargs):
        if self._stream_models:
            # The transient member owns the network. Pickles carry the arrays
            # directly, while directory-backed members can read them on demand.
            config = model.get_config()
            if model.network_weights_loader is None and model.network_weights is None:
                raise ValueError("Streaming requires weights for each pan model")
            model = Class1NeuralNetwork.from_config(
                config, weights=model.network_weights,
                weights_loader=model.network_weights_loader,
                weight_paths=model.network_weight_paths)
        return model.predict(*args, **kwargs)

    @property
    def manifest_df(self):
        """
        A pandas.DataFrame describing the models included in this predictor.

        Based on:
        - self.class1_pan_allele_models
        - self.allele_to_allele_specific_models

        Returns
        -------
        pandas.DataFrame
        """
        if self._manifest_df is None:
            rows = []
            for (i, model) in enumerate(self.class1_pan_allele_models):
                rows.append((
                    self.model_name("pan-class1", i),
                    "pan-class1",
                    json.dumps(model.get_config()),
                    model
                ))
            for (allele, models) in self.allele_to_allele_specific_models.items():
                for (i, model) in enumerate(models):
                    rows.append((
                        self.model_name(allele, i),
                        allele,
                        json.dumps(model.get_config()),
                        model
                    ))
            self._manifest_df = pandas.DataFrame(
                rows,
                columns=["model_name", "allele", "config_json", "model"])
        return self._manifest_df

    def clear_cache(self):
        """
        Clear values cached based on the neural networks in this predictor.

        Users should call this after mutating any of the following:
            - self.class1_pan_allele_models
            - self.allele_to_allele_specific_models
            - self.allele_to_sequence

        Methods that mutate these instance variables will call this method on
        their own if needed.
        """
        self._cache.clear()
        self.clear_calibration_fast_cache()
        self.provenance_string = None
        self.models_dir = None

    @property
    def neural_networks(self):
        """
        List of the neural networks in the ensemble.

        Returns
        -------
        list of `Class1NeuralNetwork`
        """
        result = []
        for models in self.allele_to_allele_specific_models.values():
            result.extend(models)
        result.extend(self.class1_pan_allele_models)
        return result

    @classmethod
    def _allele_to_sequence_for_merge(cls, predictors):
        """Return a safe pseudosequence mapping for a predictor merge."""
        pan_predictors = [
            predictor for predictor in predictors
            if predictor.class1_pan_allele_models
        ]
        if not pan_predictors:
            for predictor in predictors:
                if predictor.allele_to_sequence is not None:
                    return dict(predictor.allele_to_sequence)
            return None

        expected = dict(pan_predictors[0].allele_to_sequence)
        for (index, predictor) in enumerate(pan_predictors[1:], start=1):
            observed = dict(predictor.allele_to_sequence)
            if observed == expected:
                continue
            expected_keys = set(expected)
            observed_keys = set(observed)
            conflicting = sorted(
                allele for allele in expected_keys & observed_keys
                if expected[allele] != observed[allele]
            )
            missing = sorted(expected_keys - observed_keys)
            extra = sorted(observed_keys - expected_keys)
            raise ValueError(
                "Cannot merge pan-allele predictors with incompatible "
                "allele_to_sequence mappings. Pan predictor %d differs from "
                "the first: conflicting=%s, missing=%s, extra=%s" % (
                    index,
                    conflicting[:5],
                    missing[:5],
                    extra[:5],
                )
            )
        return expected

    @classmethod
    def merge(cls, predictors):
        """
        Merge the ensembles of two or more `Class1AffinityPredictor` instances.

        Note: the resulting merged predictor will NOT have calibrated percentile
        ranks. Call `calibrate_percentile_ranks` on it if these are needed.

        Parameters
        ----------
        predictors : sequence of `Class1AffinityPredictor`

        Returns
        -------
        `Class1AffinityPredictor` instance

        """
        assert len(predictors) > 0
        if len(predictors) == 1:
            return predictors[0]

        for idx, predictor in enumerate(predictors):
            if predictor.optimization_info.get("pan_models_merged"):
                raise ValueError(
                    "Cannot merge optimized (merged) pan-allele predictor at "
                    "index %d; load predictors with optimization_level=0 before "
                    "merging." % idx
                )

        allele_to_allele_specific_models = collections.defaultdict(list)
        class1_pan_allele_models = []
        allele_to_sequence = cls._allele_to_sequence_for_merge(predictors)
        allele_to_canonical = {}

        for predictor in predictors:
            for (allele, networks) in (
                    predictor.allele_to_allele_specific_models.items()):
                allele_to_allele_specific_models[allele].extend(networks)
            class1_pan_allele_models.extend(
                predictor.class1_pan_allele_models)
            for alias, target in getattr(predictor, "allele_to_canonical", {}).items():
                if (
                    allele_to_sequence is None
                    or (target in allele_to_sequence and alias not in allele_to_sequence)
                ):
                    allele_to_canonical.setdefault(alias, target)

        merged = Class1AffinityPredictor(
            allele_to_allele_specific_models=allele_to_allele_specific_models,
            class1_pan_allele_models=class1_pan_allele_models,
            allele_to_sequence=allele_to_sequence
        )
        merged.allele_to_canonical = allele_to_canonical
        return merged

    def merge_in_place(self, others):
        """
        Add the models present in other predictors into the current predictor.

        Parameters
        ----------
        others : list of Class1AffinityPredictor
            Other predictors to merge into the current predictor.

        Returns
        -------
        list of string : names of newly added models
        """
        others = list(others)
        if self.optimization_info.get("pan_models_merged") or any(
            predictor.optimization_info.get("pan_models_merged")
            for predictor in others
        ):
            raise ValueError(
                "Cannot merge_in_place with optimized (merged) pan-allele "
                "predictors; load predictors with optimization_level=0 before "
                "merging."
            )
        allele_to_sequence = self._allele_to_sequence_for_merge(
            [self] + others)
        new_model_names = []
        original_manifest = self.manifest_df
        new_manifest_rows = []
        for predictor in others:
            for model in predictor.class1_pan_allele_models:
                model_name = self.model_name(
                    "pan-class1",
                    len(self.class1_pan_allele_models))
                row = pandas.Series(collections.OrderedDict([
                    ("model_name", model_name),
                    ("allele", "pan-class1"),
                    ("config_json", json.dumps(model.get_config())),
                    ("model", model),
                ])).to_frame().T
                new_manifest_rows.append(row)
                self.class1_pan_allele_models.append(model)
                new_model_names.append(model_name)

            for allele in predictor.allele_to_allele_specific_models:
                if allele not in self.allele_to_allele_specific_models:
                    self.allele_to_allele_specific_models[allele] = []
                current_models = self.allele_to_allele_specific_models[allele]
                for model in predictor.allele_to_allele_specific_models[allele]:
                    model_name = self.model_name(allele, len(current_models))
                    row = pandas.Series(collections.OrderedDict([
                        ("model_name", model_name),
                        ("allele", allele),
                        ("config_json", json.dumps(model.get_config())),
                        ("model", model),
                    ])).to_frame().T
                    new_manifest_rows.append(row)
                    current_models.append(model)
                    new_model_names.append(model_name)

        self.allele_to_sequence = allele_to_sequence
        self._manifest_df = pandas.concat(
            [original_manifest] + new_manifest_rows,
            ignore_index=True)

        self.clear_cache()
        self.check_consistency()
        return new_model_names

    def canonicalize_allele_name(
            self, raw_name, raise_on_error=True, default_value=None):
        """
        Normalize an allele name and map it to the canonical pseudosequence
        key if possible.

        Tries without IMGT aliases first so that alleles like HLA-C*01:01
        (which aliases map to C*01:02) resolve to their own pseudosequence
        when one exists.

        By default, raises on names that cannot be normalized. Pass
        ``raise_on_error=False`` to return ``default_value`` instead. The
        no-alias-first logic lives in ``AlleleKeyResolver``; training ingestion
        shares it via ``canonicalize_allele_series``.

        Parameters
        ----------
        raw_name : str
        raise_on_error : bool
            Whether to raise a descriptive ``ValueError`` for invalid,
            ambiguous, non-class-I, or unsupported-annotation names.
        default_value : object
            Value returned for an invalid name when ``raise_on_error`` is
            false.

        Returns
        -------
        str
        """
        if (self._pan_table is not None and "allele_to_sequence" not in vars(self)
                and isinstance(raw_name, str)):
            # Resolve common short forms using the same no-alias first step
            # as AlleleKeyResolver. Never use an unverified CSV key directly.
            key = raw_name if raw_name in self._pan_table.raw else normalize_allele_name(
                raw_name, raise_on_error=False, use_allele_aliases=False)
            if self._pan_table.exact_key(key):
                return key

        # Cache one resolver (built from the normalized maps) so
        # the per-row calls in predict_to_dataframe don't reconstruct it each
        # time. Lives in ``self._cache`` so ``clear_cache`` drops it whenever
        # the allele maps change, exactly as ``supported_alleles`` is handled.
        if "allele_key_resolver" not in self._cache:
            self._cache["allele_key_resolver"] = AlleleKeyResolver(
                self.allele_to_sequence, self.allele_to_canonical)
        result = self._cache["allele_key_resolver"].resolve(
            raw_name, raise_on_error=raise_on_error)
        if result is None:
            return default_value
        return result

    def _canonicalize_prediction_alleles(self, raw_alleles, throw):
        """Canonicalize prediction inputs under the caller's error policy."""
        normalized = []
        errors = []
        seen_errors = set()
        for raw_name in raw_alleles:
            try:
                value = self.canonicalize_allele_name(raw_name)
            except (TypeError, ValueError) as error:
                if throw:
                    raise
                value = None
                message = str(error)
                if message not in seen_errors:
                    seen_errors.add(message)
                    errors.append(message)
            normalized.append(value)
        if errors:
            logging.warning(
                "%d invalid or unsupported allele name(s) will receive NaN "
                "predictions: %s",
                len(errors),
                "; ".join(errors),
            )
        return normalized

    @property
    def supported_alleles(self):
        """
        Alleles for which predictions can be made.

        Returns
        -------
        list of string
        """
        if 'supported_alleles' not in self._cache:
            result = set(self.allele_to_allele_specific_models)
            if self.allele_to_sequence:
                result = result.union(self.allele_to_sequence)
            self._cache["supported_alleles"] = sorted(result)
        return self._cache["supported_alleles"]

    @property
    def supported_peptide_lengths(self):
        """
        (minimum, maximum) lengths of peptides supported by *all models*,
        inclusive.

        Returns
        -------
        (int, int) tuple

        """
        if 'supported_peptide_lengths' not in self._cache:
            length_ranges = set(
                network.supported_peptide_lengths
                for network in self.neural_networks)
            result = (
                max(lower for (lower, upper) in length_ranges),
                min(upper for (lower, upper) in length_ranges))
            self._cache["supported_peptide_lengths"] = result
        return self._cache["supported_peptide_lengths"]

    def check_consistency(self):
        """
        Verify that self.manifest_df is consistent with:
        - self.class1_pan_allele_models
        - self.allele_to_allele_specific_models

        Currently only checks for agreement on the total number of models.

        Throws AssertionError if inconsistent.
        """
        num_models = len(self.class1_pan_allele_models) + sum(
            len(v) for v in self.allele_to_allele_specific_models.values())
        assert len(self.manifest_df) == num_models, (
            "Manifest seems out of sync with models: %d vs %d entries: "
            "\n%s\npan-allele: %s\nallele-specific: %s"% (
                len(self.manifest_df),
                num_models,
                str(self.manifest_df),
                str(self.class1_pan_allele_models),
                str(self.allele_to_allele_specific_models)))

    def save(self, models_dir, model_names_to_write=None, write_metadata=True):
        """
        Serialize the predictor to a directory on disk. If the directory does
        not exist it will be created.

        The serialization format consists of a file called "manifest.csv" with
        the configurations of each Class1NeuralNetwork, along with per-network
        files giving the model weights. If there are pan-allele predictors in
        the ensemble, the pseudosequences are also stored in the
        directory. There is also a small file "info.txt" with basic metadata:
        when the models were trained, by whom, on what host.

        Parameters
        ----------
        models_dir : string
            Path to directory. It will be created if it doesn't exist.

        model_names_to_write : list of string, optional
            Only write the weights for the specified models. Useful for
            incremental updates during training. Passing an explicit empty
            list writes no model artifacts; this is used by calibration-only
            updates that replace percentile calibration (CSV or JSON) without touching
            the manifest, weights, model provenance, allele sequences, or
            optimization metadata. Explicit ``metadata_dataframes`` are still
            written when ``write_metadata`` is true.

        write_metadata : boolean, optional
            Whether to write optional metadata
        """
        return persistence.save_predictor(
            self,
            models_dir,
            model_names_to_write=model_names_to_write,
            write_metadata=write_metadata,
        )

    @staticmethod
    def load(models_dir=None, max_models=None, optimization_level=None, stream_models=False):
        """
        Deserialize a predictor from a directory on disk.

        Parameters
        ----------
        models_dir : string, optional
            Path to a standalone affinity predictor. If omitted, use the
            affinity path override or the active release's standalone bundle;
            if that default bundle is absent, load the affinity component of
            the default presentation predictor. Explicit paths take precedence.

        max_models : int, optional
            Maximum number of `Class1NeuralNetwork` instances to load

        optimization_level : int
            If >0, model optimization will be attempted. Defaults to value of
            environment variable MHCFLURRY_OPTIMIZATION_LEVEL (1 when unset).

        stream_models : bool, default False
            For inference with an unmerged pan-only bundle, load and release
            each network per prediction call. Skips automatic merging and
            requires the original weight files to remain available.

        Returns
        -------
        `Class1AffinityPredictor` instance
        """
        if stream_models:
            if optimization_level not in (None, 0):
                raise ValueError("Streaming is incompatible with model merging")
            optimization_level = 0
        predictor = persistence.load_predictor(
            Class1AffinityPredictor,
            models_dir=models_dir,
            max_models=max_models,
            optimization_level=optimization_level,
            optimization_level_default=OPTIMIZATION_LEVEL,
        )
        if stream_models:
            if (not predictor.class1_pan_allele_models
                    or predictor.allele_to_allele_specific_models
                    or predictor.optimization_info.get("pan_models_merged")):
                raise ValueError("Streaming requires an unmerged pan-only bundle")
            predictor._stream_models = True
        return predictor

    def __repr__(self):
        pieces = ["at 0x%0x" % id(self), "[mhcflurry %s]" % __version__]

        pan_models = len(self.class1_pan_allele_models)
        total_models = len(self.neural_networks)
        if total_models == 0:
            pieces.append("[empty]")
        elif pan_models == total_models:
            pieces.append("[pan]")
        elif pan_models == 0:
            pieces.append("[allele-specific]")
        else:
            pieces.append("[pan+allele-specific]")

        if self.provenance_string:
            pieces.append(self.provenance_string)

        return "<Class1AffinityPredictor %s>" % " ".join(pieces)

    def optimize(self, warn=True):
        """
        EXPERIMENTAL: Optimize the predictor for faster predictions.

        Currently the only optimization implemented is to merge multiple pan-
        allele predictors at the PyTorch level.

        The optimization is performed in-place, mutating the instance.

        Returns
        -------
        bool
            Whether optimization was performed

        """
        if self._stream_models:
            return False
        num_class1_pan_allele_models = len(self.class1_pan_allele_models)
        if num_class1_pan_allele_models > 1:
            if any(
                model.hyperparameters.get("num_outputs", 1) != 1
                for model in self.class1_pan_allele_models
            ):
                if warn:
                    logging.warning(
                        "Skipping pan-allele merge optimization for multi-output models."
                    )
                return False
            provenance_string = self.provenance_string
            models_dir = self.models_dir
            try:
                self.class1_pan_allele_models = [
                    Class1NeuralNetwork.merge(
                        self.class1_pan_allele_models,
                        merge_method="concatenate")
                ]
            except NotImplementedError as e:
                if warn:
                    logging.warning("Optimization failed: %s", str(e))
                return False
            self._manifest_df = None
            self.clear_cache()
            self.optimization_info["pan_models_merged"] = True
            self.optimization_info["num_pan_models_merged"] = (
                num_class1_pan_allele_models)
            self.provenance_string = provenance_string
            self.models_dir = models_dir
        else:
            return False
        return True

    @staticmethod
    def model_name(allele, num):
        """
        Generate a model name

        Parameters
        ----------
        allele : string
        num : int

        Returns
        -------
        string

        """
        random_string = hashlib.sha1(
            str(time.time()).encode()).hexdigest()[:16]
        return "%s-%d-%s" % (
            allele.upper().replace("*", "_").replace(":", "_"),
            num,
            random_string)

    @staticmethod
    def weights_path(models_dir, model_name):
        """
        Generate the path to the weights file for a model

        Parameters
        ----------
        models_dir : string
        model_name : string

        Returns
        -------
        string
        """
        return join(models_dir, "weights_%s.npz" % model_name)

    @staticmethod
    def checkpoint_weights_path(models_dir, model_name, policy):
        """Generate the path to a retained training-checkpoint weight file."""
        if policy not in ("terminal", "best"):
            raise ValueError("Unknown checkpoint policy: %s" % policy)
        return join(
            models_dir,
            "checkpoints",
            policy,
            "weights_%s.npz" % model_name,
        )

    @property
    def master_allele_encoding(self):
        """
        An AlleleEncoding containing the universe of alleles specified by
        self.allele_to_sequence.

        Returns
        -------
        AlleleEncoding
        """
        if (self._master_allele_encoding is None or
                self._master_allele_encoding.allele_to_sequence !=
                self.allele_to_sequence):
            self._master_allele_encoding = AlleleEncoding(
                allele_to_sequence=self.allele_to_sequence)
        return self._master_allele_encoding

    def fit_allele_specific_predictors(
            self,
            n_models,
            architecture_hyperparameters_list,
            allele,
            peptides,
            affinities,
            inequalities=None,
            train_rounds=None,
            models_dir_for_save=None,
            verbose=0,
            progress_preamble="",
            progress_print_interval=5.0,
            seed=None):
        """
        Fit one or more allele specific predictors for a single allele using one
        or more neural network architectures.

        The new predictors are saved in the Class1AffinityPredictor instance
        and will be used on subsequent calls to `predict`.

        Parameters
        ----------
        n_models : int
            Number of neural networks to fit

        architecture_hyperparameters_list : list of dict
            List of hyperparameter sets.

        allele : string

        peptides : `EncodableSequences` or list of string

        affinities : list of float
            nM affinities

        inequalities : list of string, each element one of ">", "<", or "="
            See `Class1NeuralNetwork.fit` for details.

        train_rounds : sequence of int
            Each training point i will be used on training rounds r for which
            train_rounds[i] > r, r >= 0.

        models_dir_for_save : string, optional
            If specified, the Class1AffinityPredictor is (incrementally) written
            to the given models dir after each neural network is fit.

        verbose : int
            Verbosity level for training output

        progress_preamble : string
            Optional string of information to include in each progress update

        progress_print_interval : float
            How often (in seconds) to print progress. Set to None to disable.

        seed : int, optional
            Base seed for this allele's fits. When given, each (model_num,
            architecture_num) pair gets a distinct sub-seed derived from it,
            so ensemble members are decorrelated but the whole call is
            reproducible. When None, each `Class1NeuralNetwork.fit` is left
            entropy-seeded as before.

        Returns
        -------
        list of `Class1NeuralNetwork`
        """

        allele = normalize_allele_name(allele)
        if allele not in self.allele_to_allele_specific_models:
            self.allele_to_allele_specific_models[allele] = []

        encodable_peptides = EncodableSequences.create(peptides)
        affinities = numpy.asarray(affinities)
        inequalities = (
            None if inequalities is None else numpy.asarray(inequalities)
        )
        peptides_affinities_inequalities_per_round = [
            (encodable_peptides, affinities, inequalities)
        ]

        if train_rounds is not None:
            train_rounds = numpy.asarray(train_rounds)
            for round in sorted(set(train_rounds)):
                round_mask = train_rounds > round
                if round_mask.any():
                    sub_encodable_peptides = EncodableSequences.create(
                        encodable_peptides.sequences[round_mask])
                    peptides_affinities_inequalities_per_round.append((
                        sub_encodable_peptides,
                        affinities[round_mask],
                        None if inequalities is None else inequalities[round_mask]))
        n_rounds = len(peptides_affinities_inequalities_per_round)

        n_architectures = len(architecture_hyperparameters_list)

        # Adjust progress info to indicate number of models and
        # architectures.
        pieces = []
        if n_models > 1:
            pieces.append("Model {model_num:2d} / {n_models:2d}")
        if n_architectures > 1:
            pieces.append(
                "Architecture {architecture_num:2d} / {n_architectures:2d}")
        if len(peptides_affinities_inequalities_per_round) > 1:
            pieces.append("Round {round:2d} / {n_rounds:2d}")
        pieces.append("{n_peptides:4d} peptides")
        progress_preamble_template = "[ %s ] {user_progress_preamble}" % (
            ", ".join(pieces))

        models = []
        for model_num in range(n_models):
            for (architecture_num, architecture_hyperparameters) in enumerate(
                    architecture_hyperparameters_list):
                model = Class1NeuralNetwork(**architecture_hyperparameters)
                for round_num in range(n_rounds):
                    # Distinct sub-seed per (ensemble member, architecture,
                    # round) so members don't initialize identically and each
                    # round sees a different shuffle / random-negative draw,
                    # while the whole call stays reproducible from the
                    # caller's base seed. fit() re-seeds the global RNG at its
                    # start, so the round_num must be part of the mix —
                    # otherwise every round would replay round 0's randomness.
                    fit_seed = (
                        None if seed is None
                        else derive_seed(
                            seed, model_num, architecture_num, round_num))
                    (round_peptides, round_affinities, round_inequalities) = (
                        peptides_affinities_inequalities_per_round[round_num]
                    )
                    model.fit(
                        round_peptides,
                        round_affinities,
                        inequalities=round_inequalities,
                        verbose=verbose,
                        seed=fit_seed,
                        progress_preamble=progress_preamble_template.format(
                            n_peptides=len(round_peptides),
                            round=round_num,
                            n_rounds=n_rounds,
                            user_progress_preamble=progress_preamble,
                            model_num=model_num + 1,
                            n_models=n_models,
                            architecture_num=architecture_num + 1,
                            n_architectures=n_architectures),
                        progress_print_interval=progress_print_interval)

                model_name = self.model_name(allele, model_num)
                row = pandas.Series(collections.OrderedDict([
                    ("model_name", model_name),
                    ("allele", allele),
                    ("config_json", json.dumps(model.get_config())),
                    ("model", model),
                ])).to_frame().T
                self._manifest_df = pandas.concat(
                    [self.manifest_df, row], ignore_index=True)
                self.allele_to_allele_specific_models[allele].append(model)
                if models_dir_for_save:
                    self.save(
                        models_dir_for_save, model_names_to_write=[model_name])
                models.append(model)

        self.clear_cache()
        return models

    def fit_class1_pan_allele_models(
            self,
            n_models,
            architecture_hyperparameters,
            alleles,
            peptides,
            affinities,
            inequalities,
            models_dir_for_save=None,
            verbose=1,
            progress_preamble="",
            progress_print_interval=5.0,
            seed=None):
        """
        Fit one or more pan-allele predictors using a single neural network
        architecture.

        The new predictors are saved in the Class1AffinityPredictor instance
        and will be used on subsequent calls to `predict`.

        Parameters
        ----------
        n_models : int
            Number of neural networks to fit

        architecture_hyperparameters : dict

        alleles : list of string
            Allele names (not sequences) corresponding to each peptide

        peptides : `EncodableSequences` or list of string

        affinities : list of float
            nM affinities

        inequalities : list of string, each element one of ">", "<", or "="
            See Class1NeuralNetwork.fit for details.

        models_dir_for_save : string, optional
            If specified, the Class1AffinityPredictor is (incrementally) written
            to the given models dir after each neural network is fit.

        verbose : int
            Verbosity level for training output

        progress_preamble : string
            Optional string of information to include in each progress update

        progress_print_interval : float
            How often (in seconds) to print progress. Set to None to disable.

        seed : int, optional
            Base seed for these fits. When given, each ensemble member gets a
            distinct sub-seed derived from it, so members are decorrelated but
            the whole call is reproducible. When None, each
            `Class1NeuralNetwork.fit` is left entropy-seeded as before.

        Returns
        -------
        list of `Class1NeuralNetwork`
        """

        alleles = pandas.Series(alleles).map(normalize_allele_name)
        allele_encoding = AlleleEncoding(
            alleles,
            borrow_from=self.master_allele_encoding)

        encodable_peptides = EncodableSequences.create(peptides)
        models = []
        for i in range(n_models):
            logging.info("Training model %d / %d", i + 1, n_models)
            model = Class1NeuralNetwork(**architecture_hyperparameters)
            fit_seed = None if seed is None else derive_seed(seed, i)
            model.fit(
                encodable_peptides,
                affinities,
                inequalities=inequalities,
                allele_encoding=allele_encoding,
                verbose=verbose,
                seed=fit_seed,
                progress_preamble=progress_preamble,
                progress_print_interval=progress_print_interval)

            model_name = self.model_name("pan-class1", i)
            row = pandas.Series(collections.OrderedDict([
                ("model_name", model_name),
                ("allele", "pan-class1"),
                ("config_json", json.dumps(model.get_config())),
                ("model", model),
            ])).to_frame().T
            self._manifest_df = pandas.concat(
                [self.manifest_df, row], ignore_index=True)
            self.class1_pan_allele_models.append(model)
            if models_dir_for_save:
                self.save(
                    models_dir_for_save, model_names_to_write=[model_name])
            models.append(model)

        self.clear_cache()
        return models

    def add_pan_allele_model(self, model, models_dir_for_save=None):
        """
        Add a pan-allele model to the ensemble and optionally do an incremental
        save.

        Parameters
        ----------
        model : Class1NeuralNetwork
        models_dir_for_save : string
            Directory to save resulting ensemble to
        """
        if self.optimization_info.get("pan_models_merged"):
            raise ValueError(
                "Cannot add_pan_allele_model to an optimized (merged) pan-allele "
                "predictor; load with optimization_level=0 before adding models."
            )
        model_name = self.model_name("pan-class1", len(self.class1_pan_allele_models))
        row = pandas.Series(collections.OrderedDict([
            ("model_name", model_name),
            ("allele", "pan-class1"),
            ("config_json", json.dumps(model.get_config())),
            ("model", model),
        ])).to_frame().T
        self._manifest_df = pandas.concat(
            [self.manifest_df, row], ignore_index=True)
        self.class1_pan_allele_models.append(model)
        self.clear_cache()
        self.check_consistency()
        if models_dir_for_save:
            self.save(
                models_dir_for_save, model_names_to_write=[model_name])

    def _sync_allele_to_canonical_for_keys(self, canonical_keys):
        """Update ``self.allele_to_canonical`` for newly registered allele keys."""
        if self.allele_to_sequence is None:
            return
        for canonical_name in canonical_keys:
            # If a previously aliased target is now present directly, remove the
            # stale redirect so exact keys take precedence.
            self.allele_to_canonical.pop(canonical_name, None)
            aliased = normalize_allele_name(
                canonical_name,
                raise_on_error=False,
                use_allele_aliases=True,
            )
            if (
                aliased is not None
                and aliased != canonical_name
                and aliased not in self.allele_to_sequence
            ):
                self.allele_to_canonical[aliased] = canonical_name

    def add_allele_from_sequence(
            self,
            allele,
            protein_sequence,
            *,
            gene="",
            mutations=(),
            allow_fragments=False,
            overwrite=False):
        """Extract a Class I pseudosequence via ``mhcseqs`` and register it.

        Allows predicting binding affinity for a novel allele, non-model
        species, or point mutant from its raw heavy-chain amino acid sequence
        without modifying existing alleles.

        Parameters
        ----------
        allele : str
            MHC Class I allele name. Normalized via ``mhcgnomes``.
        protein_sequence : str
            Full-length, mature, or partial Class I heavy-chain protein
            sequence.
        gene : str, optional
            Optional gene symbol hint passed to ``mhcseqs``.
        mutations : sequence of str, optional
            Optional mature-numbered point mutations (e.g. ``("K66A",)``)
            applied before binding-groove extraction.
        allow_fragments : bool, optional
            If True, allow single-domain fragments (padding the missing groove
            domain with ``"X"``). Default: False.
        overwrite : bool, optional
            If True, allow replacing an existing pseudosequence for ``allele``.
            Default: False.

        Returns
        -------
        str
            The extracted fixed-length pseudosequence registered for
            ``allele``.
        """
        from .pseudosequences import (
            extract_class1_pseudosequence,
            pseudosequence_length,
        )

        if self.allele_to_sequence is None:
            raise ValueError(
                "This predictor has no allele_to_sequence table (not a "
                "pan-allele predictor)."
            )
        length = pseudosequence_length(self.allele_to_sequence)
        if length is None:
            raise ValueError(
                "Cannot infer a uniform pseudosequence length from "
                "self.allele_to_sequence."
            )

        canonical = normalize_allele_name(allele, use_allele_aliases=False)
        if not overwrite and canonical in self.allele_to_sequence:
            raise ValueError(
                "Allele %r is already in allele_to_sequence. Pass "
                "overwrite=True to replace it." % canonical
            )

        pseudosequence = extract_class1_pseudosequence(
            protein_sequence,
            length=length,
            allele=canonical,
            gene=gene,
            mutations=mutations,
            allow_fragments=allow_fragments,
        )
        self.allele_to_sequence[canonical] = pseudosequence
        self._sync_allele_to_canonical_for_keys((canonical,))
        self._master_allele_encoding = None
        self._cache.clear()
        return pseudosequence

    def extend_alleles_from_mhcseqs(
            self,
            sequences_csv=None,
            *,
            rows=None,
            prefer_existing=True,
            lock_existing=False,
            max_x=None,
            include_fragments=False):
        """Strictly generalize ``self.allele_to_sequence`` using ``mhcseqs``.

        Preserves all existing non-``X`` allele pseudosequences by default
        (``prefer_existing=True``), upgrades ``X``-containing entries when
        ``mhcseqs`` supplies more complete grooves (unless
        ``lock_existing=True``, which freezes every existing entry verbatim),
        and adds all newly covered Class I alleles from ``mhcseqs``.

        Parameters
        ----------
        sequences_csv : str, optional
            Path to ``mhc-full-seqs.csv`` (defaults to the standard ``mhcseqs``
            search order). Ignored when ``rows`` is supplied.
        rows : iterable of mapping, optional
            Pre-loaded ``mhcseqs`` row mappings.
        prefer_existing : bool, optional
            Preserve existing non-``X`` pseudosequences verbatim so predictions
            on previously supported alleles never drift. Default: True.
        lock_existing : bool, optional
            Freeze every existing entry verbatim (even entries containing
            ``"X"``) so previously trained alleles can never change.
            Default: False.
        max_x : int, optional
            Maximum allowed ``"X"`` characters in added pseudosequences.
        include_fragments : bool, optional
            Include single-domain groove fragments padded with ``"X"``.

        Returns
        -------
        int
            Number of newly added alleles.
        """
        from .pseudosequences import extend_allele_to_sequence_from_mhcseqs

        if self.allele_to_sequence is None:
            raise ValueError(
                "This predictor has no allele_to_sequence table (not a "
                "pan-allele predictor)."
            )
        before = set(self.allele_to_sequence)
        updated = extend_allele_to_sequence_from_mhcseqs(
            self.allele_to_sequence,
            sequences_csv=sequences_csv,
            rows=rows,
            prefer_existing=prefer_existing,
            lock_existing=lock_existing,
            max_x=max_x,
            include_fragments=include_fragments,
            normalize_alleles=True,
        )
        added_keys = set(updated) - before
        self.allele_to_sequence = updated
        self._sync_allele_to_canonical_for_keys(added_keys)
        self._master_allele_encoding = None
        self._cache.clear()
        return len(added_keys)

    def percentile_ranks(self, affinities, allele=None, alleles=None, throw=True):
        """
        Return percentile ranks for the given ic50 affinities and alleles.

        The 'allele' and 'alleles' argument are as in the `predict` method.
        Specify one of these.

        Parameters
        ----------
        affinities : sequence of float
            nM affinities
        allele : string
        alleles : sequence of string
        throw : boolean
            If True, a ValueError will be raised in the case of unsupported
            alleles. If False, a warning will be logged and NaN will be returned
            for those percentile ranks.

        Returns
        -------
        numpy.array of float
        """
        if allele is not None:
            normalized_allele = self._canonicalize_prediction_alleles(
                [allele], throw=throw)[0]
            if normalized_allele is None:
                return numpy.full(len(affinities), numpy.nan, dtype="float64")
            calibrated_allele = self.percent_rank_calibrated_allele(
                normalized_allele
            )
            if calibrated_allele is not None:
                transform = self.allele_to_percent_rank_transform[calibrated_allele]
                try:
                    return transform.transform(affinities)
                except ValueError as error:
                    # Compact curves reject non-positive or infinite affinities
                    # where histogram bins clamped them. Honor the documented
                    # throw contract instead of raising from inside a batch.
                    message = (
                        "Percentile ranks for %s require positive finite nM "
                        "affinities or NaN: %s" % (calibrated_allele, error))
                    if throw:
                        raise ValueError(message) from error
                    warnings.warn(message)
                    return numpy.full(len(affinities), numpy.nan, dtype="float64")

            allele_repr = allele + (
                "" if allele == normalized_allele
                else " (normalized to %s)" % normalized_allele)
            affinity_known = (
                self.allele_to_sequence is not None
                and normalized_allele in self.allele_to_sequence
            )
            hint_lines = [
                "Missing percentile-rank calibration for %s." % allele_repr,
            ]
            if affinity_known:
                hint_lines.append(
                    "Affinity predictions are available; percentile ranks are not."
                )
            else:
                hint_lines.append(
                    "The predictor also lacks an allele sequence for %s; "
                    "affinity prediction is unavailable." % normalized_allele
                )
            calibrate_command = ["mhcflurry", "calibrate-percentile-ranks"]
            models_dir = self.models_dir_for_diagnostics()
            if models_dir:
                calibrate_command.extend(["--models-dir", models_dir])
            calibrate_command.extend(["--allele", normalized_allele, "..."])
            calibrate_command = " ".join(
                shlex.quote(part) for part in calibrate_command
            )
            if models_dir:
                command_message = "Calibrate with: `%s`." % calibrate_command
            else:
                command_message = (
                    "Calibrate with: `%s` against this models directory."
                    % calibrate_command
                )
            hint_lines.append(
                command_message
            )
            msg = " ".join(hint_lines)
            if throw:
                raise ValueError(msg)
            warnings.warn(msg)
            return numpy.ones(len(affinities)) * numpy.nan  # Return NaNs

        if alleles is None:
            raise ValueError("Specify allele or alleles")

        df = pandas.DataFrame({"affinity": affinities})
        df["allele"] = alleles
        df["result"] = numpy.nan
        missing_mask = df["allele"].isna()
        if missing_mask.any():
            msg = "Missing (None/NaN) allele in %d row(s)" % int(
                missing_mask.sum()
            )
            if throw:
                raise ValueError(msg)
            warnings.warn(msg)
        for (allele, sub_df) in df.loc[~missing_mask].groupby("allele"):
            df.loc[sub_df.index, "result"] = self.percentile_ranks(
                sub_df.affinity, allele=allele, throw=throw)
        return df.result.values

    def models_dir_for_diagnostics(self):
        """Return explicit or inferred models dir for user-facing messages."""
        if self.models_dir:
            return self.models_dir

        source_dirs = set()
        for model in self.neural_networks:
            for path in getattr(model, "network_weight_paths", ()):
                source_dir = dirname(path)
                if source_dir:
                    source_dirs.add(abspath(source_dir))
        if len(source_dirs) == 1:
            return next(iter(source_dirs))
        return None

    def percent_rank_calibrated_allele(self, allele):
        """Return the allele key whose percentile-rank transform applies.

        Percent-rank calibration is allele-specific, but pan predictors can
        reuse calibration from another allele with the same pseudosequence.
        This helper centralizes that equivalence check for prediction and CLI
        status/filtering code.
        """
        normalized_allele = self.canonicalize_allele_name(allele)
        if normalized_allele in self.allele_to_percent_rank_transform:
            return normalized_allele

        if (
                self.allele_to_sequence is None
                or normalized_allele not in self.allele_to_sequence):
            return None

        sequence = self.allele_to_sequence[normalized_allele]
        for other_allele in sorted(self.allele_to_sequence):
            if (
                    self.allele_to_sequence[other_allele] == sequence
                    and other_allele in self.allele_to_percent_rank_transform):
                return other_allele
        return None

    def predict(
            self,
            peptides,
            alleles=None,
            allele=None,
            throw=True,
            centrality_measure=DEFAULT_CENTRALITY_MEASURE,
            model_kwargs=None):
        """
        Predict nM binding affinities.

        If multiple predictors are available for an allele, the predictions are
        the geometric means of the individual model (nM) predictions.

        One of 'allele' or 'alleles' must be specified. If 'allele' is specified
        all predictions will be for the given allele. If 'alleles' is specified
        it must be the same length as 'peptides' and give the allele
        corresponding to each peptide.

        Parameters
        ----------
        peptides : `EncodableSequences` or list of string
        alleles : list of string
        allele : string
        throw : boolean
            If True, a ValueError will be raised in the case of unsupported
            alleles or peptide lengths. If False, a warning will be logged and
            the predictions for the unsupported alleles or peptides will be NaN.
        centrality_measure : string or callable
            Measure of central tendency to use to combine predictions in the
            ensemble. Options include: mean, median, robust_mean.
        model_kwargs : dict
            Additional keyword arguments to pass to Class1NeuralNetwork.predict
        Returns
        -------
        numpy.array of predictions
        """
        if model_kwargs is None:
            model_kwargs = {}
        df = self.predict_to_dataframe(
            peptides=peptides,
            alleles=alleles,
            allele=allele,
            throw=throw,
            include_percentile_ranks=False,
            include_confidence_intervals=False,
            centrality_measure=centrality_measure,
            model_kwargs=model_kwargs,
        )
        return df.prediction.values

    def predict_numeric(self, peptides, allele,
                        centrality_measure=DEFAULT_CENTRALITY_MEASURE, model_kwargs=None):
        """Score numeric peptides for one allele without materializing strings.

        Parameters
        ----------
        peptides : NumericSequences
            Unaligned integer residues and actual lengths, on CPU or device.
        allele : str
            One sequence-resolved allele for all rows. Unsupported alleles,
            lengths and noncanonical residues raise, as with ``predict(throw=True)``.
        centrality_measure : str or callable
            The same log-affinity ensemble aggregation used by ``predict``.
        model_kwargs : dict, optional
            Network prediction options, including batch size.

        Returns
        -------
        numpy.ndarray
            Float64 ensemble affinities in input order (nM).
        """
        from .numeric_sequences import NumericSequences, UNKNOWN_INDEX
        if not isinstance(peptides, NumericSequences):
            raise TypeError("predict_numeric requires NumericSequences")
        canonical = self._canonicalize_prediction_alleles([allele], throw=True)[0]
        if not len(peptides):
            return numpy.empty(0, dtype="float64")
        minimum, maximum = self.supported_peptide_lengths
        if ((peptides.lengths < minimum) | (peptides.lengths > maximum)).any():
            raise ValueError("Numeric peptide lengths outside supported range")
        import torch
        active = torch.arange(peptides.indices.shape[1], device=peptides.indices.device)[None, :] < peptides.lengths[:, None]
        if (active & (peptides.indices == UNKNOWN_INDEX)).any():
            raise ValueError("Numeric peptides have nonstandard amino acids")
        kwargs = model_kwargs or {}
        predictions = []
        if self.class1_pan_allele_models:
            allele_to_sequence = self._prediction_sequences()
            if canonical not in allele_to_sequence:
                raise ValueError("No sequences for allele: " + str(canonical))
            encoding = AlleleEncoding(
                [canonical] * len(peptides), {canonical: allele_to_sequence[canonical]})
            for model in self.class1_pan_allele_models:
                predictions.append(self._predict_pan_member(model, peptides, allele_encoding=encoding,
                    output_index=None if self.optimization_info.get("pan_models_merged") else 0, **kwargs))
        if self.allele_to_allele_specific_models:
            models = self.allele_to_allele_specific_models.get(canonical)
            if not models:
                raise ValueError("No single-allele models for allele: " + str(canonical))
            predictions.extend(model.predict(peptides, **kwargs) for model in models)
        if not predictions:
            raise ValueError("No affinity models available")
        matrix = numpy.concatenate([numpy.asarray(value).reshape(len(peptides), -1) for value in predictions], axis=1)
        logs = numpy.log(matrix.astype("float64"))
        centrality = centrality_measure if callable(centrality_measure) else CENTRALITY_MEASURES[centrality_measure]
        valid = (~numpy.isnan(logs)).any(axis=1)
        result = numpy.full(len(peptides), numpy.nan, dtype="float64")
        result[valid] = numpy.exp(centrality(logs[valid]))
        return result

    def predict_cartesian_pan_allele(
            self,
            peptides,
            alleles,
            throw=True,
            centrality_measure=DEFAULT_CENTRALITY_MEASURE,
            model_kwargs=None):
        """
        Predict a peptide x allele matrix using the optimized pan-allele path.

        Returns ``None`` when the predictor is not a single optimized merged
        pan-allele model. Callers can then fall back to ``predict``. This path
        keeps peptide encodings unique, computes the peptide stage once per
        peptide batch, and combines it with allele embeddings on-device.
        """
        if model_kwargs is None:
            model_kwargs = {}
        else:
            model_kwargs = dict(model_kwargs)

        if (
                not self.optimization_info.get("pan_models_merged", False)
                or len(self.class1_pan_allele_models) != 1
                or self.allele_to_allele_specific_models):
            return None

        import torch
        from .pytorch_sizing import (
            DEFAULT_PREDICT_BATCH_SIZE,
            resolve_prediction_batch_size,
        )
        from .pytorch_training import (
            configure_matmul_precision,
            maybe_compile_network,
        )

        peptides = EncodableSequences.create(peptides)
        if len(peptides) == 0 or len(alleles) == 0:
            return numpy.empty((len(peptides), len(alleles)), dtype="float64")

        (min_peptide_length, max_peptide_length) = (
            self.supported_peptide_lengths)
        peptide_df = pandas.DataFrame({"peptide": peptides.sequences})
        sequence_length = peptide_df.peptide.str.len()
        supported_peptide = (
            (sequence_length >= min_peptide_length) &
            (sequence_length <= max_peptide_length)
        )
        if (~supported_peptide).any():
            msg = (
                "%d peptides have lengths outside of supported range [%d, %d]: "
                "%s" % (
                    (~supported_peptide).sum(),
                    min_peptide_length,
                    max_peptide_length,
                    str(peptide_df.loc[~supported_peptide].peptide.unique())))
            if throw:
                raise ValueError(msg)
            logging.warning(msg)

        peptide_has_valid_amino_acids = (
            (~supported_peptide) |
            peptide_df.peptide.str.upper().str.match("^[ACDEFGHIKLMNPQRSTVWY]+$")
        )
        supported_peptide = supported_peptide & peptide_has_valid_amino_acids
        if (~peptide_has_valid_amino_acids).any():
            msg = (
                "%d peptides have nonstandard amino acids: "
                "%s" % (
                    (~peptide_has_valid_amino_acids).sum(),
                    str(peptide_df.loc[
                        ~peptide_has_valid_amino_acids
                    ].peptide.unique())))
            if throw:
                raise ValueError(msg)
            logging.warning(msg)

        normalized_alleles = self._canonicalize_prediction_alleles(
            alleles, throw=throw)
        allele_to_sequence = self._prediction_sequences()
        unsupported_alleles = sorted({
            allele for allele in normalized_alleles
            if (
                allele is not None
                and allele not in allele_to_sequence
            )
        })
        if unsupported_alleles:
            msg = "No sequences for allele(s): %s." % " ".join(
                unsupported_alleles)
            if throw:
                raise ValueError(msg)
            logging.warning(msg)
        supported_allele_indices = numpy.asarray([
            i for (i, allele) in enumerate(normalized_alleles)
            if (
                allele is not None
                and allele in allele_to_sequence
            )
        ], dtype="int64")
        n_peptides = len(peptides)
        n_alleles = len(normalized_alleles)
        result = numpy.full((n_peptides, n_alleles), numpy.nan, dtype="float64")
        if len(supported_allele_indices) == 0:
            return result
        supported_alleles = [
            normalized_alleles[i] for i in supported_allele_indices]

        model_obj = self.class1_pan_allele_models[0]
        allele_encoding = AlleleEncoding(
            supported_alleles,
            {key: allele_to_sequence[key] for key in supported_alleles})
        (
            allele_encoding_input,
            allele_representations,
        ) = model_obj.allele_encoding_to_network_input(allele_encoding)
        model_obj.set_allele_representations(allele_representations)

        device = model_obj.get_device()
        configure_matmul_precision(device)
        network = model_obj.network(borrow=True)
        network.to(device)
        network = maybe_compile_network(network, device)
        network.eval()

        supported_indices = numpy.flatnonzero(supported_peptide.to_numpy())
        if len(supported_indices) == 0:
            return result
        peptides_to_predict = EncodableSequences.create(
            peptides.sequences[supported_indices])
        peptide_input = model_obj.peptides_to_network_input(peptides_to_predict)
        requested_batch_size = model_kwargs.get(
            "batch_size", DEFAULT_PREDICT_BATCH_SIZE)
        auto_batch_size = requested_batch_size in (None, "auto")
        if auto_batch_size:
            # The network expands each peptide chunk across every allele. The
            # generic batch resolver returns a safe *network-row* budget, so
            # convert that cartesian-row budget back to peptides. Treating it
            # directly as a peptide count overstates the safe allocation by the
            # number of alleles and starts large-genotype calls with avoidable
            # OOM retries.
            cartesian_rows = resolve_prediction_batch_size(
                requested_batch_size,
                device,
                model=network,
                num_workers_per_gpu=model_kwargs.get("num_workers_per_gpu", 1),
                total_rows=len(supported_indices) * len(supported_alleles),
            )
            batch_size = max(
                1,
                int(cartesian_rows) // len(supported_alleles),
            )
        else:
            # An explicit batch size retains the public API's historical
            # meaning: number of peptides per cartesian forward.
            batch_size = resolve_prediction_batch_size(
                requested_batch_size,
                device,
                model=network,
                num_workers_per_gpu=model_kwargs.get("num_workers_per_gpu", 1),
                total_rows=len(supported_indices),
            )
        batch_size = int(batch_size)

        allele_encoding_input = numpy.asarray(allele_encoding_input)
        if not allele_encoding_input.flags.writeable:
            allele_encoding_input = allele_encoding_input.copy()
        allele_idx = torch.from_numpy(allele_encoding_input).to(device)
        peptide_is_indices = model_obj.uses_peptide_torch_encoding()

        if callable(centrality_measure):
            centrality_function = centrality_measure
        else:
            centrality_function = CENTRALITY_MEASURES[centrality_measure]

        def peptide_tensor(batch_array):
            batch_array = numpy.asarray(batch_array)
            if not batch_array.flags.writeable:
                batch_array = batch_array.copy()
            keep_int = (
                peptide_is_indices
                and batch_array.ndim == 2
                and numpy.issubdtype(batch_array.dtype, numpy.integer)
            )
            if not keep_int:
                batch_array = numpy.asarray(batch_array, dtype=numpy.float32)
            return torch.from_numpy(batch_array).to(device)

        while True:
            try:
                with torch.no_grad():
                    for start in range(
                            0, len(peptides_to_predict), batch_size):
                        end = min(start + batch_size, len(peptides_to_predict))
                        peptide_batch = peptide_tensor(peptide_input[start:end])
                        peptide_stage = network.forward_peptide_stage(
                            peptide_batch)
                        output = network.forward_cartesian_from_peptide_stage(
                            peptide_stage,
                            allele_idx,
                        )
                        affinities = to_ic50(output.detach().cpu().numpy())
                        if affinities.ndim == 3 and affinities.shape[2] > 1:
                            log_values = numpy.log(
                                affinities.reshape((-1, affinities.shape[2]))
                            )
                            centers = numpy.exp(centrality_function(log_values))
                            affinities = centers.reshape(
                                len(supported_alleles), end - start)
                        else:
                            affinities = affinities.reshape(
                                len(supported_alleles), end - start)
                        result[numpy.ix_(
                            supported_indices[start:end],
                            supported_allele_indices,
                        )] = affinities.T
                break
            except RuntimeError as exc:
                from .pytorch_sizing import (
                    is_device_out_of_memory_error,
                    release_device_memory_after_oom,
                )
                if (
                        not auto_batch_size
                        or batch_size <= 1
                        or not is_device_out_of_memory_error(exc)):
                    raise
                previous_batch_size = batch_size
                batch_size = max(1, batch_size // 2)
                peptide_batch = None
                peptide_stage = None
                output = None
                affinities = None
                release_device_memory_after_oom(device)
                logging.warning(
                    "Auto cartesian batch OOM at %d peptides; retrying at %d.",
                    previous_batch_size,
                    batch_size,
                )
        return result

    def predict_to_dataframe(
            self,
            peptides,
            alleles=None,
            allele=None,
            throw=True,
            include_individual_model_predictions=False,
            include_percentile_ranks=True,
            include_confidence_intervals=True,
            centrality_measure=DEFAULT_CENTRALITY_MEASURE,
            model_kwargs=None):
        """
        Predict nM binding affinities with optional ensemble-member detail.

        The default output includes the 5th and 95th percentiles of member
        predictions, interpolated in log-affinity space. These describe
        ensemble spread, not calibrated confidence intervals for true affinity.

        If multiple predictors are available for an allele, the predictions are
        the geometric means of the individual model predictions.

        One of 'allele' or 'alleles' must be specified. If 'allele' is specified
        all predictions will be for the given allele. If 'alleles' is specified
        it must be the same length as 'peptides' and give the allele
        corresponding to each peptide.

        Parameters
        ----------
        peptides : `EncodableSequences` or list of string
        alleles : list of string
        allele : string
        throw : boolean
            If True, a ValueError will be raised in the case of unsupported
            alleles or peptide lengths. If False, a warning will be logged and
            the predictions for the unsupported alleles or peptides will be NaN.
        include_individual_model_predictions : boolean
            If True, the predictions of each individual model are included as
            columns in the result DataFrame.
        include_percentile_ranks : boolean, default True
            If True, a "prediction_percentile" column will be included giving
            the percentile ranks. If no percentile rank info is available,
            this will be ignored with a warning.
        include_confidence_intervals : boolean, default True
            Include ``prediction_low`` and ``prediction_high``, the 5th and
            95th ensemble-member percentiles described above.
        centrality_measure : string or callable
            Measure of central tendency to use to combine predictions in the
            ensemble. Options include: mean, median, robust_mean.
        model_kwargs : dict
            Additional keyword arguments to pass to Class1NeuralNetwork.predict

        Returns
        -------
        `pandas.DataFrame` of predictions
        """
        if model_kwargs is None:
            model_kwargs = {}
        if isinstance(peptides, str):
            raise TypeError("peptides must be a list or array, not a string")
        if isinstance(alleles, str):
            raise TypeError("alleles must be a list or array, not a string")
        if allele is None and alleles is None:
            raise ValueError("Must specify 'allele' or 'alleles'.")

        peptides = EncodableSequences.create(peptides)
        df = pandas.DataFrame({
            'peptide': peptides.sequences
        }, copy=False)

        if allele is not None:
            if alleles is not None:
                raise ValueError("Specify exactly one of allele or alleles")
            normalized_allele = self._canonicalize_prediction_alleles(
                [allele], throw=throw)[0]
            df["allele"] = (
                normalized_allele
                if pandas.notna(normalized_allele)
                else allele
            )
            df["normalized_allele"] = normalized_allele
        else:
            assert alleles is not None
            normalized_alleles = self._canonicalize_prediction_alleles(
                alleles, throw=throw)
            df["allele"] = [
                normalized if pandas.notna(normalized) else raw
                for (raw, normalized) in zip(alleles, normalized_alleles)
            ]
            df["normalized_allele"] = normalized_alleles
        unique_alleles = [
            value for value in df.normalized_allele.unique()
            if pandas.notna(value)
        ]

        if len(df) == 0:
            # No predictions.
            logging.warning("Predicting for 0 peptides.")
            columns = ['peptide', 'allele', 'prediction']
            if include_confidence_intervals:
                columns.extend(['prediction_low', 'prediction_high'])
            if include_individual_model_predictions:
                num_pan_models = (
                    self.optimization_info["num_pan_models_merged"]
                    if self.optimization_info
                    and "num_pan_models_merged" in self.optimization_info
                    else len(self.class1_pan_allele_models)
                )
                for i in range(num_pan_models):
                    columns.append("model_pan_%d" % i)
            if include_percentile_ranks and self.allele_to_percent_rank_transform:
                columns.append('prediction_percentile')
            return pandas.DataFrame(columns=columns)

        (min_peptide_length, max_peptide_length) = (
            self.supported_peptide_lengths)

        if (peptides.min_length < min_peptide_length or
                peptides.max_length > max_peptide_length):
            # Only compute this if needed
            all_peptides_supported = False
            sequence_length = df.peptide.str.len()
            df["supported_peptide"] = (
                (sequence_length >= min_peptide_length) &
                (sequence_length <= max_peptide_length))
            if (~df.supported_peptide).any():
                msg = (
                    "%d peptides have lengths outside of supported range [%d, %d]: "
                    "%s" % (
                        (~df.supported_peptide).sum(),
                        min_peptide_length,
                        max_peptide_length,
                        str(df.loc[~df.supported_peptide].peptide.unique())))
                if throw:
                    raise ValueError(msg)
                logging.warning(msg)
        else:
            # Handle common case efficiently.
            df["supported_peptide"] = True
            all_peptides_supported = True

        peptide_has_valid_amino_acids = (
            (~df.supported_peptide) |
            df.peptide.str.upper().str.match("^[ACDEFGHIKLMNPQRSTVWY]+$"))
        df["supported_peptide"] = (
                df["supported_peptide"] & peptide_has_valid_amino_acids)

        if (~peptide_has_valid_amino_acids).any():
            all_peptides_supported = False
            msg = (
                "%d peptides have nonstandard amino acids: "
                "%s" % (
                    (~peptide_has_valid_amino_acids).sum(),
                    str(df.loc[~peptide_has_valid_amino_acids].peptide.unique())))
            if throw:
                raise ValueError(msg)
            logging.warning(msg)

        num_pan_models = (
            len(self.class1_pan_allele_models)
            if not self.optimization_info.get("pan_models_merged", False)
            else self.optimization_info["num_pan_models_merged"])
        max_single_allele_models = max(
            len(self.allele_to_allele_specific_models.get(allele, []))
            for allele in unique_alleles
        ) if unique_alleles else 0
        predictions_array = numpy.zeros(
            shape=(df.shape[0], num_pan_models + max_single_allele_models),
            dtype="float64")
        predictions_array[:] = numpy.nan

        if self.class1_pan_allele_models:
            allele_to_sequence = self._prediction_sequences()
            unsupported_alleles = [
                allele for allele in unique_alleles
                if allele not in allele_to_sequence
            ]
            if unsupported_alleles:
                truncate_at = 100
                allele_string = " ".join(
                    sorted(allele_to_sequence)[:truncate_at])
                if len(allele_to_sequence) > truncate_at:
                    allele_string += " + %d more alleles" % (
                        len(allele_to_sequence) - truncate_at)
                msg = (
                    "No sequences for allele(s): %s.\n"
                    "Supported alleles: %s" % (
                        " ".join(unsupported_alleles), allele_string))
                if throw:
                    raise ValueError(msg)
                logging.warning(msg)
            mask = df.supported_peptide & df.normalized_allele.notnull() & (
                ~df.normalized_allele.isin(unsupported_alleles))

            row_slice = None
            if mask is None or mask.all():
                row_slice = slice(None, None, None)  # all rows
                masked_alleles = df.normalized_allele
                masked_peptides = EncodableSequences.create(peptides)
            elif mask.sum() > 0:
                row_slice = mask
                masked_alleles = df.loc[mask].normalized_allele
                masked_peptides = EncodableSequences.create(
                    peptides.sequences[mask])

            if row_slice is not None:
                # Construct the compact encoding directly, without indexing
                # every supported allele for a one-allele prediction.
                masked_allele_encoding = AlleleEncoding(
                    masked_alleles,
                    {key: allele_to_sequence[key] for key in masked_alleles.unique()})

                if self.optimization_info.get("pan_models_merged"):
                    # Multiple pan-allele models have been merged into one
                    # at the PyTorch level.
                    assert len(self.class1_pan_allele_models) == 1
                    predictions = self.class1_pan_allele_models[0].predict(
                        masked_peptides,
                        allele_encoding=masked_allele_encoding,
                        output_index=None,
                        **model_kwargs)
                    predictions_array[row_slice, :num_pan_models] = predictions
                else:
                    for (i, model) in enumerate(self.class1_pan_allele_models):
                        predictions_array[row_slice, i] = self._predict_pan_member(
                            model, masked_peptides,
                            allele_encoding=masked_allele_encoding,
                            **model_kwargs)

        if self.allele_to_allele_specific_models:
            unsupported_alleles = [
                allele for allele in unique_alleles
                if not self.allele_to_allele_specific_models.get(allele)
            ]
            if unsupported_alleles:
                msg = (
                    "No single-allele models for allele(s): %s.\n"
                    "Supported alleles are: %s" % (
                        " ".join(unsupported_alleles),
                        " ".join(sorted(self.allele_to_allele_specific_models))))
                if throw:
                    raise ValueError(msg)
                logging.warning(msg)

            for allele in unique_alleles:
                models = self.allele_to_allele_specific_models.get(allele, [])
                if (
                        len(unique_alleles) == 1
                        and all_peptides_supported
                        and df.normalized_allele.notnull().all()):
                    mask = None
                else:
                    mask = (
                        (df.normalized_allele == allele) &
                        df.supported_peptide).to_numpy(dtype=bool)

                row_slice = None
                if mask is None or mask.all():
                    peptides_for_allele = peptides
                    row_slice = slice(None, None, None)
                elif mask.sum() > 0:
                    peptides_for_allele = EncodableSequences.create(
                        df.loc[mask].peptide.values)
                    row_slice = mask

                if row_slice is not None:
                    for (i, model) in enumerate(models):
                        predictions_array[
                            row_slice,
                            num_pan_models + i,
                        ] = model.predict(peptides_for_allele, **model_kwargs)

        if callable(centrality_measure):
            centrality_function = centrality_measure
        else:
            centrality_function = CENTRALITY_MEASURES[centrality_measure]

        logs = numpy.log(predictions_array)
        row_has_predictions = (~numpy.isnan(logs)).any(axis=1)
        log_centers = numpy.full(df.shape[0], numpy.nan, dtype="float64")
        if row_has_predictions.any():
            log_centers[row_has_predictions] = centrality_function(
                logs[row_has_predictions]
            )
        df["prediction"] = numpy.exp(log_centers)

        if include_confidence_intervals:
            prediction_low = numpy.full(df.shape[0], numpy.nan, dtype="float64")
            prediction_high = numpy.full(df.shape[0], numpy.nan, dtype="float64")
            if row_has_predictions.any():
                prediction_low[row_has_predictions] = numpy.exp(
                    numpy.nanpercentile(logs[row_has_predictions], 5.0, axis=1)
                )
                prediction_high[row_has_predictions] = numpy.exp(
                    numpy.nanpercentile(logs[row_has_predictions], 95.0, axis=1)
                )
            df["prediction_low"] = prediction_low
            df["prediction_high"] = prediction_high

        if include_individual_model_predictions:
            for i in range(num_pan_models):
                df["model_pan_%d" % i] = predictions_array[:, i]

            for i in range(max_single_allele_models):
                df["model_single_%d" % i] = predictions_array[
                    :, num_pan_models + i
                ]

        if include_percentile_ranks:
            if self.allele_to_percent_rank_transform:
                df["prediction_percentile"] = self.percentile_ranks(
                    df.prediction,
                    alleles=df.normalized_allele.values,
                    throw=throw)
            else:
                warnings.warn("No percentile rank information available.")

        del df["supported_peptide"]
        del df["normalized_allele"]
        return df

    def calibrate_percentile_ranks(
            self,
            peptides=None,
            num_peptides_per_length=int(1e5),
            alleles=None,
            bins=None,
            motif_summary=False,
            summary_top_peptide_fractions=None,
            verbose=False,
            model_kwargs=None,
            *, method=None, max_knots=128):
        """
        Compute the cumulative distribution of ic50 values for a set of alleles
        over a large universe of random peptides, to enable taking quantiles
        of this distribution later.

        Parameters
        ----------
        peptides : sequence of string or EncodableSequences, optional
            Peptides to use
        num_peptides_per_length : int, optional
            If peptides argument is not specified, then num_peptides_per_length
            peptides are randomly sampled from a uniform distribution for each
            supported length
        alleles : sequence of string, optional
            Alleles to perform calibration for. If not specified all supported
            alleles will be calibrated.
        bins : object
            Anything that can be passed to numpy.histogram's "bins" argument
            can be used here, i.e. either an integer or a sequence giving bin
            edges in IC50 space. Explicit bins select histogram calibration
            unless a conflicting method is supplied. With no bins or method,
            the default is compact; method="histogram" with no bins uses
            the historical fixed log-spaced IC50 grid.
        motif_summary : bool
            If True, the length distribution and per-position amino acid
            frequencies are also calculated for the top x fraction of tightest-
            binding peptides, where each value of x is given in the
            summary_top_peptide_fractions list.
        summary_top_peptide_fractions : list of float
            Only used if motif_summary is True
        verbose : boolean
            Whether to print status updates to stdout
        model_kwargs : dict
            Additional low-level Class1NeuralNetwork.predict() kwargs.
        method : {"compact", "histogram"}, optional
            Compact by default; explicit bins select the historical histogram.
        max_knots : {64, 128}, default 128
            Upper bound, not the starting size. Compact starts with 64 and
            permits 128 only when background
            validation demonstrates an improvement beyond the tolerance.

        Returns
        -------
        dict of string -> pandas.DataFrame

        If motif_summary is True, this will have keys  "frequency_matrices" and
        "length_distributions". Otherwise it will be empty.

        """
        if summary_top_peptide_fractions is None:
            summary_top_peptide_fractions = [0.001]
        if model_kwargs is None:
            model_kwargs = {}
        method = calibration_method(method, bins)
        if method == "histogram" and bins is None:
            bins = to_ic50(numpy.linspace(1, 0, 1000))

        if alleles is None:
            alleles = self.supported_alleles

        if peptides is None:
            peptides = []
            lengths = range(
                self.supported_peptide_lengths[0],
                self.supported_peptide_lengths[1] + 1)
            for length in lengths:
                peptides.extend(
                    random_peptides(num_peptides_per_length, length))

        encoded_peptides = EncodableSequences.create(peptides)

        if motif_summary:
            frequency_matrices = []
            length_distributions = []
        else:
            frequency_matrices = None
            length_distributions = None
        # One peptide grouping serves every allele's compact fit.
        group_codes = None
        if method == "compact":
            group_codes = factorize_calibration_groups(encoded_peptides.sequences)
        for allele in alleles:
            start = time.time()
            predictions = self.predict(
                encoded_peptides, allele=allele, model_kwargs=model_kwargs)
            if verbose:
                elapsed = time.time() - start
                print(
                    "Generated %d predictions for allele %s in %0.2f sec: "
                    "%0.2f predictions / sec" % (
                        len(encoded_peptides.sequences),
                        allele,
                        elapsed,
                        len(encoded_peptides.sequences) / elapsed))
            transform = fit_percent_rank_transform(
                predictions, method=method, bins=bins, score_transform="log",
                max_knots=max_knots, group_codes=group_codes)
            canonical_allele = self.canonicalize_allele_name(allele)
            self.allele_to_percent_rank_transform[canonical_allele] = transform

            if frequency_matrices is not None:
                predictions_df = pandas.DataFrame({
                    'peptide': encoded_peptides.sequences,
                    'prediction': predictions
                }).drop_duplicates('peptide').set_index("peptide")
                predictions_df["length"] = predictions_df.index.str.len()
                for (length, sub_df) in predictions_df.groupby("length"):
                    for cutoff_fraction in summary_top_peptide_fractions:
                        selected = sub_df.prediction.nsmallest(
                            max(
                                int(len(sub_df) * cutoff_fraction),
                                1)).index.values
                        matrix = positional_frequency_matrix(selected).reset_index()
                        original_columns = list(matrix.columns)
                        matrix["allele"] = allele
                        matrix["length"] = length
                        matrix["cutoff_fraction"] = cutoff_fraction
                        matrix["cutoff_count"] = len(selected)
                        matrix = matrix[
                            ["allele", "length", "cutoff_fraction", "cutoff_count"]
                            + original_columns
                        ]
                        frequency_matrices.append(matrix)

                # Length distribution
                assert length_distributions is not None
                for cutoff_fraction in summary_top_peptide_fractions:
                    cutoff_count = max(
                        int(len(predictions_df) * cutoff_fraction), 1)
                    length_distribution = predictions_df.prediction.nsmallest(
                        cutoff_count).index.str.len().value_counts()
                    length_distribution.index.name = "length"
                    length_distribution /= length_distribution.sum()
                    length_distribution = length_distribution.to_frame()
                    length_distribution.columns = ["fraction"]
                    length_distribution = length_distribution.reset_index()
                    length_distribution["allele"] = allele
                    length_distribution["cutoff_fraction"] = cutoff_fraction
                    length_distribution["cutoff_count"] = cutoff_count
                    length_distribution = length_distribution[[
                        "allele",
                        "cutoff_fraction",
                        "cutoff_count",
                        "length",
                        "fraction"
                    ]].sort_values(["cutoff_fraction", "length"])
                    length_distributions.append(length_distribution)

        if frequency_matrices is not None:
            frequency_matrices = pandas.concat(
                frequency_matrices, ignore_index=True)

        if length_distributions is not None:
            length_distributions = pandas.concat(
                length_distributions, ignore_index=True)

        if motif_summary:
            return {
                'frequency_matrices': frequency_matrices,
                'length_distributions': length_distributions,
            }
        return {}

    def clear_calibration_fast_cache(self):
        return calibration_sizing.clear_calibration_fast_cache(self)

    def calibrate_percentile_ranks_fast(
            self,
            peptides,
            alleles,
            bins=None,
            motif_summary=False,
            summary_top_peptide_fractions=(0.001,),
            allele_batch_size="auto",
            peptide_batch_size="auto",
            num_workers_per_gpu=1,
            device=None,
            verbose=False,
            *, method=None, max_knots=128):
        """GPU-hoisted calibration for many alleles sharing a peptide set.

        Drop-in replacement for the bulk of ``calibrate_percentile_ranks``
        when calibration is dominated by per-allele Python dispatch (the
        pan-allele full-universe calibration workload, which sweeps
        ~20k alleles across the same peptide set). Two structural changes:

        1. **Precompute peptide-stage activations once per network.** The
           network's locally-connected + peptide-dense + early-batchnorm
           layers are identity across alleles; we forward the calibration
           peptides through that stage exactly once per network and
           cache the output tensor on device.
        2. **Batch ``allele_batch_size`` alleles per forward.** A single
           ``forward_from_peptide_stage`` call replaces
           ``allele_batch_size`` separate ``model.predict`` calls —
           amortizing all the small kernel-launch + Python-dispatch
           overhead that was dominating wall-clock time on the pan-allele
           full-universe calibration. Effective batch size per forward:
           ``allele_batch_size * peptide_batch_size``. Automatic sizes account
           for the current device and resident working set.

        Uses the same geometric-mean ensemble aggregation and percentile
        method as ``calibrate_percentile_ranks``. The batched floating-point
        schedule can change raw predictions slightly and, in turn, adaptive
        knot locations. Saved curves are not guaranteed bit-identical.
        Neural inference remains batched on-device for both methods; histogram
        fitting is also batched on-device, whereas compact fitting operates on
        the final ensemble scores on CPU without repeating neural inference.

        Caching note: this method memoizes the peptide-stage activations on
        the predictor instance across calls.
        That cache is keyed on network identity, not weight content, so do not
        mutate the predictor's network weights in place between calls on the
        same instance without first calling ``clear_calibration_fast_cache()``.

        Only the pan-allele networks contribute to this path. Use
        ``calibrate_percentile_ranks`` for allele-specific ensembles or
        ensembles mixing pan-allele and allele-specific networks. Presentation
        calibration has its own score-based API.

        Parameters
        ----------
        peptides : sequence of string or EncodableSequences
        alleles : sequence of string — already-normalized allele names
            (canonicalization is the caller's responsibility for speed).
        bins : sequence of bin edges in IC50 space (histogram only; default for
            that method is 999 log-spaced IC50 bins). Scalar
            integer ``numpy.histogram`` bin counts are rejected in this fast
            path because they imply data-dependent edges per allele, while
            the batched GPU histogram uses one explicit edge vector for the
            whole allele chunk.
        motif_summary : bool — populate frequency matrices + length
            distributions, same format as ``calibrate_percentile_ranks``.
        summary_top_peptide_fractions : iterable of float — only used
            when ``motif_summary=True``.
        allele_batch_size : int or "auto"
            Alleles per forward pass. The default auto sizes for device capacity.
        peptide_batch_size : int or "auto"
            Peptides per device chunk; auto sized by default.
        num_workers_per_gpu : int, default 1
            Co-resident worker count used for automatic memory budgeting.
        device : str or torch.device, optional
            Uses MHCflurry's configured device when omitted (auto selects
            CUDA, then MPS, then CPU).
        verbose : bool — per-batch timing to stdout.
        method : {"compact", "histogram"}, optional
            Compact by default; explicit bins select the historical histogram.
        max_knots : {64, 128}, default 128
            Validation-selected compact upper bound, not a starting size;
            64 is retained unless 128 improves beyond the tolerance.

        Returns
        -------
        dict (same schema as ``calibrate_percentile_ranks``). Also
        populates ``self.allele_to_percent_rank_transform[allele]`` for
        every allele in ``alleles``.
        """
        import torch

        from .encodable_sequences import EncodableSequences
        from .allele_encoding import AlleleEncoding
        from .regression_target import to_ic50

        if not self.class1_pan_allele_models:
            raise ValueError(
                "calibrate_percentile_ranks_fast is pan-allele-only; "
                "this predictor has no pan-allele models."
            )

        method = calibration_method(method, bins)
        if bins is None:
            bins = to_ic50(numpy.linspace(1, 0, 1000))
        bin_edges_array = numpy.asarray(bins)
        if bin_edges_array.ndim == 0:
            raise ValueError(
                "calibrate_percentile_ranks_fast requires explicit IC50 bin "
                "edges. Scalar integer bins use numpy.histogram's "
                "data-dependent per-allele edges in the legacy path and "
                "cannot be represented by one batched GPU edge vector. Use "
                "bins=to_ic50(numpy.linspace(1, 0, n_bins + 1)) for fixed "
                "log-space IC50 edges."
            )
        if bin_edges_array.ndim != 1 or bin_edges_array.shape[0] < 2:
            raise ValueError(
                "calibrate_percentile_ranks_fast requires a one-dimensional "
                "sequence of at least two IC50 bin edges."
            )

        for name, value in (
                ("peptide_batch_size", peptide_batch_size),
                ("allele_batch_size", allele_batch_size)):
            if value not in (None, "auto"):
                try:
                    normalized = int(value)
                except (TypeError, ValueError):
                    raise ValueError(
                        "%s must be 'auto' or a positive integer, got %r" % (
                            name, value)
                    ) from None
                if normalized < 1:
                    raise ValueError("%s must be at least 1" % name)
                if name == "peptide_batch_size":
                    peptide_batch_size = normalized
                else:
                    allele_batch_size = normalized

        if device is None:
            from .common import get_pytorch_device
            device = get_pytorch_device()
        else:
            device = torch.device(device)

        encoded_peptides = EncodableSequences.create(peptides)
        n_peptides = len(encoded_peptides.sequences)
        if n_peptides == 0:
            raise ValueError("No peptides supplied for calibration")
        alleles = list(alleles)
        if not alleles:
            raise ValueError("No alleles supplied for calibration")

        master = self.master_allele_encoding
        unknown = [a for a in alleles if a not in master.allele_to_index]
        if unknown:
            raise KeyError(
                "calibrate_percentile_ranks_fast: %d allele(s) not in the "
                "predictor's master encoding (first 5: %s)" % (
                    len(unknown), unknown[:5],
                )
            )
        allele_idx_np = numpy.array(
            [master.allele_to_index[a] for a in alleles], dtype=numpy.int64,
        )

        # Per-network prep: ensure allele representations are wired up,
        # move the eager (uncompiled) model to device, cache the
        # peptide-stage output.
        networks = self.class1_pan_allele_models

        # Cross-task cached_stages reuse: when calibrate is sharded into
        # many tasks, each task is a separate ``calibrate_percentile_ranks_fast``
        # call inside the same worker process and re-builds
        # ``cached_stages`` from scratch even though the peptide universe
        # and the predictor are identical. Cache the built tensors on
        # ``calibration_sizing.calibration_fast_cache`` and skip the rebuild whenever
        # the signature matches. ``forward_peptide_stage`` runs once per
        # peptide-batch per network, so for the production workload
        # (~400k peptides × many allele chunks/worker) each saved rebuild
        # is a couple-second-per-task win that compounds.
        #
        # The signature uses a SHA-256 fingerprint of the full peptide
        # list rather than (count, first, last) — the latter would
        # silently reuse a stale cache for two distinct peptide sets that
        # share count/first/last (rare but real, and the failure mode is
        # incorrect percentile calibration with no error). It intentionally
        # omits ``peptide_batch_size``: that size only controls how the
        # cache tensor is filled, not its contents or shape.
        #
        # Cache validity also assumes the predictor's network weights are not
        # mutated in place between calls on the same instance: the key tracks
        # network *identity*, not weight content (see
        # ``calibration_sizing.calibration_stage_cache_signature`` for why a
        # content fingerprint is unreliable here), so a caller that re-fits a
        # network in place must
        # call ``clear_calibration_fast_cache()`` to avoid reusing stale
        # stages. Adding/removing/replacing whole models is already safe (new
        # network objects -> new ids -> cache miss).
        cache = calibration_sizing.calibration_fast_cache(self)
        cache_signature = calibration_sizing.calibration_stage_cache_signature(
            encoded_peptides, networks, device,
        )
        cache_hit = (
            cache.stage_signature == cache_signature
            and cache.cached_stages is not None
        )

        if allele_batch_size in (None, "auto") or peptide_batch_size in (None, "auto"):
            # Resolve once, using the first network as the architecture
            # probe — all ensembles we serve have homogeneous layer
            # sizing, so one probe is sufficient.
            probe_net_obj = networks[0]
            probe_net = probe_net_obj.network(borrow=True)
            probe_net.to(device)
            # Probe the actual peptide feature width so the cache estimate
            # doesn't fall back to the encoding-shape floor.
            probed_peptide_feature_dim = (
                calibration_sizing.probe_peptide_feature_dim(
                    probe_net_obj, encoded_peptides, device,
                )
            )
            sub_networks = getattr(probe_net, "networks", None)
            num_sub_networks_probed = (
                len(sub_networks) if sub_networks is not None else 1
            )
            # Mixed pin/auto: when the user pinned one axis, pass it through so
            # the auto axis is sized against the *actual* pinned value rather
            # than an assumed auto one (which would underestimate peak VRAM).
            pinned_peptide = (
                None if peptide_batch_size in (None, "auto")
                else int(peptide_batch_size))
            pinned_allele = (
                None if allele_batch_size in (None, "auto")
                else int(allele_batch_size))
            auto_peptide, auto_allele = calibration_sizing.auto_size_calibration_batches(
                probe_net, device, n_peptides, len(alleles),
                num_workers_per_gpu=num_workers_per_gpu,
                # If the peptide-stage cache is already resident in this
                # worker, current CUDA free memory has already been reduced
                # by that cache. Counting it again here makes later shards
                # collapse to tiny fallback batches.
                num_cached_networks=0 if cache_hit else len(networks),
                peptide_feature_dim=probed_peptide_feature_dim,
                num_sub_networks=num_sub_networks_probed,
                fixed_peptide_batch=pinned_peptide,
                fixed_allele_batch=pinned_allele,
            )
            if peptide_batch_size in (None, "auto"):
                peptide_batch_size = auto_peptide
            if allele_batch_size in (None, "auto"):
                allele_batch_size = auto_allele
            if verbose:
                print(
                    "calibrate_percentile_ranks_fast auto-sized: "
                    f"peptide_batch={peptide_batch_size}, "
                    f"allele_batch={allele_batch_size} "
                    f"(workers_per_gpu={num_workers_per_gpu}, "
                    f"cached_networks={len(networks)}, "
                    f"sub_networks={num_sub_networks_probed}, "
                    f"probed_peptide_feature_dim="
                    f"{probed_peptide_feature_dim})"
                )
        peptide_batch_size = int(peptide_batch_size)
        allele_batch_size = int(allele_batch_size)

        if cache_hit:
            # Always synchronize allele embeddings on cache hit: predict() calls
            # .compact() and overwrites/NaN-pads allele_embedding rows, and
            # add_allele_from_sequence()/extend_alleles_from_mhcseqs() change
            # master_allele_encoding indices.
            refreshed_stages = []
            for (net_obj, _cached_model, cached_tensor) in cache.cached_stages:
                (_, allele_reps) = net_obj.allele_encoding_to_network_input(
                    AlleleEncoding(alleles=[], borrow_from=master),
                )
                net_obj.set_allele_representations(allele_reps)
                model = net_obj.network(borrow=True)
                model.to(device)
                model.eval()
                refreshed_stages.append((net_obj, model, cached_tensor))
            cached_stages = refreshed_stages
            cache.cached_stages = cached_stages
        else:
            # Drop stale cache before building the new one — releases
            # the previous peptide-stage tensor's VRAM before we
            # allocate the next, which matters when the per-call
            # peptide universe size changes (e.g. a smoke test
            # followed by the production calibrate in the same worker).
            cache.stage_signature = None
            cache.cached_stages = None
            cache.motif_signature = None
            cache.motif_state = None
            cached_stages = []
            for net_obj in networks:
                (_, allele_reps) = net_obj.allele_encoding_to_network_input(
                    AlleleEncoding(alleles=[], borrow_from=master),
                )
                net_obj.set_allele_representations(allele_reps)
                model = net_obj.network(borrow=True)
                model.to(device)
                model.eval()
                peptide_input = net_obj.peptides_to_network_input(encoded_peptides)
                peptide_is_indices = net_obj.uses_peptide_torch_encoding()
                # Pre-size the cache tensor by probing one row's peptide
                # feature width, then write each chunk in-place. The previous
                # append+torch.cat path transiently held both the per-chunk
                # parts and the new contiguous tensor, a 2x VRAM peak that
                # pushed --max-workers-per-gpu auto into OOM territory.
                with torch.no_grad():
                    probe_chunk = peptide_input[:1]
                    probe_keep_int = (
                        peptide_is_indices
                        and probe_chunk.ndim == 2
                        and numpy.issubdtype(probe_chunk.dtype, numpy.integer)
                    )
                    if probe_keep_int:
                        probe_tensor = torch.from_numpy(probe_chunk).to(device)
                    else:
                        probe_tensor = torch.from_numpy(
                            numpy.asarray(probe_chunk, dtype=numpy.float32),
                        ).to(device)
                    probe_peptide_features = model.forward_peptide_stage(
                        probe_tensor,
                    )
                    peptide_feature_dim_cached = int(
                        probe_peptide_features.shape[-1],
                    )
                    stage_dtype = probe_peptide_features.dtype
                cached_tensor = torch.empty(
                    n_peptides, peptide_feature_dim_cached,
                    dtype=stage_dtype, device=device,
                )
                with torch.no_grad():
                    for start in range(0, n_peptides, peptide_batch_size):
                        end = min(start + peptide_batch_size, n_peptides)
                        chunk = peptide_input[start:end]
                        keep_int = (
                            peptide_is_indices
                            and chunk.ndim == 2
                            and numpy.issubdtype(chunk.dtype, numpy.integer)
                        )
                        if keep_int:
                            tensor = torch.from_numpy(chunk).to(device)
                        else:
                            tensor = torch.from_numpy(
                                numpy.asarray(chunk, dtype=numpy.float32),
                            ).to(device)
                        cached_tensor[start:end] = model.forward_peptide_stage(
                            tensor,
                        )
                cached_stages.append((net_obj, model, cached_tensor))
            cache.cached_stages = cached_stages
            cache.stage_signature = cache_signature
            del peptide_input

        log50000 = float(numpy.log(50000.0))
        n_alleles = len(alleles)
        frequency_matrices = [] if motif_summary else None
        length_distributions = [] if motif_summary else None
        # CPU parity tests compare against the legacy per-allele forward.
        # Preserve that matmul order on CPU; GPU keeps the lower-memory
        # factored cartesian path used by the production calibration run.
        exact_cartesian_forward = device.type == "cpu"
        # Bin edges for the on-device batched histogram fit. Materialize
        # once outside the per-chunk loop — same edges across alleles.
        calibration_float_dtype = (
            torch.float32 if device.type == "mps" else torch.float64
        )
        # Only the histogram fit reads these edges; compact mode would upload
        # a thousand unused values to the device on every call.
        bins_tensor = None if method != "histogram" else torch.as_tensor(
            bin_edges_array, dtype=calibration_float_dtype, device=device,
        )

        # Hoist the per-allele dedup + length-bucket + AA-encoding work
        # out of the chunk loop. The peptide universe is identical across
        # alleles so this only needs to run once per calibrate call —
        # and across the many tasks per worker that share the same
        # peptide universe, we reuse the device-resident state via the
        # same signature key as ``cached_stages`` above.
        if motif_summary:
            motif_signature = (cache_signature, "motif")
            if cache.motif_signature == motif_signature:
                motif_state = cache.motif_state
            else:
                motif_state = prepare_motif_summary_state_gpu(
                    encoded_peptides, device,
                )
                cache.motif_state = motif_state
                cache.motif_signature = motif_signature
        else:
            motif_state = None

        # One peptide grouping serves every allele's compact fit in this call.
        group_codes = (factorize_calibration_groups(encoded_peptides.sequences)
                       if method == "compact" else None)
        for abatch_start in range(0, n_alleles, allele_batch_size):
            abatch_end = min(abatch_start + allele_batch_size, n_alleles)
            a_size = abatch_end - abatch_start
            batch_alleles = alleles[abatch_start:abatch_end]
            batch_idx = torch.from_numpy(
                allele_idx_np[abatch_start:abatch_end],
            ).to(device)

            # log-space accumulator across ensemble members:
            # (a_size, n_peptides).
            # Same aggregation scheme as the existing ensemble code:
            # arithmetic mean of per-network log(IC50) = geometric mean
            # of per-network IC50. Use fp64 where supported so the
            # aggregation matches the legacy path bit-for-bit; fall
            # back to fp32 on MPS (which has no fp64) — drift there is
            # ~1e-6 in log-IC50, well below histogram-bin resolution.
            accum_dtype = (
                torch.float32 if device.type == "mps" else torch.float64
            )
            log_ic50_sum = torch.zeros(
                a_size, n_peptides, dtype=accum_dtype, device=device,
            )
            ensemble_member_count = 0

            for (_, model, peptide_features) in cached_stages:
                model_member_count = None
                with torch.no_grad():
                    for start in range(0, n_peptides, peptide_batch_size):
                        end = min(start + peptide_batch_size, n_peptides)
                        p_chunk = peptide_features[start:end]  # (chunk_n, d)
                        network_output = cartesian_network_output(
                            model,
                            p_chunk,
                            batch_idx,
                            exact_forward=exact_cartesian_forward,
                        )
                        (
                            log_ic50_chunk,
                            chunk_member_count,
                        ) = cartesian_output_log_ic50_sum(
                            network_output, model, log50000, accum_dtype,
                        )
                        if model_member_count is None:
                            model_member_count = chunk_member_count
                        elif model_member_count != chunk_member_count:
                            raise ValueError(
                                "cartesian network output member count changed "
                                "within one calibration batch"
                            )
                        log_ic50_sum[:, start:end] += log_ic50_chunk

                if model_member_count is None:
                    raise ValueError("No peptide batches were evaluated")
                ensemble_member_count += model_member_count

            if ensemble_member_count < 1:
                raise ValueError("No ensemble members were evaluated")
            log_mean = log_ic50_sum / float(ensemble_member_count)
            ic50_device = torch.exp(log_mean)  # (a_size, n_peptides) on device
            # Histogram mode keeps its batched device-side fit and historical
            # grid. Compact mode fits small curves from the final ensemble
            # scores, then persists knots rather than histogram CDF arrays.
            if method == "histogram":
                transforms = HistogramPercentRankTransform.fit_batch_torch(ic50_device, bins_tensor)
            else:
                # Keep batched inference on-device; fit small saved curves from
                # the final ensemble scores, without repeating neural inference.
                transforms = [fit_percent_rank_transform(
                    row, method="compact", score_transform="log", max_knots=max_knots,
                    group_codes=group_codes) for row in ic50_device.cpu().numpy()]
            for local_i, allele in enumerate(batch_alleles):
                self.allele_to_percent_rank_transform[allele] = transforms[local_i]
            if motif_summary:
                # All motif-summary work now runs on device — topk +
                # scatter_add for AA frequency matrices, topk + scatter_add
                # bincount for length distributions. Pandas only assembles
                # final per-row schema at chunk-end. This replaces the
                # per-allele DataFrame.drop_duplicates().groupby().nsmallest()
                # block that dominated calibrate wall time after the
                # HistogramPercentRankTransform.fit GPU port.
                chunk_freq, chunk_ld = motif_summary_chunk_gpu(
                    ic50_device,
                    motif_state,
                    summary_top_peptide_fractions,
                    batch_alleles,
                )
                assert frequency_matrices is not None
                assert length_distributions is not None
                frequency_matrices.extend(chunk_freq)
                length_distributions.extend(chunk_ld)
            if verbose:
                print(
                    "calibrate_percentile_ranks_fast: "
                    f"{abatch_end}/{n_alleles} alleles done"
                )

        if motif_summary:
            assert frequency_matrices is not None
            assert length_distributions is not None
            return {
                "frequency_matrices": pandas.concat(
                    frequency_matrices, ignore_index=True,
                ),
                "length_distributions": pandas.concat(
                    length_distributions, ignore_index=True,
                ),
            }
        return {}

    def model_select(
            self,
            score_function,
            alleles=None,
            min_models=1,
            max_models=10000):
        """
        Perform model selection using a user-specified scoring function.

        This works only with allele-specific models, not pan-allele models.

        Model selection is done using a "step up" variable selection procedure,
        in which models are repeatedly added to an ensemble until the score
        stops improving.

        Parameters
        ----------
        score_function : Class1AffinityPredictor -> float function
            Scoring function

        alleles : list of string, optional
            If not specified, model selection is performed for all alleles.

        min_models : int, optional
            Min models to select per allele

        max_models : int, optional
            Max models to select per allele

        Returns
        -------
        Class1AffinityPredictor : predictor containing the selected models
        """
        return model_selection.model_select(
            self,
            Class1AffinityPredictor,
            score_function,
            alleles=alleles,
            min_models=min_models,
            max_models=max_models,
        )
