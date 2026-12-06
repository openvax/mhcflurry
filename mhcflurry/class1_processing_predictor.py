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

from os.path import join, exists, abspath, basename
from os import mkdir, remove

import time
import json
import hashlib
import logging
import collections
import warnings

import numpy
import pandas

from .version import __version__
from .model_provenance import write_info_txt
from .pytorch_sizing import DEFAULT_PREDICT_BATCH_SIZE
from .flanking_encoding import FlankingEncoding
from .downloads import (
    get_default_class1_presentation_models_dir,
    get_default_class1_processing_models_dir,
)
from .class1_processing_neural_network import Class1ProcessingNeuralNetwork
from .common import save_weights, load_weights, NumpyJSONEncoder
from .percentile_calibration import (
    calibration_method, fit_percent_rank_transform,
    load_percent_rank_transforms, save_percent_rank_transforms)


def _remove_owned_checkpoint(models_dir, filename):
    """Delete a retained-checkpoint sidecar written by this predictor.

    Parameters
    ----------
    models_dir : string
        Directory whose contents the predictor owns.
    filename : string or None
        Manifest reference being cleared. Anything that is not a bare filename
        inside ``models_dir`` is left alone, as are already-absent files.
    """
    if not isinstance(filename, str) or not filename:
        return
    if basename(filename) != filename:
        return
    path = join(models_dir, filename)
    if exists(path):
        remove(path)


class Class1ProcessingPredictor(object):
    """
    User-facing interface to antigen processing prediction.

    Delegates to an ensemble of Class1ProcessingNeuralNetwork instances.
    """
    def __init__(
            self,
            models,
            manifest_df=None,
            metadata_dataframes=None,
            provenance_string=None,
            percent_rank_transform=None):
        """
        Instantiate a new Class1ProcessingPredictor

        Users will generally call load() to restore a saved predictor rather
        than using this constructor.

        Parameters
        ----------
        models : list of Class1ProcessingNeuralNetwork
            Neural networks in the ensemble.
        manifest_df : pandas.DataFrame
            Manifest dataframe. If not specified a new one will be created when
            needed.
        metadata_dataframes : dict of string -> pandas.DataFrame
            Arbitrary metadata associated with this predictor
        provenance_string : string, optional
            Optional info string to use in __str__.
        percent_rank_transform : transform, optional
            HistogramPercentRankTransform or CompactPercentRankTransform
            fitted to this ensemble's background score distribution.
            Historical processing predictors may have no calibration.
        """
        self.models = models
        self._manifest_df = manifest_df
        self.metadata_dataframes = (
            dict(metadata_dataframes) if metadata_dataframes else {})
        self.provenance_string = provenance_string
        self.percent_rank_transform = percent_rank_transform

    def calibrate_percentile_ranks(self, scores, bins=None, *, method=None,
                                   max_knots=128, groups=None):
        """Calibrate from explicit background processing scores.

        Parameters
        ----------
        scores : sequence of float
            Independent background scores from the same ensemble and flank
            policy used at prediction time. Evaluation labels are not used.
        bins : int or sequence, optional
            Explicit bins select historical histogram calibration.
        method : {"compact", "histogram"}, optional
            Compact unless explicit bins select histogram. Compact plus bins
            is rejected. Histogram with no bins uses score quantiles.
        max_knots : {64, 128}, default 128
            Upper bound, not a starting size; retain 64 unless 128 improves
            background validation beyond the tolerance. Ignored for histogram.
        groups : sequence, optional
            Reference peptide identities, kept together during validation.
        """
        method = calibration_method(method, bins)
        if method == "histogram" and bins is None:
            finite_scores = numpy.asarray(scores, dtype=float)
            finite_scores = finite_scores[numpy.isfinite(finite_scores)]
            if finite_scores.size == 0:
                raise ValueError("Cannot calibrate percentile ranks on empty/non-finite scores")
            bins = numpy.unique(
                numpy.quantile(finite_scores, numpy.linspace(0, 1, 10001))
            )
            if bins.size < 2:
                raise ValueError("Cannot calibrate a constant score distribution")
            scores = finite_scores
        self.percent_rank_transform = fit_percent_rank_transform(
            scores, method=method, bins=bins, score_transform="logit",
            survival=True, max_knots=max_knots, groups=groups)

    def percentile_ranks(self, processing_scores, throw=True):
        """Return lower-is-stronger percentiles without changing raw scores.

        Parameters
        ----------
        processing_scores : sequence of float
            Raw processing scores, not peptide sequences.
        throw : bool, default True
            Raise when calibration is absent. False warns and returns NaNs.

        Returns
        -------
        numpy.ndarray
            Upper-tail percentiles from 0 to 100. This separate method does
            not add a percentile column to raw prediction dataframes.
        """
        if self.percent_rank_transform is None:
            message = "No processing predictor percentile rank information"
            if throw:
                raise ValueError(message)
            warnings.warn(message)
            return numpy.full(len(processing_scores), numpy.nan)
        return self.percent_rank_transform.transform(processing_scores, survival=True)

    @property
    def sequence_lengths(self):
        """
        Supported maximum sequence lengths.

        Passing a peptide greater than the maximum supported length results
        in an error.

        Passing an N- or C-flank sequence greater than the maximum supported
        length results in some part of it being ignored.

        Returns
        -------
        dict of string -> int

        Keys are "peptide", "n_flank", "c_flank". Values give the maximum
        supported sequence length.
        """
        df = pandas.DataFrame([model.sequence_lengths for model in self.models])
        return {
            "peptide": df.peptide.min(),  # min: anything greater is error
            "n_flank": df.n_flank.max(),  # max: anything greater is ignored
            "c_flank": df.c_flank.max(),
        }

    def add_models(self, models):
        """
        Add models to the ensemble (in-place).

        Parameters
        ----------
        models : list of Class1ProcessingNeuralNetwork

        Returns
        -------
        list of string

        Names of the new models.
        """
        new_model_names = []
        original_manifest = self.manifest_df
        new_manifest_rows = []
        for model in models:
            model_name = self.model_name(len(self.models))
            row = pandas.Series(collections.OrderedDict([
                ("model_name", model_name),
                ("config_json", json.dumps(
                    model.get_config(), cls=NumpyJSONEncoder)),
                ("model", model),
            ])).to_frame().T
            new_manifest_rows.append(row)
            self.models.append(model)
            new_model_names.append(model_name)

        self._manifest_df = pandas.concat(
            [original_manifest] + new_manifest_rows,
            ignore_index=True)

        self.check_consistency()
        return new_model_names


    @property
    def manifest_df(self):
        """
        A pandas.DataFrame describing the models included in this predictor.

        Returns
        -------
        pandas.DataFrame
        """
        if self._manifest_df is None:
            rows = []
            for (i, model) in enumerate(self.models):
                model_config = model.get_config()
                rows.append((
                    self.model_name(i),
                    json.dumps(model_config, cls=NumpyJSONEncoder),
                    model
                ))
            self._manifest_df = pandas.DataFrame(
                rows,
                columns=["model_name", "config_json", "model"])
        return self._manifest_df

    @staticmethod
    def model_name(num):
        """
        Generate a model name

        Returns
        -------
        string

        """
        random_string = hashlib.sha1(
            str(time.time()).encode()).hexdigest()[:16]
        return "CLEAVAGE-CLASSI-%d-%s" % (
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

    def predict(
            self,
            peptides,
            n_flanks=None,
            c_flanks=None,
            throw=True,
            batch_size=DEFAULT_PREDICT_BATCH_SIZE):
        """
        Predict antigen processing.

        Parameters
        ----------
        peptides : list of string
            Peptide sequences
        n_flanks : list of string
            Upstream sequence before each peptide
        c_flanks : list of string
            Downstream sequence after each peptide
        throw : boolean
            If True, a ValueError will be raised in the case of unsupported
            peptides. If False, a warning will be logged and the predictions
            for those peptides will be NaN.
        batch_size : int or "auto"
            Prediction batch size, automatically sized by default.

        Returns
        -------
        numpy.array

        Processing scores. Range is 0-1, higher indicates more favorable
        processing.
        """
        return self.predict_to_dataframe(
            peptides=peptides,
            n_flanks=n_flanks,
            c_flanks=c_flanks,
            throw=throw,
            batch_size=batch_size).score.values

    def predict_to_dataframe(
            self,
            peptides,
            n_flanks=None,
            c_flanks=None,
            throw=True,
            batch_size=DEFAULT_PREDICT_BATCH_SIZE):
        """
        Predict antigen processing.

        See `predict` method for parameter descriptions.

        Returns
        -------
        pandas.DataFrame

        Processing predictions are in the "score" column. Also includes
        peptides and flanking sequences.
        """
        if isinstance(peptides, str):
            raise TypeError("peptides must be a list or array, not a string")

        if n_flanks is None:
            n_flanks = [""] * len(peptides)
        if c_flanks is None:
            c_flanks = [""] * len(peptides)

        sequences = FlankingEncoding(
            peptides=peptides, n_flanks=n_flanks, c_flanks=c_flanks)
        return self.predict_to_dataframe_encoded(
            sequences=sequences, throw=throw, batch_size=batch_size)

    def predict_to_dataframe_encoded(
            self, sequences, throw=True, batch_size=DEFAULT_PREDICT_BATCH_SIZE):
        """
        Predict antigen processing.

        See `predict` method for more information.

        Parameters
        ----------
        sequences : FlankingEncoding
        batch_size : int or "auto"
        throw : boolean

        Returns
        -------
        pandas.DataFrame
        """

        if len(sequences.dataframe) == 0:
            return pandas.DataFrame({
                "peptide": pandas.Series(dtype=object),
                "n_flank": pandas.Series(dtype=object),
                "c_flank": pandas.Series(dtype=object),
                "score": pandas.Series(dtype=float),
            })

        score = self.predict_encoded_tensor(
            sequences=sequences, throw=throw, batch_size=batch_size)
        score_array = score.detach().cpu().numpy().astype("float64", copy=False)

        result_df = pandas.DataFrame({
            "peptide": sequences.dataframe.peptide,
            "n_flank": sequences.dataframe.n_flank,
            "c_flank": sequences.dataframe.c_flank,
            "score": score_array,
        })
        return result_df

    def predict_encoded_tensor(
            self, sequences, throw=True, batch_size=DEFAULT_PREDICT_BATCH_SIZE):
        """
        Predict antigen processing and return a torch tensor.

        Ensemble members consume the tensor cache on ``sequences`` when
        available, so encoded inputs only need to move to each target device
        once per encoding/device combination.
        """
        if not self.models:
            import torch

            return torch.full((len(sequences.dataframe),), numpy.nan)

        score = None
        for network in self.models:
            predictions = network.predict_encoded_tensor(
                sequences, throw=throw, batch_size=batch_size)
            if score is None:
                score = predictions
            else:
                score = score + predictions.to(score.device)
        assert score is not None
        return score / float(len(self.models))

    def check_consistency(self):
        """
        Verify that self.manifest_df is consistent with instance variables.

        Currently only checks for agreement on the total number of models.

        Throws AssertionError if inconsistent.
        """
        assert len(self.manifest_df) == len(self.models), (
            "Manifest seems out of sync with models: %d vs %d entries: \n%s"% (
                len(self.manifest_df),
                len(self.models),
                str(self.manifest_df)))

    def save(self, models_dir, model_names_to_write=None, write_metadata=True,
             write_percent_ranks=True):
        """
        Serialize the predictor to a directory on disk. If the directory does
        not exist it will be created.

        The serialization format consists of a file called "manifest.csv" with
        the configurations of each Class1ProcessingNeuralNetwork, along with
        per-network files giving the model weights.

        Parameters
        ----------
        models_dir : string
            Path to directory. It will be created if it doesn't exist.

        model_names_to_write : list of string, optional
            Only write the weights for the specified models. Useful for
            incremental updates during training: previously saved members of
            this predictor remain in the manifest. In a fresh directory, save
            only the requested members, in the requested order. Such a subset
            has no percentile calibration; calibrate the exported predictor
            separately. Passing an explicit empty
            list writes no model artifacts; this is used by calibration-only
            updates that replace percentile calibration without touching the
            manifest, weights, or retained checkpoints.

        write_metadata : boolean, optional
            Whether to write optional metadata

        write_percent_ranks : boolean, optional
            Whether to write the percentile calibration
        """
        self.check_consistency()

        if model_names_to_write is None:
            # Write all models
            model_names_to_write = self.manifest_df.model_name.values
            write_model_artifacts = True
        else:
            model_names_to_write = list(model_names_to_write)
            write_model_artifacts = len(model_names_to_write) > 0

        names = self.manifest_df.model_name.tolist()
        if len(set(model_names_to_write)) != len(model_names_to_write):
            raise ValueError("Duplicate model names requested for saving")
        unknown = set(model_names_to_write) - set(names)
        if unknown:
            raise ValueError("Unknown model names: %s" % sorted(unknown))

        manifest_path = join(models_dir, "manifest.csv")
        retained = pandas.DataFrame()
        existing_manifest = exists(manifest_path)
        if (write_model_artifacts and existing_manifest
                and set(names) - set(model_names_to_write)):
            previous = pandas.read_csv(manifest_path)
            if "model_name" not in previous or previous.model_name.duplicated().any():
                raise ValueError("Invalid existing processing manifest: %s" % manifest_path)
            retained = previous.loc[
                previous.model_name.isin(set(names) - set(model_names_to_write))
            ].copy()
            # Never publish references to missing old members during an
            # incremental save. Use their on-disk configs, not unsaved changes.
            for row in retained.to_dict("records"):
                paths = [self.weights_path(models_dir, row["model_name"])]
                for policy in ("terminal", "best", "best_ap"):
                    filename = row.get("checkpoint_%s_weights" % policy)
                    if pandas.notna(filename) and filename:
                        if not isinstance(filename, str) or basename(filename) != filename:
                            raise ValueError("Invalid retained processing checkpoint path")
                        paths.append(join(models_dir, filename))
                for path in paths:
                    if not exists(path):
                        raise ValueError("Missing previously saved model artifact: %s" % path)

        if not exists(models_dir):
            mkdir(models_dir)

        index_by_name = dict(zip(names, self.manifest_df.index))
        sub_manifest_df = self.manifest_df.loc[
            [index_by_name[name] for name in model_names_to_write]
        ].copy()

        # Network JSON configs may have changed since the models were added,
        # so we update the JSON configs here also.
        updated_network_config_jsons = []
        for (_, row) in sub_manifest_df.iterrows():
            updated_network_config_jsons.append(
                json.dumps(row.model.get_config(), cls=NumpyJSONEncoder))
            weights_path = self.weights_path(models_dir, row.model_name)
            save_weights(row.model.get_weights(), weights_path)
            logging.info("Wrote: %s", weights_path)
            for policy in ("terminal", "best", "best_ap"):
                column = "checkpoint_%s_weights" % policy
                previous = None
                if column in self.manifest_df.columns:
                    previous = self.manifest_df.at[row.name, column]
                    self.manifest_df.at[row.name, column] = None
                weights = getattr(row.model, "checkpoint_weights", {}).get(policy)
                filename = None
                if weights is not None:
                    filename = "weights_%s.%s.npz" % (row.model_name, policy)
                    save_weights(weights, join(models_dir, filename))
                    if column not in self.manifest_df.columns:
                        self.manifest_df[column] = None
                    if self.manifest_df[column].dtype != object:
                        self.manifest_df[column] = self.manifest_df[column].astype(object)
                    self.manifest_df.at[row.name, column] = filename
                # A dropped policy must not leave its sidecar on disk, where
                # it would reach release tarballs and directory fingerprints.
                if previous != filename:
                    _remove_owned_checkpoint(models_dir, previous)
        sub_manifest_df["config_json"] = updated_network_config_jsons
        self.manifest_df.loc[
            sub_manifest_df.index,
            "config_json"
        ] = updated_network_config_jsons

        subset_export = False
        if write_model_artifacts:
            selected = self.manifest_df.loc[sub_manifest_df.index].drop(columns="model")
            write_manifest_df = pandas.concat([retained, selected], ignore_index=True)
            saved_names = set(write_manifest_df.model_name)
            output_order = ([name for name in names if name in saved_names]
                            if existing_manifest else list(model_names_to_write))
            write_manifest_df = write_manifest_df.set_index(
                "model_name", drop=False).loc[output_order]
            subset_export = saved_names != set(names)
            write_manifest_df.to_csv(manifest_path, index=False)
            logging.info("Wrote: %s", manifest_path)

        if subset_export:
            # A full-ensemble calibration is invalid for an exported subset.
            for filename in ("percent_ranks.csv", "percent_ranks.json"):
                path = join(models_dir, filename)
                if exists(path):
                    remove(path)
        elif write_percent_ranks:
            save_percent_rank_transforms(models_dir, {
                "processing_score": self.percent_rank_transform
            } if self.percent_rank_transform is not None else {})

        if write_metadata:
            write_info_txt(models_dir)

            if self.metadata_dataframes:
                for (name, df) in self.metadata_dataframes.items():
                    metadata_df_path = join(models_dir, "%s.csv.bz2" % name)
                    df.to_csv(metadata_df_path, index=False, compression="bz2")

    @classmethod
    def load(cls, models_dir=None, max_models=None):
        """
        Deserialize a predictor from a directory on disk.

        Parameters
        ----------
        models_dir : string
            Path to directory. If unspecified the default downloaded models are
            used.

        max_models : int, optional
            Maximum number of models to load

        Returns
        -------
        `Class1ProcessingPredictor` instance
        """
        if models_dir is None:
            try:
                models_dir = get_default_class1_processing_models_dir()
            except RuntimeError as e:
                # Fall back to the with-flanks processing predictor embedded in
                # the default presentation bundle when standalone
                # models_class1_processing is absent.
                try:
                    candidate = join(
                        get_default_class1_presentation_models_dir(),
                        "processing_predictor_with_flanks")
                except (RuntimeError, IOError):
                    raise e
                if not exists(join(candidate, "manifest.csv")):
                    raise e
                models_dir = candidate

        manifest_path = join(models_dir, "manifest.csv")
        manifest_df = pandas.read_csv(manifest_path, nrows=max_models)

        models = []
        for row in manifest_df.to_dict("records"):
            weights_filename = cls.weights_path(models_dir, row["model_name"])
            config = json.loads(row["config_json"])
            model = Class1ProcessingNeuralNetwork.from_config(
                config,
                weights=load_weights(abspath(weights_filename)))
            for policy in ("terminal", "best", "best_ap"):
                filename = row.get("checkpoint_%s_weights" % policy)
                if pandas.isna(filename) or not filename:
                    continue
                if not isinstance(filename, str) or basename(filename) != filename:
                    raise ValueError("Invalid retained processing checkpoint path")
                path = join(models_dir, filename)
                if not exists(path):
                    raise ValueError("Missing retained %s processing checkpoint: %s" % (policy, path))
                model.checkpoint_weights[policy] = load_weights(abspath(path))
            models.append(model)

        manifest_df["model"] = models

        logging.info("Loaded %d class1 processing models", len(models))

        provenance_string = None
        try:
            info_path = join(models_dir, "info.txt")
            info = pandas.read_csv(
                info_path, sep="\t", header=None, index_col=0).iloc[
                :, 0
            ].to_dict()
            provenance_string = "generated on %s" % info["trained on"]
        except OSError:
            pass

        result = cls(
            models=models,
            manifest_df=manifest_df,
            provenance_string=provenance_string,
            percent_rank_transform=load_percent_rank_transforms(models_dir).get("processing_score"))
        return result

    def __repr__(self):
        pieces = ["at 0x%0x" % id(self), "[mhcflurry %s]" % __version__]
        if self.provenance_string:
            pieces.append(self.provenance_string)
        return "<Class1ProcessingPredictor %s>" % " ".join(pieces)
