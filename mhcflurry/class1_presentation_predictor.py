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

from os.path import join, exists
from os import mkdir

import os
import collections
import logging
import sys
import warnings
import numpy
import pandas
import tqdm

from .version import __version__
from .common import AlleleKeyResolver, expand_allele_list
from .model_provenance import write_info_txt
from .class1_affinity_predictor import Class1AffinityPredictor
from .class1_processing_predictor import Class1ProcessingPredictor
from .pytorch_sizing import (
    DEFAULT_PREDICT_BATCH_SIZE,
    env_workers_per_gpu,
)
from .encodable_sequences import EncodableSequences
from .regression_target import from_ic50
from .downloads import get_default_class1_presentation_models_dir
from .percentile_calibration import (
    calibration_method, fit_percent_rank_transform,
    load_percent_rank_transforms, save_percent_rank_transforms)


MAX_ALLELES_PER_SAMPLE = 6
PREDICT_BATCH_SIZE = DEFAULT_PREDICT_BATCH_SIZE
PREDICT_CHUNK_SIZE = 100000  # currently used only for cleavage prediction

# Target rows for one cartesian (peptides × alleles) predict() call inside
# the presentation predictor. The predictor chunks the allele axis so that
# each call materializes at most this many rows before the model sees them
# — bounding peak memory regardless of how many alleles a caller supplies.
# 1M peptide×allele rows is ~4 MB per int8 column, comfortable on A100.
_PRESENTATION_PREDICT_TARGET_ROWS = int(
    os.environ.get("MHCFLURRY_PRESENTATION_PREDICT_TARGET_ROWS", "1000000")
)

_PRESENTATION_LOGISTIC_REGRESSION_KWARGS = {
    # Keep newly trained presentation combiners on the published 2.1.x/2.2.x
    # recipe. Shipped models load their saved coefficients and are unaffected.
    "solver": "lbfgs",
}

# Presentation scores are probabilities, but their useful dynamic range depends
# on the class balance used to fit the logistic combiner. Release training with
# many decoys can place most scores far below 0.001. Uniform bins over [0, 1]
# collapse that entire region to one percentile and destroy rank-based metrics.
# Uniform quantiles preserve resolution throughout that compressed range, but
# still merge informative high scores into large ties. Supplement them with
# log-spaced upper-tail probabilities: ranking metrics are particularly
# sensitive to resolution among the strongest predictions.
PRESENTATION_PERCENT_RANK_NUM_BINS = 10000
PRESENTATION_PERCENT_RANK_TAIL_FRACTION = 0.01


def presentation_percent_rank_bins(
        scores, num_bins=PRESENTATION_PERCENT_RANK_NUM_BINS):
    """Return quantile bins with extra resolution in the upper score tail.

    Parameters
    ----------
    scores : sequence of float
        Calibration presentation scores.
    num_bins : int
        Base uniform-quantile bin budget. At most this many additional bins
        refine the top 1% with logarithmically spaced tail probabilities,
        down to one observation's probability mass. Small calibration sets
        and repeated scores can result in fewer bins.

    Returns
    -------
    numpy.ndarray
        Strictly increasing histogram edges spanning the finite scores.
    """
    scores = numpy.asarray(scores, dtype=float)
    scores = scores[numpy.isfinite(scores)]
    if scores.size == 0:
        raise ValueError("Cannot calibrate presentation percentiles without scores")
    if num_bins < 1:
        raise ValueError("num_bins must be at least 1")

    num_bins = int(num_bins)
    quantiles = numpy.linspace(0.0, 1.0, min(num_bins, scores.size) + 1)
    if scores.size > num_bins:
        tail_bins = min(
            num_bins, int(scores.size * PRESENTATION_PERCENT_RANK_TAIL_FRACTION))
        if tail_bins > 1:
            tail_probabilities = numpy.geomspace(
                PRESENTATION_PERCENT_RANK_TAIL_FRACTION,
                1.0 / scores.size,
                tail_bins,
            )
            quantiles = numpy.unique(numpy.concatenate([
                quantiles, 1.0 - tail_probabilities]))
    edges = numpy.quantile(scores, quantiles)
    edges = numpy.unique(edges)
    if edges.size < 2:
        raise ValueError(
            "Cannot calibrate presentation percentiles from a constant score "
            "distribution"
        )
    return edges


class Class1PresentationPredictor(object):
    """
    A logistic regression model over predicted binding affinity (BA) and antigen
    processing (AP) score.

    Instances of this class delegate to Class1AffinityPredictor and
    Class1ProcessingPredictor instances to generate BA and AP predictions.
    These predictions are combined using a logistic regression model to give
    a "presentation score" prediction.

    Most users will call the `load` static method to get an instance of this
    class, then call the `predict` method to generate predictions.
    """
    model_inputs = ["affinity_score", "processing_score"]

    def __init__(
            self,
            affinity_predictor=None,
            processing_predictor_with_flanks=None,
            processing_predictor_without_flanks=None,
            weights_dataframe=None,
            metadata_dataframes=None,
            percent_rank_transform=None,
            provenance_string=None):

        self.affinity_predictor = affinity_predictor
        self.processing_predictor_with_flanks = processing_predictor_with_flanks
        self.processing_predictor_without_flanks = processing_predictor_without_flanks
        self.weights_dataframe = weights_dataframe
        self.metadata_dataframes = (
            dict(metadata_dataframes) if metadata_dataframes else {})
        self._models_cache = {}
        self.percent_rank_transform = percent_rank_transform
        self.provenance_string = provenance_string

    @property
    def supported_alleles(self):
        """
        List of alleles supported by the underlying Class1AffinityPredictor
        """
        assert self.affinity_predictor is not None
        return self.affinity_predictor.supported_alleles

    @property
    def supported_peptide_lengths(self):
        """
        (min, max) of supported peptide lengths, inclusive.
        """
        assert self.affinity_predictor is not None
        return self.affinity_predictor.supported_peptide_lengths

    @property
    def supports_affinity_prediction(self):
        """Is there an affinity predictor associated with this instance?"""
        return self.affinity_predictor is not None

    @property
    def supports_processing_prediction(self):
        """Is there a processing predictor associated with this instance?"""
        return (
            self.processing_predictor_with_flanks is not None or
            self.processing_predictor_without_flanks is not None)

    @property
    def supports_presentation_prediction(self):
        """Can this instance predict presentation?"""
        return (
            self.supports_affinity_prediction and
            self.supports_processing_prediction and
            self.weights_dataframe is not None)

    def predict_sequences_columns(
            self, alleles, use_flanks=True, include_affinity_percentile=True):
        """
        Column names that ``predict_sequences(..., result="all")`` will emit.

        Used so the empty-input fast-path in ``mhcflurry-predict-scan`` can
        seed a DataFrame with the same schema the populated path produces.
        Mirrors the column set assembled in ``predict()`` plus the
        ``sequence_name`` / ``pos`` columns inserted in ``predict_sequences``.
        """
        cols = ["sequence_name", "pos", "peptide"]
        has_alleles = bool(alleles)
        emits_processing = self.supports_processing_prediction
        if emits_processing and use_flanks:
            cols += ["n_flank", "c_flank"]
        cols.append("sample_name")
        if has_alleles:
            cols += ["affinity", "best_allele"]
            if include_affinity_percentile:
                cols.append("affinity_percentile")
        if emits_processing:
            cols.append("processing_score")
        if (has_alleles and emits_processing
                and self.supports_presentation_prediction):
            cols += ["presentation_score", "presentation_percentile"]
        return cols

    def predict_columns(
            self,
            affinity_only=False,
            use_flanking=True,
            include_affinity_percentile=False):
        """
        Column names that ``predict()`` / ``predict_affinity()`` emit when
        called with non-empty inputs.

        Used by ``mhcflurry-predict`` to give empty inputs the same output
        schema as populated ones. Mirrors the columns assembled by
        ``predict_affinity`` and the additional columns layered on by
        ``predict``.
        """
        cols = ["peptide", "peptide_num", "sample_name"]
        cols += ["affinity", "best_allele"]
        if include_affinity_percentile:
            cols.append("affinity_percentile")
        if affinity_only:
            return cols
        emits_processing = self.supports_processing_prediction
        if emits_processing:
            if use_flanking:
                cols += ["n_flank", "c_flank"]
            cols.append("processing_score")
            if self.supports_presentation_prediction:
                cols += ["presentation_score", "presentation_percentile"]
        return cols

    _VALID_AFFINITY_POOLING = ("min", "mean", "max")

    def _expand_sample_alleles(
            self,
            alleles,
            expand_serotypes=False,
            max_serotype_members=None,
            throw=True):
        """Optionally expand class-I serotypes in a sample->alleles dict."""
        if not expand_serotypes:
            return alleles
        resolver_getter = getattr(
            self.affinity_predictor, "_allele_key_resolver", None)
        if callable(resolver_getter):
            resolver = resolver_getter()
        else:
            resolver = AlleleKeyResolver(
                set(getattr(self.affinity_predictor, "supported_alleles", ())))
        return {
            sample_name: expand_allele_list(
                sample_alleles,
                supported_alleles=resolver,
                max_members=max_serotype_members,
                raise_on_error=throw,
            )
            for sample_name, sample_alleles in alleles.items()
        }

    def predict_affinity(
            self,
            peptides,
            alleles,
            sample_names=None,
            include_affinity_percentile=True,
            verbose=1,
            throw=True,
            model_kwargs=None,
            expand_serotypes=False,
            max_serotype_members=None,
            affinity_pooling="min"):
        """
        Predict binding affinities across samples, each with an MHC allele set.

        Two modes are supported: each peptide can be evaluated for binding to
        any of the alleles in any sample (this is what happens when sample_names
        is None), or the i'th peptide can be evaluated for binding the alleles
        of the sample given by the i'th entry in sample_names.

        For example, if we don't specify sample_names, then predictions
        are taken for all combinations of samples and peptides, for a result
        size of num peptides *  num samples:

        >>> predictor = Class1PresentationPredictor.load()
        >>> predictions = predictor.predict_affinity(
        ...    peptides=["SIINFEKL", "PEPTIDE"],
        ...    alleles={
        ...        "sample1": ["A0201", "A0301", "B0702"],
        ...        "sample2": ["A0101", "C0202"],
        ...    },
        ...    verbose=0)
        >>> list(zip(predictions.sample_name, predictions.peptide))
        [('sample1', 'SIINFEKL'), ('sample1', 'PEPTIDE'), ('sample2', 'SIINFEKL'), ('sample2', 'PEPTIDE')]
        >>> bool((predictions.affinity > 0).all())
        True

        In contrast, here we specify sample_names, so peptide is evaluated for
        binding the alleles in the corresponding sample, for a result size equal
        to the number of peptides:

        >>> predictions = predictor.predict_affinity(
        ...    peptides=["SIINFEKL", "PEPTIDE"],
        ...    alleles={
        ...        "sample1": ["A0201", "A0301", "B0702"],
        ...        "sample2": ["A0101", "C0202"],
        ...    },
        ...    sample_names=["sample2", "sample1"],
        ...    verbose=0)
        >>> list(zip(predictions.sample_name, predictions.peptide))
        [('sample2', 'SIINFEKL'), ('sample1', 'PEPTIDE')]
        >>> bool((predictions.affinity > 0).all())
        True

        Parameters
        ----------
        peptides : list of string
            Peptide sequences
        alleles : dict of string -> list of string
            Keys are sample names, values are the MHC alleles for
            that sample
        sample_names : list of string [same length as peptides]
            Sample names corresponding to each peptide. If None, then
            predictions are generated for all sample MHC allele sets across all
            peptides.
        include_affinity_percentile : bool
            Whether to include affinity percentile ranks
        verbose : int
            Set to 0 for quiet.
        throw : bool
            Whether to throw exception (vs. just log a warning) on invalid
            peptides, etc.
        model_kwargs : dict, optional
            Keyword arguments forwarded to ``Class1AffinityPredictor.predict``.
        expand_serotypes : bool, default False
            If True, expand class-I serotype names (e.g. ``HLA-A2``, ``HLA-B7``)
            into their supported member alleles before pooling predictions.
        max_serotype_members : int, optional
            Optional cap on the number of expanded member alleles per serotype
            when ``expand_serotypes=True``.
        affinity_pooling : {"min", "mean", "max"}, default "min"
            How to pool predicted raw IC50 (nM) affinities across alleles in a
            sample. ``"min"`` takes the tightest binder and reports its
            ``best_allele`` and calibrated ``affinity_percentile``. ``"mean"``
            and ``"max"`` pool raw nM across member alleles, set
            ``best_allele`` to ``None``, and leave ``affinity_percentile`` as
            ``NaN`` because single-allele percentile distributions are not
            directly comparable across alleles.

        Returns
        -------
        pandas.DataFrame : predictions
        """
        if affinity_pooling not in self._VALID_AFFINITY_POOLING:
            raise ValueError(
                "Invalid affinity_pooling: %r. Expected one of %s."
                % (affinity_pooling, ", ".join(self._VALID_AFFINITY_POOLING))
            )
        alleles = self._expand_sample_alleles(
            alleles,
            expand_serotypes=expand_serotypes,
            max_serotype_members=max_serotype_members,
            throw=throw,
        )
        if model_kwargs is None:
            model_kwargs = {}
        else:
            model_kwargs = dict(model_kwargs)
        affinity_model_kwargs = {
            "batch_size": PREDICT_BATCH_SIZE,
            "num_workers_per_gpu": env_workers_per_gpu(1),
        }
        affinity_model_kwargs.update(model_kwargs)
        predict_cartesian = getattr(
            self.affinity_predictor,
            "predict_cartesian_pan_allele",
            None,
        )

        df = pandas.DataFrame({
            "peptide": numpy.asarray(peptides),
        })
        df["peptide_num"] = df.index
        if sample_names is None:
            peptides = EncodableSequences.create(peptides)
            all_alleles = sorted(
                {a for lst in alleles.values() for a in lst},
                key=lambda value: str(value),
            )

            if verbose > 0:
                print("Predicting affinities.", file=sys.stderr)

            # Per-allele × per-peptide chunked predict. Track each
            # sample's pooled affinity as chunks return, so peak host memory
            # stays bounded by one cartesian chunk instead of materializing
            # the full ``(n_peps, n_unique_alleles)`` matrix.
            n_peps = len(peptides)
            n_all = len(all_alleles)
            allele_chunk = max(1, _PRESENTATION_PREDICT_TARGET_ROWS // max(n_peps, 1))
            init_value = (
                numpy.inf if affinity_pooling == "min"
                else (-numpy.inf if affinity_pooling == "max" else 0.0)
            )
            best_value_by_sample = {}
            count_by_sample = {}
            best_allele_by_sample = {}
            best_rank_by_sample = {}
            allele_to_sample_ranks = collections.defaultdict(list)
            for sample_name, sample_alleles in alleles.items():
                best_value_by_sample[sample_name] = numpy.full(
                    n_peps, init_value, dtype=numpy.float64,
                )
                if affinity_pooling == "mean":
                    count_by_sample[sample_name] = numpy.zeros(
                        n_peps, dtype=numpy.int64,
                    )
                best_allele_by_sample[sample_name] = numpy.full(
                    n_peps, None, dtype=object,
                )
                best_rank_by_sample[sample_name] = numpy.full(
                    n_peps, numpy.iinfo(numpy.int64).max, dtype=numpy.int64,
                )
                seen_sample_alleles = set()
                for rank, allele in enumerate(sample_alleles):
                    if allele in seen_sample_alleles:
                        continue
                    seen_sample_alleles.add(allele)
                    allele_to_sample_ranks[allele].append((sample_name, rank))

            if n_peps > 0:
                chunk_iter = range(0, n_all, allele_chunk)
                if verbose > 0 and n_all > allele_chunk:
                    chunk_iter = tqdm.tqdm(
                        chunk_iter,
                        total=(n_all + allele_chunk - 1) // allele_chunk,
                    )
                for chunk_start in chunk_iter:
                    chunk_end = min(chunk_start + allele_chunk, n_all)
                    chunk_alleles = all_alleles[chunk_start:chunk_end]
                    chunk_n = chunk_end - chunk_start
                    chunk_matrix = (
                        predict_cartesian(
                            peptides=peptides,
                            alleles=chunk_alleles,
                            model_kwargs=affinity_model_kwargs,
                            throw=throw,
                        )
                        if predict_cartesian is not None
                        else None
                    )
                    if chunk_matrix is None:
                        assert self.affinity_predictor is not None
                        peptides_repeated = EncodableSequences.create(
                            numpy.tile(peptides.sequences, chunk_n)
                        )
                        alleles_repeated = numpy.repeat(
                            numpy.asarray(chunk_alleles), n_peps,
                        )
                        flat_predictions = numpy.asarray(
                            self.affinity_predictor.predict(
                                peptides=peptides_repeated,
                                alleles=alleles_repeated,
                                model_kwargs=affinity_model_kwargs,
                                throw=throw,
                            ),
                            dtype=numpy.float64,
                        )
                        chunk_matrix = flat_predictions.reshape(chunk_n, n_peps).T
                    for j, allele in enumerate(chunk_alleles):
                        sample_ranks = allele_to_sample_ranks.get(allele, ())
                        if not sample_ranks:
                            continue
                        col = chunk_matrix[:, j]
                        valid = ~numpy.isnan(col)
                        if not valid.any():
                            continue
                        for sample_name, rank in sample_ranks:
                            best_value = best_value_by_sample[sample_name]
                            if affinity_pooling == "min":
                                best_rank = best_rank_by_sample[sample_name]
                                better = valid & (
                                    (col < best_value) |
                                    ((col == best_value) & (rank < best_rank))
                                )
                                if better.any():
                                    best_value[better] = col[better]
                                    best_allele_by_sample[sample_name][better] = allele
                                    best_rank[better] = rank
                            elif affinity_pooling == "max":
                                better = valid & (col > best_value)
                                if better.any():
                                    best_value[better] = col[better]
                            else:  # "mean"
                                best_value[valid] += col[valid]
                                count_by_sample[sample_name][valid] += 1

            dfs = []
            for sample_name in alleles:
                new_df = df.copy()
                new_df["sample_name"] = sample_name
                if affinity_pooling == "mean":
                    counts = count_by_sample[sample_name]
                    affinity = numpy.where(
                        counts > 0,
                        best_value_by_sample[sample_name] / numpy.where(counts > 0, counts, 1),
                        numpy.nan,
                    )
                else:
                    affinity = numpy.where(
                        numpy.isfinite(best_value_by_sample[sample_name]),
                        best_value_by_sample[sample_name],
                        numpy.nan,
                    )
                new_df["affinity"] = affinity
                new_df["best_allele"] = best_allele_by_sample[sample_name]
                dfs.append(new_df)

            if dfs:
                result_df = pandas.concat(dfs, ignore_index=True)
            else:
                result_df = pandas.DataFrame(
                    columns=[
                        "peptide",
                        "peptide_num",
                        "sample_name",
                        "affinity",
                        "best_allele",
                    ]
                )
        else:
            df["sample_name"] = numpy.asarray(sample_names)
            df["affinity"] = numpy.nan
            df["best_allele"] = None

            iterator = df.groupby("sample_name")
            if verbose > 0:
                print("Predicting affinities.", file=sys.stderr)
                iterator = tqdm.tqdm(
                    iterator, total=df.sample_name.nunique())

            for (sample, sub_df) in iterator:
                sample_peptides = EncodableSequences.create(sub_df.peptide.values)
                sample_alleles = list(dict.fromkeys(alleles[sample]))
                n_peps = len(sample_peptides)
                n_all = len(sample_alleles)
                init_value = (
                    numpy.inf if affinity_pooling == "min"
                    else (-numpy.inf if affinity_pooling == "max" else 0.0)
                )
                # Per-sample pooled affinity tracking with chunked cartesian
                # predicts. Strict ``<`` on update so the earliest allele in
                # ``sample_alleles`` wins ties (matches legacy ``idxmin``).
                best_value = numpy.full(n_peps, init_value, dtype=numpy.float64)
                counts = (
                    numpy.zeros(n_peps, dtype=numpy.int64)
                    if affinity_pooling == "mean" else None
                )
                best_allele_arr = numpy.full(n_peps, None, dtype=object)
                allele_chunk = max(
                    1, _PRESENTATION_PREDICT_TARGET_ROWS // max(n_peps, 1),
                )
                for chunk_start in range(0, n_all, allele_chunk):
                    chunk_end = min(chunk_start + allele_chunk, n_all)
                    chunk_alleles = sample_alleles[chunk_start:chunk_end]
                    chunk_n = chunk_end - chunk_start
                    chunk_matrix = (
                        predict_cartesian(
                            peptides=sample_peptides,
                            alleles=chunk_alleles,
                            model_kwargs=affinity_model_kwargs,
                            throw=throw,
                        )
                        if predict_cartesian is not None
                        else None
                    )
                    if chunk_matrix is None:
                        assert self.affinity_predictor is not None
                        peptides_repeated = EncodableSequences.create(
                            numpy.tile(sample_peptides.sequences, chunk_n)
                        )
                        alleles_repeated = numpy.repeat(
                            numpy.asarray(chunk_alleles), n_peps,
                        )
                        flat_predictions = numpy.asarray(
                            self.affinity_predictor.predict(
                                peptides=peptides_repeated,
                                alleles=alleles_repeated,
                                model_kwargs=affinity_model_kwargs,
                                throw=throw,
                            ),
                            dtype=numpy.float64,
                        )
                        chunk_matrix = flat_predictions.reshape(chunk_n, n_peps).T
                    for j, allele in enumerate(chunk_alleles):
                        col = chunk_matrix[:, j]
                        valid = ~numpy.isnan(col)
                        if affinity_pooling == "min":
                            better = valid & (col < best_value)
                            if better.any():
                                best_value[better] = col[better]
                                best_allele_arr[better] = allele
                        elif affinity_pooling == "max":
                            better = valid & (col > best_value)
                            if better.any():
                                best_value[better] = col[better]
                        else:  # "mean"
                            assert counts is not None
                            best_value[valid] += col[valid]
                            counts[valid] += 1
                if affinity_pooling == "mean":
                    assert counts is not None
                    affinity_out = numpy.where(
                        counts > 0,
                        best_value / numpy.where(counts > 0, counts, 1),
                        numpy.nan,
                    )
                else:
                    affinity_out = numpy.where(
                        numpy.isfinite(best_value), best_value, numpy.nan,
                    )
                df.loc[sub_df.index, "affinity"] = affinity_out
                df.loc[sub_df.index, "best_allele"] = best_allele_arr

            result_df = df

        if include_affinity_percentile:
            if affinity_pooling == "min":
                assert self.affinity_predictor is not None
                result_df["affinity_percentile"] = (
                    self.affinity_predictor.percentile_ranks(
                        result_df.affinity.values,
                        alleles=result_df.best_allele.values,
                        throw=False))
            else:
                result_df["affinity_percentile"] = numpy.nan

        return result_df

    def predict_processing(
            self,
            peptides,
            n_flanks=None,
            c_flanks=None,
            throw=True,
            verbose=1,
            batch_size=PREDICT_BATCH_SIZE):
        """
        Predict antigen processing scores for individual peptides, optionally
        including flanking sequences for better cleavage prediction.

        Parameters
        ----------
        peptides : list of string
        n_flanks : list of string [same length as peptides]
        c_flanks : list of string [same length as peptides]
        throw : boolean
            Whether to raise exception on unsupported peptides
        verbose : int
        batch_size : int or "auto"

        Returns
        -------
        numpy.array : Antigen processing scores for each peptide
        """

        if (n_flanks is None) != (c_flanks is None):
            raise ValueError("Specify both or neither of n_flanks, c_flanks")

        if n_flanks is None:
            if self.processing_predictor_without_flanks is None:
                raise ValueError("No processing predictor without flanks")
            predictor = self.processing_predictor_without_flanks
            n_flanks = [""] * len(peptides)
            c_flanks = n_flanks
        else:
            if self.processing_predictor_with_flanks is None:
                raise ValueError("No processing predictor with flanks")
            predictor = self.processing_predictor_with_flanks

        if len(peptides) == 0:
            return numpy.array([], dtype=float)

        num_chunks = int(numpy.ceil(float(len(peptides)) / PREDICT_CHUNK_SIZE))
        peptide_chunks = numpy.array_split(numpy.asarray(peptides), num_chunks)
        n_flank_chunks = numpy.array_split(numpy.asarray(n_flanks), num_chunks)
        c_flank_chunks = numpy.array_split(numpy.asarray(c_flanks), num_chunks)

        iterator = zip(peptide_chunks, n_flank_chunks, c_flank_chunks)
        if verbose > 0:
            print("Predicting processing.", file=sys.stderr)
            iterator = tqdm.tqdm(iterator, total=len(peptide_chunks))

        result_chunks = []
        for (peptide_chunk, n_flank_chunk, c_flank_chunk) in iterator:
            result_chunk = predictor.predict(
                peptides=peptide_chunk,
                n_flanks=n_flank_chunk,
                c_flanks=c_flank_chunk,
                throw=throw,
                batch_size=batch_size)
            result_chunks.append(result_chunk)
        return numpy.concatenate(result_chunks)

    def fit(
            self,
            targets,
            peptides,
            sample_names,
            alleles,
            n_flanks=None,
            c_flanks=None,
            verbose=1):
        """
        Fit the presentation score logistic regression model.

        Parameters
        ----------
        targets : list of int/float
            1 indicates hit, 0 indicates decoy
        peptides : list of string [same length as targets]
        sample_names : list of string [same length as targets]
        alleles : dict of string -> list of string
            Keys are sample names, values are the alleles for that sample
        n_flanks : list of string [same length as targets]
        c_flanks : list of string [same length as targets]
        verbose : int
        """

        df = self.predict_affinity(
            peptides=peptides,
            alleles=alleles,
            sample_names=sample_names,
            include_affinity_percentile=False,
            verbose=verbose)

        if (n_flanks is None) != (c_flanks is None):
            raise ValueError("Specify both or neither of n_flanks, c_flanks")

        with_flanks_list = []
        if self.processing_predictor_without_flanks is not None:
            with_flanks_list.append(False)

        if n_flanks is not None and self.processing_predictor_with_flanks is not None:
            with_flanks_list.append(True)

        if not with_flanks_list:
            raise RuntimeError("Can't fit any models")

        processing_scores_by_model = {}
        for with_flanks in with_flanks_list:
            model_name = 'with_flanks' if with_flanks else "without_flanks"
            if verbose > 0:
                print("Predicting processing for variant", model_name, file=sys.stderr)

            processing_scores_by_model[model_name] = self.predict_processing(
                peptides=df.peptide.values,
                n_flanks=n_flanks if with_flanks else None,
                c_flanks=c_flanks if with_flanks else None,
                verbose=verbose)

        self.fit_from_scores(
            targets=targets,
            affinities=df.affinity.values,
            processing_scores_by_model=processing_scores_by_model,
            verbose=verbose)

    def fit_from_scores(
            self,
            targets,
            affinities,
            processing_scores_by_model,
            verbose=1):
        """
        Fit presentation logistic-regression weights from precomputed scores.

        Parameters
        ----------
        targets : list of int/float
            1 indicates hit, 0 indicates decoy.
        affinities : list of float
            Best binding affinity predictions aligned to ``targets``.
        processing_scores_by_model : dict
            Mapping from model name (``"with_flanks"`` or
            ``"without_flanks"``) to processing predictions aligned to
            ``targets``.
        verbose : int
        """
        if not processing_scores_by_model:
            raise RuntimeError("Can't fit any models")

        df = pandas.DataFrame({
            "affinity_score": from_ic50(affinities),
            "target": numpy.asarray(targets),
        })

        if self.weights_dataframe is None:
            self.weights_dataframe = pandas.DataFrame()

        for (model_name, processing_scores) in processing_scores_by_model.items():
            if verbose > 0:
                print("Training variant", model_name)

            df["processing_score"] = numpy.asarray(processing_scores)

            model = self.get_model()
            if verbose > 0:
                print("Fitting LR model.")
                print(
                    "LR input rows=%d columns=%s target_mean=%.6f "
                    "affinity_score_range=(%.6f, %.6f) "
                    "processing_score_range=(%.6f, %.6f)" % (
                        len(df),
                        list(df.columns),
                        float(df.target.mean()),
                        float(df.affinity_score.min()),
                        float(df.affinity_score.max()),
                        float(df.processing_score.min()),
                        float(df.processing_score.max()),
                    )
                )

            with warnings.catch_warnings():
                # scikit-learn <=1.5 passes deprecated ``disp`` / ``iprint``
                # options to SciPy's L-BFGS-B implementation even when its
                # own verbose setting is zero. Preserve the published lbfgs
                # recipe while suppressing only that upstream compatibility
                # warning; fitting inputs and results are unchanged.
                warnings.filterwarnings(
                    "ignore",
                    message=(
                        r"scipy\.optimize: The `disp` and `iprint` options of "
                        r"the L-BFGS-B solver are deprecated.*"
                    ),
                    category=DeprecationWarning,
                )
                model.fit(
                    X=df[self.model_inputs].values,
                    y=df.target.astype(float))

            (intercept,) = model.intercept_.flatten()
            self.weights_dataframe.loc[model_name, "intercept"] = intercept
            for (name, value) in zip(self.model_inputs, numpy.squeeze(model.coef_)):
                self.weights_dataframe.loc[model_name, name] = value
            self._models_cache[model_name] = model

    def get_model(self, name=None):
        """
        Load or instantiate a new logistic regression model. Private helper
        method.

        Parameters
        ----------
        name : string
            If None (the default), an un-fit LR model is returned. Otherwise the
            weights are loaded for the specified model.

        Returns
        -------
        sklearn.linear_model.LogisticRegression
        """
        if name is None or name not in self._models_cache:
            from sklearn.linear_model import LogisticRegression

            model = LogisticRegression(
                **_PRESENTATION_LOGISTIC_REGRESSION_KWARGS)
            if name is not None:
                assert self.weights_dataframe is not None
                row = self.weights_dataframe.loc[name]
                model.intercept_ = row.intercept
                model.coef_ = numpy.expand_dims(
                    row[self.model_inputs].values, axis=0)
                model.classes_ = numpy.array([0, 1])
        else:
            model = self._models_cache[name]
        return model

    def _presentation_scores(self, name, inputs):
        """Apply the saved binary logistic regression without importing sklearn."""
        if name in self._models_cache:
            return self._models_cache[name].predict_proba(inputs.values)[:, 1]

        assert self.weights_dataframe is not None
        row = self.weights_dataframe.loc[name]
        values = inputs.to_numpy(dtype=float)
        if not numpy.isfinite(values).all():
            raise ValueError("Presentation inputs must be finite")
        logits = values @ row[self.model_inputs].to_numpy(dtype=float) + row.intercept
        with numpy.errstate(over="ignore"):
            return 1.0 / (1.0 + numpy.exp(-logits))

    def predict(
            self,
            peptides,
            alleles,
            sample_names=None,
            n_flanks=None,
            c_flanks=None,
            include_affinity_percentile=False,
            verbose=1,
            throw=True,
            affinity_model_kwargs=None,
            processing_batch_size=PREDICT_BATCH_SIZE,
            expand_serotypes=False,
            max_serotype_members=None):
        """
        Predict presentation scores across a set of peptides.

        Presentation scores combine predictions for MHC I binding affinity
        and antigen processing.

        This method returns a pandas.DataFrame giving presentation scores plus
        the binding affinity and processing predictions and other intermediate
        results.

        Example:

        >>> predictor = Class1PresentationPredictor.load()
        >>> predictions = predictor.predict(
        ...    peptides=["SIINFEKL", "PEPTIDE"],
        ...    n_flanks=["NNN", "SNS"],
        ...    c_flanks=["CCC", "CNC"],
        ...    alleles={
        ...        "sample1": ["A0201", "A0301", "B0702"],
        ...        "sample2": ["A0101", "C0202"],
        ...    },
        ...    verbose=0)
        >>> list(zip(predictions.sample_name, predictions.peptide))
        [('sample1', 'SIINFEKL'), ('sample1', 'PEPTIDE'), ('sample2', 'SIINFEKL'), ('sample2', 'PEPTIDE')]
        >>> bool(predictions.presentation_score.between(0, 1).all())
        True

        You can also specify sample_names, in which case peptide is evaluated
        for binding the alleles in the corresponding sample only. See
        `predict_affinity` for examples.

        Parameters
        ----------
        peptides : list of string
            Peptide sequences
        alleles : list of string or dict of string -> list of string
            If you are predicting for a single sample, pass a list of strings
            indicating the sample MHC allele set (at most six alleles in this
            list form). If you are predicting across
            multiple samples, pass a dict where the keys are (arbitrary)
            sample names and the values are the alleles to predict for that
            sample. Set to an empty list or dict to perform processing
            prediction only.
        sample_names : list of string [same length as peptides]
            If you are passing a dict for 'alleles', you can use this
            argument to specify which peptides go with which samples. If it is
            None, then predictions will be performed for each peptide across all
            samples.
        n_flanks : list of string [same length as peptides]
            Upstream sequences before the peptide. Sequences of any length can
            be given and a suffix of the size supported by the model will be
            used.
        c_flanks : list of string [same length as peptides]
            Downstream sequences after the peptide. Sequences of any length can
            be given and a prefix of the size supported by the model will be
            used.
        include_affinity_percentile : bool
            Whether to include affinity percentile ranks
        verbose : int
            Set to 0 for quiet.
        throw : bool
            Whether to throw exception (vs. just log a warning) on invalid
            peptides, etc.
        affinity_model_kwargs : dict, optional
            Keyword arguments forwarded to ``Class1AffinityPredictor.predict``.
        processing_batch_size : int or "auto"
            Batch size for antigen processing neural network prediction.
        expand_serotypes : bool, default False
            If True, expand class-I serotype names (e.g. ``HLA-A2``, ``HLA-B7``)
            into their supported member alleles before taking the tightest
            binder across members.
        max_serotype_members : int, optional
            Optional cap on the number of expanded member alleles per serotype
            when ``expand_serotypes=True``.

        Returns
        -------
        pandas.DataFrame

        Presentation scores and intermediate results.
        """

        if isinstance(peptides, str):
            raise TypeError("peptides must be a list not a string")
        if isinstance(alleles, str):
            raise TypeError("alleles must be a list or dict")

        if not isinstance(alleles, dict):
            # Make alleles into a dict.
            if sample_names is not None:
                raise ValueError(
                    "alleles must be a dict when sample_names is specified")

            alleles = numpy.asarray(alleles)
            if len(alleles) > MAX_ALLELES_PER_SAMPLE:
                raise ValueError(
                    "When alleles is a list, it must have at most %d elements. "
                    "These alleles are taken to be an MHC allele set for an "
                    "individual, and the strongest prediction across alleles "
                    "will be taken for each peptide. Note that this differs "
                    "from Class1AffinityPredictor.predict(), where alleles "
                    "is expected to be the same length as peptides."
                    % MAX_ALLELES_PER_SAMPLE)

            if len(alleles) == 0:
                alleles = {}
            else:
                alleles = {
                    "sample1": alleles,
                }

        if (n_flanks is None) != (c_flanks is None):
            raise ValueError("Specify both or neither of n_flanks, c_flanks")

        if self.supports_processing_prediction:
            processing_scores = self.predict_processing(
                peptides=peptides,
                n_flanks=n_flanks,
                c_flanks=c_flanks,
                throw=throw,
                verbose=verbose,
                batch_size=processing_batch_size)
        else:
            processing_scores = None

        if alleles:
            df = self.predict_affinity(
                peptides=peptides,
                alleles=alleles,
                sample_names=sample_names,  # might be None
                include_affinity_percentile=include_affinity_percentile,
                verbose=verbose,
                throw=throw,
                model_kwargs=affinity_model_kwargs,
                expand_serotypes=expand_serotypes,
                max_serotype_members=max_serotype_members)

            df["affinity_score"] = from_ic50(df.affinity)
        else:
            # Processing prediction only. Keep ``peptide`` first so inserting
            # ``n_flank`` / ``c_flank`` after ``df.columns[0]`` preserves the
            # same ``peptide, n_flank, c_flank`` column order as the affinity
            # path and ``predict_sequences_columns``.
            df = pandas.DataFrame({
                "peptide": peptides,
                "peptide_num": numpy.arange(len(peptides)),
            })
            df["sample_name"] = "sample1"

        if processing_scores is not None:
            df["processing_score"] = df.peptide_num.map(
                pandas.Series(processing_scores))
            if n_flanks is not None:
                flank_df = pandas.DataFrame({
                    "n_flank": df.peptide_num.map(
                        pandas.Series(numpy.asarray(n_flanks, dtype=object))
                    ),
                    "c_flank": df.peptide_num.map(
                        pandas.Series(numpy.asarray(c_flanks, dtype=object))
                    ),
                })
                leading_columns = [df.columns[0]]
                df = pandas.concat(
                    [df[leading_columns], flank_df, df.drop(columns=leading_columns)],
                    axis=1,
                )

        predict_presentation = (
                "affinity_score" in df.columns and
                "processing_score" in df.columns and
                self.supports_presentation_prediction)
        if predict_presentation:
            if len(df) > 0:
                model_name = 'with_flanks' if n_flanks is not None else \
                    "without_flanks"
                input_matrix = df[self.model_inputs]
                null_mask = input_matrix.isnull().any(axis=1)
                if null_mask.any():
                    input_matrix = input_matrix.fillna(0.0)
                df["presentation_score"] = self._presentation_scores(model_name, input_matrix)
                if null_mask.any():
                    df.loc[null_mask, "presentation_score"] = numpy.nan
                df["presentation_percentile"] = self.percentile_ranks(
                    df["presentation_score"], throw=False)
            else:
                df["presentation_score"] = []
                df["presentation_percentile"] = []
            del df["affinity_score"]
        return df

    def resolve_comparison_quantity(
            self, alleles, comparison_quantity=None,
            include_affinity_percentile=True):
        """
        Resolve the column used to rank scan predictions.

        This is the single source of truth for the ``comparison_quantity``
        defaulting and validation used by :meth:`predict_sequences`. It is
        also called by the predict-scan CLI's parallel path so that chunked
        execution ranks on exactly the same column the serial path would pick
        (which depends on the predictor's *capabilities*, not on which columns
        happen to be present in a given result).

        Parameters
        ----------
        alleles
            The ``alleles`` argument as passed to :meth:`predict_sequences`
            (string, list, or dict). Only its length / emptiness is used here.
        comparison_quantity : string or None
            If None, a default is chosen: ``presentation_score`` when alleles
            are given and presentation is supported, else ``affinity`` when
            alleles are given, else ``processing_score``.
        include_affinity_percentile : bool, default True
            Whether ``affinity_percentile`` will be present in predictions.

        Returns
        -------
        string
            The resolved (and validated) comparison quantity.
        """
        if comparison_quantity is None:
            if len(alleles) > 0:
                if self.supports_presentation_prediction:
                    comparison_quantity = "presentation_score"
                else:
                    comparison_quantity = "affinity"
            else:
                comparison_quantity = "processing_score"

        if comparison_quantity == "presentation_score":
            if not self.supports_presentation_prediction:
                raise ValueError(
                    "Presentation prediction not supported by this predictor")
            if len(alleles) == 0:
                raise ValueError(
                    "comparison_quantity='presentation_score' requires alleles")
        elif comparison_quantity == "processing_score":
            if not self.supports_processing_prediction:
                raise ValueError(
                    "Processing prediction not supported by this predictor")
        elif comparison_quantity in ("affinity", "affinity_percentile"):
            if not self.supports_affinity_prediction:
                raise ValueError(
                    "Affinity prediction not supported by this predictor")
            if len(alleles) == 0:
                raise ValueError(
                    "comparison_quantity=%r requires alleles"
                    % (comparison_quantity,))
            if (
                    comparison_quantity == "affinity_percentile"
                    and not include_affinity_percentile):
                raise ValueError(
                    "comparison_quantity='affinity_percentile' requires "
                    "include_affinity_percentile=True")
        else:
            raise ValueError(
                "Unknown comparison quantity: %s" % comparison_quantity)

        return comparison_quantity

    @staticmethod
    def sort_predictions(result_df, comparison_quantity):
        """
        Globally sort scan predictions by ``comparison_quantity``.

        Score columns (those ending in ``"score"``) sort descending (stronger
        binders first); ``affinity`` / ``affinity_percentile`` sort ascending
        (lower is stronger). ``peptide`` is the secondary key. Rows tied on
        both keys retain their input order. The scan CLI preserves serial
        input order when combining parallel chunks before this sort.

        Returns a new DataFrame; the index is not reset.
        """
        comparison_is_score = comparison_quantity.endswith("score")
        return result_df.sort_values(
            [comparison_quantity, "peptide"],
            ascending=[not comparison_is_score, True],
            kind="stable")

    def predict_sequences(
            self,
            sequences,
            alleles,
            result="best",
            comparison_quantity=None,
            filter_value=None,
            peptide_lengths=(8, 9, 10, 11),
            use_flanks=True,
            include_affinity_percentile=True,
            verbose=1,
            throw=True,
            affinity_model_kwargs=None,
            processing_batch_size=PREDICT_BATCH_SIZE,
            expand_serotypes=False,
            max_serotype_members=None):
        """
        Predict presentation across protein sequences.

        Example:

        >>> predictor = Class1PresentationPredictor.load()
        >>> predictions = predictor.predict_sequences(
        ...    sequences={
        ...        'protein1': "MDSKGSSQKGSRLLLLLVVSNLL",
        ...        'protein2': "SSLPTPEDKEQAQQTHH",
        ...    },
        ...    alleles={
        ...        "sample1": ["A0201", "A0301", "B0702"],
        ...        "sample2": ["A0101", "C0202"],
        ...    },
        ...    result="filtered",
        ...    comparison_quantity="affinity",
        ...    filter_value=500,
        ...    verbose=0)
        >>> bool((predictions.affinity <= 500).all())
        True
        >>> {"sequence_name", "pos", "peptide", "affinity"}.issubset(predictions.columns)
        True

        Parameters
        ----------
        sequences : str, list of string, or string -> string dict
            Protein sequences. If a dict is given, the keys are arbitrary (
            e.g. protein names), and the values are the amino acid sequences.
        alleles : list of string, list of list of string, or dict of string -> list of string
            MHC I alleles. Can be: (1) a string (a single allele), (2) a list of
            strings (a single MHC allele set), (3) a list of list of strings
            (multiple MHC allele sets, where the number of sets must equal
            the number of sequences), or (4) a dict giving multiple MHC allele sets,
            which will each be run over the sequences.
        result : string, default "best"
            Specify 'best' to return the strongest peptide for each sequence
            and sample,
            'all' to return predictions for all peptides, or 'filtered' to
            return predictions where the comparison_quantity is stronger
            or equal to filter_value (<= for affinity/percentile, >= for scores).
        comparison_quantity : string, optional
            One of "presentation_score", "processing_score", "affinity", or
            "affinity_percentile". Prediction to use to rank (if result is
            "best") or filter (if result is "filtered") results. With MHC
            alleles, defaults to presentation when supported, else affinity;
            without MHC alleles, defaults to processing.
        filter_value : float
            Threshold value to use, only relevant when result is "filtered".
            Affinity and affinity-percentile values at or below the threshold
            are retained; presentation and processing scores at or above it
            are retained. Required when result is "filtered".
        peptide_lengths : sequence of int, default (8, 9, 10, 11)
            Peptide lengths to scan.
        use_flanks : bool, default True
            Whether to include flanking sequences when running the AP predictor
            (for better cleavage prediction).
        include_affinity_percentile : bool
            Whether to include affinity percentile ranks in output.
        verbose : int
            Set to 0 for quiet mode.
        throw : boolean
            Whether to throw exceptions (vs. log warnings) on invalid inputs.
        affinity_model_kwargs : dict, optional
            Keyword arguments forwarded to ``Class1AffinityPredictor.predict``.
        processing_batch_size : int or "auto"
            Batch size for antigen processing neural network prediction.
        expand_serotypes : bool, default False
            If True, expand class-I serotype names (e.g. ``HLA-A2``, ``HLA-B7``)
            into their supported member alleles before taking the tightest
            binder across members.
        max_serotype_members : int, optional
            Optional cap on the number of expanded member alleles per serotype
            when ``expand_serotypes=True``.

        Returns
        -------
        pandas.DataFrame
            Includes sequence_name, zero-based pos, peptide and sample_name.
            Available predictor components determine affinity, best_allele,
            processing_score and presentation_score columns. Flank columns
            and percentile columns depend on inputs, options and calibration.
        """
        if len(alleles) == 0:
            alleles = {}

        if len(alleles) > 0 and not self.supports_affinity_prediction:
            raise ValueError(
                "Affinity prediction not supported by this predictor")

        comparison_quantity = self.resolve_comparison_quantity(
            alleles,
            comparison_quantity,
            include_affinity_percentile=include_affinity_percentile,
        )

        processing_predictor = self.processing_predictor_with_flanks
        if not use_flanks or processing_predictor is None:
            processing_predictor = self.processing_predictor_without_flanks
            if self.processing_predictor_with_flanks is None:
                use_flanks = False

        if processing_predictor is not None:
            supported_sequence_lengths = processing_predictor.sequence_lengths
            n_flank_length = supported_sequence_lengths["n_flank"]
            c_flank_length = supported_sequence_lengths["c_flank"]
        else:
            n_flank_length = 0
            c_flank_length = 0

        sequence_names = []
        n_flanks = [] if use_flanks else None
        c_flanks = [] if use_flanks else None
        peptides = []

        if isinstance(sequences, str):
            sequences = [sequences]

        if not isinstance(sequences, dict):
            sequences = collections.OrderedDict(
                ("sequence_%04d" % (i + 1), sequence)
                for (i, sequence) in enumerate(sequences))

        cross_product = True
        if isinstance(alleles, str):
            # Case (1) - alleles is a string
            alleles = [alleles]

        if isinstance(alleles, dict):
            if any([isinstance(v, str) for v in alleles.values()]):
                raise ValueError(
                    "The values in the alleles dict must be lists, not strings")
        else:
            if all(isinstance(a, str) for a in alleles):
                # Case (2) - a simple list of alleles
                alleles = {
                    'sample1': alleles
                }
            else:
                # Case (3) - a list of lists
                alleles = collections.OrderedDict(
                    ("genotype_%04d" % (i + 1), genotype)
                    for (i, genotype) in enumerate(alleles))
                cross_product = False

                if len(alleles) != len(sequences):
                    raise ValueError(
                        "When passing a list of lists for the alleles argument "
                        "the length of the list (%d) must match the length of "
                        "the sequences being predicted (%d)" % (
                            len(alleles), len(sequences)))

        if not isinstance(alleles, dict):
            raise ValueError("Invalid type for alleles: ", type(alleles))

        sample_names = None if cross_product else []
        genotype_names = list(alleles)
        position_in_sequence = []
        for (i, (name, sequence)) in enumerate(sequences.items()):
            genotype_name = None if cross_product else genotype_names[i]

            if not isinstance(sequence, str):
                raise ValueError("Expected string, not %s (%s)" % (
                    sequence, type(sequence)))
            for peptide_start in range(len(sequence) - min(peptide_lengths) + 1):
                n_flank_start = max(0, peptide_start - n_flank_length)
                for peptide_length in peptide_lengths:
                    peptide = sequence[
                        peptide_start: peptide_start + peptide_length
                    ]
                    if len(peptide) != peptide_length:
                        continue
                    c_flank_end = (
                        peptide_start + peptide_length + c_flank_length)
                    sequence_names.append(name)
                    position_in_sequence.append(peptide_start)
                    if sample_names is not None:
                        sample_names.append(genotype_name)
                    peptides.append(peptide)
                    if n_flanks is not None and c_flanks is not None:
                        n_flanks.append(
                            sequence[n_flank_start : peptide_start])
                        c_flanks.append(
                            sequence[peptide_start + peptide_length : c_flank_end])

        result_df = self.predict(
            peptides=peptides,
            alleles=alleles,
            n_flanks=n_flanks,
            c_flanks=c_flanks,
            sample_names=sample_names,
            include_affinity_percentile=include_affinity_percentile,
            verbose=verbose,
            throw=throw,
            affinity_model_kwargs=affinity_model_kwargs,
            processing_batch_size=processing_batch_size,
            expand_serotypes=expand_serotypes,
            max_serotype_members=max_serotype_members)

        sequence_metadata = pandas.DataFrame({
            "sequence_name": result_df.peptide_num.map(
                pandas.Series(sequence_names)
            ),
            "pos": result_df.peptide_num.map(
                pandas.Series(position_in_sequence)
            ),
        })
        result_df = pandas.concat(
            [sequence_metadata, result_df.drop(columns=["peptide_num"])],
            axis=1,
        )

        comparison_is_score = comparison_quantity.endswith("score")

        result_df = self.sort_predictions(result_df, comparison_quantity)

        if result == "best":
            result_df = result_df.drop_duplicates(
                ["sequence_name", "sample_name"], keep="first"
            ).sort_values("sequence_name")
        elif result == "filtered":
            if comparison_is_score:
                result_df = result_df.loc[
                    result_df[comparison_quantity] >= filter_value
                ]
            else:
                result_df = result_df.loc[
                    result_df[comparison_quantity] <= filter_value
                ]
        elif result == "all":
            pass
        else:
            raise ValueError(
                "Unknown result: %s. Valid choices are: best, filtered, all"
                % result)

        result_df = result_df.reset_index(drop=True)
        result_df = result_df.copy()

        return result_df

    def save(
            self,
            models_dir,
            write_affinity_predictor=True,
            write_processing_predictor=True,
            write_weights=True,
            write_percent_ranks=True,
            write_info=True,
            write_metadata=True):
        """
        Save the predictor to a directory on disk. If the directory does
        not exist it will be created.

        The wrapped Class1AffinityPredictor and Class1ProcessingPredictor
        instances are included in the saved data.

        Parameters
        ----------
        models_dir : string
            Path to directory. It will be created if it doesn't exist.
        write_affinity_predictor : bool, default True
            Save the embedded affinity ensemble.
        write_processing_predictor : bool, default True
            Save the available embedded processing ensembles.
        write_weights : bool, default True
            Save fitted logistic-regression coefficients; requires a fitted model.
        write_percent_ranks : bool, default True
            Replace the presentation calibration with its current state.
        write_info : bool, default True
            Write save-time package, host and release-provenance metadata.
        write_metadata : bool, default True
            Write dataframes in metadata_dataframes.
        """
        if write_weights and self.weights_dataframe is None:
            raise RuntimeError("Can't save before fitting")

        if not exists(models_dir):
            mkdir(models_dir)

        # Save underlying predictors
        if write_affinity_predictor:
            assert self.affinity_predictor is not None
            self.affinity_predictor.save(join(models_dir, "affinity_predictor"))
        if write_processing_predictor:
            if self.processing_predictor_with_flanks is not None:
                self.processing_predictor_with_flanks.save(
                    join(models_dir, "processing_predictor_with_flanks"))
            if self.processing_predictor_without_flanks is not None:
                self.processing_predictor_without_flanks.save(
                    join(models_dir, "processing_predictor_without_flanks"))

        if write_weights:
            # Save model coefficients.
            assert self.weights_dataframe is not None
            self.weights_dataframe.to_csv(join(models_dir, "weights.csv"))

        if write_percent_ranks:
            save_percent_rank_transforms(models_dir, {
                "presentation_score": self.percent_rank_transform
            } if self.percent_rank_transform is not None else {})

        if write_info:
            write_info_txt(models_dir)

        if write_metadata:
            if self.metadata_dataframes:
                for (name, df) in self.metadata_dataframes.items():
                    metadata_df_path = join(models_dir, "%s.csv.bz2" % name)
                    df.to_csv(metadata_df_path, index=False, compression="bz2")


    @classmethod
    def load(cls, models_dir=None, max_models=None, stream_models=False):
        """
        Deserialize a predictor from a directory on disk.

        This will also load the wrapped Class1AffinityPredictor and
        Class1ProcessingPredictor instances.

        Parameters
        ----------
        models_dir : string
            Path to directory. If unspecified the default downloaded models are
            used.

        max_models : int, optional
            Maximum number of affinity and processing (counted separately)
            models to load

        stream_models : bool, default False
            Stream the unmerged pan-allele affinity networks one at a time.
            Processing models are unaffected. See Class1AffinityPredictor.load.

        Returns
        -------
        `Class1PresentationPredictor` instance
        """
        if models_dir is None:
            models_dir = get_default_class1_presentation_models_dir()

        affinity_predictor = Class1AffinityPredictor.load(
            join(models_dir, "affinity_predictor"), max_models=max_models,
            stream_models=stream_models)

        processing_predictor_with_flanks = None
        if exists(join(models_dir, "processing_predictor_with_flanks")):
            processing_predictor_with_flanks = Class1ProcessingPredictor.load(
                join(models_dir, "processing_predictor_with_flanks"),
                max_models=max_models)
        else:
            logging.warning(
                "Presentation predictor is missing processing predictor: %s",
                join(models_dir, "processing_predictor_with_flanks"))

        processing_predictor_without_flanks = None
        if exists(join(models_dir, "processing_predictor_without_flanks")):
            processing_predictor_without_flanks = Class1ProcessingPredictor.load(
                join(models_dir, "processing_predictor_without_flanks"),
                max_models=max_models)
        else:
            logging.warning(
                "Presentation predictor is missing processing predictor: %s",
                join(models_dir, "processing_predictor_without_flanks"))

        weights_dataframe = pandas.read_csv(
            join(models_dir, "weights.csv"),
            index_col=0)

        # Load percent ranks if available
        percent_rank_transform = load_percent_rank_transforms(models_dir).get("presentation_score")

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
            affinity_predictor=affinity_predictor,
            processing_predictor_with_flanks=processing_predictor_with_flanks,
            processing_predictor_without_flanks=processing_predictor_without_flanks,
            weights_dataframe=weights_dataframe,
            percent_rank_transform=percent_rank_transform,
            provenance_string=provenance_string)
        return result

    def __repr__(self):
        pieces = ["at 0x%0x" % id(self), "[mhcflurry %s]" % __version__]
        if self.provenance_string:
            pieces.append(self.provenance_string)
        return "<Class1PresentationPredictor %s>" % " ".join(pieces)

    def percentile_ranks(self, presentation_scores, throw=True):
        """
        Return percentile ranks for the given presentation scores.

        Parameters
        ----------
        presentation_scores : sequence of float
            Raw presentation scores, not peptide sequences.
        throw : bool, default True
            Raise when calibration is absent. False warns and returns NaNs.

        Returns
        -------
        numpy.array of float
            Upper-tail percentiles from 0 to 100; lower means stronger.
        """

        if self.percent_rank_transform is None:
            msg = "No presentation predictor percentile rank information"
            if throw:
                raise ValueError(msg)
            warnings.warn(msg)
            return numpy.ones(len(presentation_scores)) * numpy.nan

        return self.percent_rank_transform.transform(presentation_scores, survival=True)

    def calibrate_percentile_ranks(self, scores, bins=None, *, method=None,
                                   max_knots=128, groups=None):
        """
        Compute the cumulative distribution of scores, to enable taking
        quantiles of this distribution later.

        Parameters
        ----------
        scores : sequence of float
            Presentation prediction scores
        bins : object
            Anything that can be passed to numpy.histogram's "bins" argument
            can be used here, i.e. either an integer or a sequence giving bin
            edges. Explicit bins select the historical histogram method.
        method : {"compact", "histogram"}, optional
            Defaults to compact unless bins are specified. Loading a saved
            predictor never recalibrates it.
        max_knots : {64, 128}, default 128
            Upper bound, not a starting size. Compact starts with 64; 128
            requires a background-validation improvement beyond the tolerance.
            Ignored for histogram calibration.
        groups : sequence, optional
            Background peptide identities to keep together during validation.
        """
        method = calibration_method(method, bins)
        if method == "histogram" and bins is None:
            bins = presentation_percent_rank_bins(scores)

        self.percent_rank_transform = fit_percent_rank_transform(
            scores, method=method, bins=bins, score_transform="logit",
            survival=True, max_knots=max_knots, groups=groups)
