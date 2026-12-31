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

import logging
import math

import numpy
import pandas

from . import amino_acid
from .encodable_sequences import EncodableSequences
from .hyperparameters import HyperparameterDefaults
from .common import amino_acid_distribution, random_peptides


class RandomNegativePeptides(object):
    """
    Generate random negative (peptide, allele) pairs. These are used during
    model training, where they are resampled at each epoch.
    """

    hyperparameter_defaults = HyperparameterDefaults(
        random_negative_rate=0.0,
        random_negative_constant=0,
        random_negative_match_distribution=True,
        random_negative_distribution_smoothing=0.0,
        random_negative_method="recommended",
        random_negative_binder_threshold=None,
        random_negative_lengths=[8,9,10,11,12,13,14,15])
    """
    Hyperperameters for random negative peptides.

    Number of random negatives will be:
        random_negative_rate * (num measurements) + random_negative_constant

    where the exact meaning of (num measurements) depends on the particular
    random_negative_method in use.

    If random_negative_match_distribution is True, then the amino acid
    frequencies of the training data peptides are used to generate the
    random peptides.

    Valid values for random_negative_method are:
        "by_length": used for allele-specific prediction. See description in
            `RandomNegativePeptides.plan_by_length` method.
        "by_allele": used for pan-allele prediction. See
            `RandomNegativePeptides.plan_by_allele` method.
        "by_allele_equalize_nonbinders": used for pan-allele prediction. See
            `RandomNegativePeptides.plan_by_allele_equalize_nonbinders` method.
        "recommended": the default. Use by_length if the predictor is allele-
            specific and by_allele if it's pan-allele.

    """

    def __init__(self, **hyperparameters):
        self.hyperparameters = self.hyperparameter_defaults.with_defaults(
            hyperparameters)
        self.plan_df = None
        self.aa_distribution = None

    def plan(self, peptides, affinities, alleles=None, inequalities=None):
        """
        Calculate the number of random negatives for each allele and peptide
        length. Call this once after instantiating the object.

        Parameters
        ----------
        peptides : list of string
        affinities : list of float
        alleles : list of string, optional
        inequalities : list of string (">", "<", or "="), optional

        Returns
        -------
        pandas.DataFrame indicating number of random negatives for each length
        and allele.
        """
        numpy.testing.assert_equal(len(peptides), len(affinities))
        if alleles is not None:
            numpy.testing.assert_equal(len(peptides), len(alleles))
        if inequalities is not None:
            numpy.testing.assert_equal(len(peptides), len(inequalities))

        peptides = pandas.Series(peptides, copy=False)
        peptide_lengths = peptides.str.len()

        if self.hyperparameters['random_negative_match_distribution']:
            distribution = amino_acid_distribution(
                peptides.values,
                smoothing=self.hyperparameters[
                    'random_negative_distribution_smoothing'
                ])
            # Random negatives are decoys over the common amino acids. Drop X
            # and any residue absent from the canonical amino-acid index
            # (e.g. B/Z/U) -- treat both as the X/unknown index -- then
            # renormalize so the host sampler (random_peptides over this
            # distribution) and the device sampler agree. The device sampler
            # (aa_distribution_to_index_weights) indexes AMINO_ACID_INDEX and
            # would KeyError on an unsupported letter, so it must never reach
            # here. Defaulting get() to X_INDEX is load-bearing: a bare
            # get(letter) returns None for an unsupported residue, and
            # None != X_INDEX keeps it, which would let the host path emit it
            # while the device path raises before the first epoch.
            keep = [
                letter for letter in distribution.index
                if amino_acid.AMINO_ACID_INDEX.get(letter, amino_acid.X_INDEX)
                != amino_acid.X_INDEX
            ]
            distribution = distribution.loc[keep]
            total = distribution.sum()
            if total <= 0:
                # Only reachable if every residue in every training peptide is
                # X (or otherwise maps to the unknown index) — there are no
                # common amino acids left to sample random negatives from.
                raise ValueError(
                    "Cannot match random-negative amino acid distribution: "
                    "the training peptides contain no common amino acids "
                    "(every residue mapped to X after dropping the unknown "
                    "index).")
            self.aa_distribution = distribution / total
            logging.info(
                "Using amino acid distribution for random negative:\n%s" % (
                    str(self.aa_distribution.to_dict())))

        df_all = pandas.DataFrame({
            'length': peptide_lengths,
            'affinity': affinities,
        })
        df_all["allele"] = "" if alleles is None else alleles
        df_all["inequality"] = "=" if inequalities is None else inequalities

        df_binders = None
        df_nonbinders = None
        if self.hyperparameters['random_negative_binder_threshold']:
            df_nonbinders = df_all.loc[
                (df_all.inequality != "<") &
                (df_all.affinity > self.hyperparameters[
                    'random_negative_binder_threshold'
                ])
            ]
            df_binders = df_all.loc[
                (df_all.inequality != ">") &
                (df_all.affinity <= self.hyperparameters[
                    'random_negative_binder_threshold'
                ])
            ]

        method = self.hyperparameters['random_negative_method']
        if method == 'recommended':
            # by_length for allele-specific prediction and by_allele for pan.
            method = (
                "by_length"
                if alleles is None else
                "by_allele")

        function = {
            'by_length': self.plan_by_length,
            'by_allele': self.plan_by_allele,
            'by_allele_equalize_nonbinders':
                self.plan_by_allele_equalize_nonbinders,
        }[method]
        function(df_all, df_binders, df_nonbinders)
        assert self.plan_df is not None
        logging.info("Random negative plan [%s]:\n%s", method, self.plan_df)
        return self.plan_df

    def plan_by_length(self, df_all, df_binders=None, df_nonbinders=None):
        """
        Generate a random negative plan using the "by_length" policy.

        Parameters are as in the `plan` method. No return value.

        Used for allele-specific predictors. Does not work well for pan-allele.

        Different numbers of random negatives per length. Alleles are sampled
        proportionally to the number of times they are used in the training
        data.
        """
        assert list(df_all.allele.unique()) == [""], (
            "by_length only recommended for allele specific prediction")

        df = df_all if df_binders is None else df_binders
        lengths = self.hyperparameters['random_negative_lengths']

        length_to_num_random_negative = {}
        length_counts = df.length.value_counts().to_dict()
        for length in lengths:
            length_to_num_random_negative[length] = int(
                length_counts.get(length, 0) *
                self.hyperparameters['random_negative_rate'] +
                self.hyperparameters['random_negative_constant'])

        plan_df = pandas.DataFrame(index=sorted(df_all.allele.unique()))
        for length in lengths:
            plan_df[length] = length_to_num_random_negative[length]
        self.plan_df = plan_df.astype(int)

    def plan_by_allele(self, df_all, df_binders=None, df_nonbinders=None):
        """
        Generate a random negative plan using the "by_allele" policy.

        Parameters are as in the `plan` method. No return value.

        For each allele, a particular number of random negatives are used
        for all lengths. Across alleles, the number of random negatives
        varies; within an allele, the number of random negatives for each
        length is a constant
        """
        allele_to_num_per_length = {}
        total_random_peptides_per_length = 0
        df = df_all if df_binders is None else df_binders
        lengths = self.hyperparameters['random_negative_lengths']
        all_alleles = df_all.allele.unique()
        for allele in all_alleles:
            sub_df = df.loc[df.allele == allele]
            num_for_allele = len(sub_df) * (
                self.hyperparameters['random_negative_rate']
            ) + self.hyperparameters['random_negative_constant']
            num_per_length = int(math.ceil(
                num_for_allele / len(lengths)))
            total_random_peptides_per_length += num_per_length
            allele_to_num_per_length[allele] = num_per_length

        plan_df = pandas.DataFrame(index=sorted(all_alleles))
        for length in lengths:
            plan_df[length] = plan_df.index.map(allele_to_num_per_length)
        self.plan_df = plan_df.astype(int)

    def plan_by_allele_equalize_nonbinders(
            self, df_all, df_binders, df_nonbinders):
        """
        Generate a random negative plan using the
        "by_allele_equalize_nonbinders" policy.

        Parameters are as in the `plan` method. No return value.

        Requires that the random_negative_binder_threshold hyperparameter is set.

        In a first step, the number of random negatives selected by the
        "by_allele" method are added (see `plan_by_allele`). Then, the total
        number of non-binders are calculated for each allele and length. This
        total includes non-binder measurements in the training data plus the
        random negative peptides added in the first step. In a second step,
        additional random negative peptides are added so that for each allele,
        all peptide lengths have the same total number of non-binders.
        """
        assert df_binders is not None
        assert df_nonbinders is not None

        lengths = self.hyperparameters['random_negative_lengths']

        self.plan_by_allele(df_all, df_binders, df_nonbinders)
        first_pass_plan = self.plan_df
        assert first_pass_plan is not None
        self.plan_df = None

        # Use floating point while populating so NaN assignment remains valid
        # across pandas versions; cast to int at the end.
        new_plan = first_pass_plan.astype(float).copy()
        new_plan[:] = numpy.nan

        for allele in first_pass_plan.index:
            first_pass_per_length = first_pass_plan.loc[allele]
            real_nonbinders_by_length = df_nonbinders.loc[
                df_nonbinders.allele == allele
            ].length.value_counts().reindex(lengths).fillna(0)
            total_nonbinders_by_length = (
                real_nonbinders_by_length + first_pass_per_length)
            new_plan.loc[allele] = first_pass_per_length + (
                total_nonbinders_by_length.max() - total_nonbinders_by_length)

        if new_plan.isna().any().any():
            raise AssertionError(
                "Random negative plan contains NaN after equalization; "
                "this indicates an incomplete per-allele assignment bug."
            )

        self.plan_df = new_plan.astype(int)

    def get_alleles(self):
        """
        Get the list of alleles corresponding to each random negative peptide
        as returned by `get_peptides`. This does NOT change and can be safely
        called once and reused.

        Returns
        -------
        list of string
        """
        assert self.plan_df is not None, "Call plan() first"
        alleles = []
        for allele, row_sum in self.plan_df.sum(axis=1).items():
            alleles.extend([allele] * int(row_sum))
        assert len(alleles) == self.get_total_count()
        return alleles

    def get_peptides(self, rng=None):
        """
        Get the list of random negative peptides. This will be different each
        time the method is called.

        Parameters
        ----------
        rng : numpy.random.Generator, optional
            When supplied, all random draws go through this generator.
            Lets a caller make the returned peptide list deterministic —
            used by ``RandomNegativesPool`` to build reproducible
            multi-epoch pools. When None the numpy global state is used,
            preserving the historical "fresh peptides every call"
            behavior.

        Returns
        -------
        list of string

        """
        assert self.plan_df is not None, "Call plan() first"
        peptides = []
        lengths = list(self.plan_df.columns)
        for row_values in self.plan_df.itertuples(index=False, name=None):
            for (length, num) in zip(lengths, row_values):
                peptides.extend(
                    random_peptides(
                        num,
                        length=length,
                        distribution=self.aa_distribution,
                        rng=rng))
        assert len(peptides) == self.get_total_count()
        return peptides

    def get_total_count(self):
        """
        Total number of planned random negative peptides.

        Returns
        -------
        int
        """
        assert self.plan_df is not None, "Call plan() first"
        return self.plan_df.sum().sum()


class RandomNegativesPool(object):
    """Amortize random-negative generation and encoding across N epochs.

    ``Class1NeuralNetwork.fit`` needs random-negative peptides each epoch.
    Generating them and encoding them into network inputs can dominate
    training time for large pan-allele runs. This class generates
    ``pool_epochs`` worth of random peptides in one call to the planner, encodes
    the whole pool once, and hands back an O(1) slice per epoch.

    Setting ``pool_epochs=1`` samples and encodes fresh negatives every epoch.
    Setting ``pool_epochs>1`` amortizes generation and encoding across the pool;
    the trade-off is that consecutive epochs in a pool cycle see distinct
    slices of the same generated pool rather than independently generated
    peptides. A new pool is generated at each ``epoch // pool_epochs`` boundary.

    Seeding is optional. When ``seed`` is None the peptides are drawn
    from the process's numpy global state, matching the pre-pool
    semantics. Worker initialization is responsible for independent RNG
    states; separate processes alone do not guarantee them. Supplying
    an explicit seed makes pool contents reproducible — useful for
    debugging and for regression tests.
    """

    def __init__(
            self,
            planner,
            peptide_encoder,
            pool_epochs=1,
            seed=None,
            device=None,
            peptide_encoding=None):
        """
        Parameters
        ----------
        planner : RandomNegativePeptides
            A planner that has already had ``plan(...)`` called on it.

        peptide_encoder : callable
            Receives an ``EncodableSequences`` and returns an encoded
            numpy array (typically ``Class1NeuralNetwork
            .peptides_to_network_input``). Called once per cycle on the
            full pool. Ignored when ``device`` is set — the device path
            samples and encodes integer indices directly.

        pool_epochs : int
            Number of consecutive epochs that share a pool. 1 means fresh
            random negatives every epoch.

        seed : int, optional
            Seed for the per-cycle RNG. When None, draws go through
            numpy's global state (or torch's global state on the device path).

        device : torch.device or str, optional
            When set, the pool builds device-resident int8 tensors via
            :func:`encode_random_negatives_on_device` instead of the
            host-side string-→encoder path. ``peptide_encoding`` must
            be provided alongside; ``peptide_encoder`` is unused on
            this path. Peptide strings are not materialized
            (``get_epoch_inputs`` returns ``(None, encoded_slice)``).

        peptide_encoding : dict, optional
            Required when ``device`` is set. Subset of the model's
            ``peptide_encoding`` hyperparameter — at minimum
            ``alignment_method`` and ``max_length`` (plus
            ``left_edge`` / ``right_edge`` for ``pad_middle``).
        """
        assert planner.plan_df is not None, "Call planner.plan() first"
        if device is not None and peptide_encoding is None:
            raise ValueError(
                "RandomNegativesPool: device-resident pool requires "
                "peptide_encoding (alignment_method, max_length, ...)"
            )
        self.planner = planner
        self.peptide_encoder = peptide_encoder
        self.pool_epochs = max(int(pool_epochs), 1)
        self.seed = seed
        self.device = device
        self.peptide_encoding = peptide_encoding
        self._total_count = int(planner.get_total_count())
        self._current_cycle = None
        self._current_encoded = None  # shape: (pool_epochs * total_count, ...)
        self._current_peptides = None  # list of str, len = pool_epochs * total_count
        # Allocated lazily on first device-mode build, reused per cycle.
        self._device_buffer = None

    def _rng_for_cycle(self, cycle):
        if self.seed is None:
            return None
        seed_seq = numpy.random.SeedSequence(
            entropy=int(self.seed), spawn_key=(int(cycle),)
        )
        return numpy.random.default_rng(seed_seq)

    def _torch_generator_for_cycle(self, cycle):
        """Per-cycle torch.Generator for the device path.

        Returns ``None`` when ``self.seed`` is None (let torch's global
        state vary per worker). Mirrors the SeedSequence(seed, cycle)
        deterministic mix used by the host path so seeded device pools
        are reproducible across rebuilds.
        """
        import torch as _torch
        if self.seed is None:
            return None
        seed_seq = numpy.random.SeedSequence(
            entropy=int(self.seed), spawn_key=(int(cycle),)
        )
        # Squeeze the SeedSequence into a 64-bit unsigned int seed.
        state = seed_seq.generate_state(2, dtype=numpy.uint32).astype(
            numpy.uint64
        )
        seed64 = int(state[0]) | (int(state[1]) << 32)
        seed64 &= (1 << 63) - 1  # torch wants signed positive 64-bit
        gen = _torch.Generator(device=self.device)
        gen.manual_seed(seed64)
        return gen

    def _build_cycle(self, cycle):
        if self.device is not None:
            self._build_cycle_device(cycle)
            return
        rng = self._rng_for_cycle(cycle)
        peptides = []
        for _ in range(self.pool_epochs):
            peptides.extend(self.planner.get_peptides(rng=rng))
        assert len(peptides) == self.pool_epochs * self._total_count
        encoded = self.peptide_encoder(EncodableSequences.create(peptides))
        self._current_peptides = peptides
        self._current_encoded = encoded
        self._current_cycle = cycle

    def _build_cycle_device(self, cycle):
        """Device-resident path: sample + encode int indices on device.

        Allocates a single device-resident int8 tensor on first call
        and refills it in place every cycle. ``_current_peptides``
        stays ``None`` — fit() doesn't need the strings; logging /
        debug callers can re-materialize via
        :func:`amino_acid.indices_to_peptide`.
        """
        gen = self._torch_generator_for_cycle(cycle)
        if self._device_buffer is None:
            self._device_buffer = encode_random_negatives_on_device(
                planner=self.planner,
                pool_epochs=self.pool_epochs,
                peptide_encoding=self.peptide_encoding,
                device=self.device,
                generator=gen,
            )
        else:
            encode_random_negatives_on_device(
                planner=self.planner,
                pool_epochs=self.pool_epochs,
                peptide_encoding=self.peptide_encoding,
                device=self.device,
                generator=gen,
                out=self._device_buffer,
            )
        self._current_encoded = self._device_buffer
        self._current_peptides = None
        self._current_cycle = cycle

    def get_epoch_inputs(self, epoch):
        """Return ``(peptides_list, encoded_slice)`` for ``epoch``.

        The returned ``encoded_slice`` is a view into the pool-level
        encoded array — no copy — so downstream assignments that expect
        to own the memory should ``.copy()`` it first. The list of raw
        peptide strings is included for callers that need it (e.g.
        logging / diagnostics).

        On the device-resident path ``peptides_list`` is ``None`` (the
        strings are never materialized; recover them via
        :func:`amino_acid.indices_to_peptide` against the int8
        encoded slice if a logging caller needs them).

        """
        cycle = int(epoch) // self.pool_epochs
        if cycle != self._current_cycle:
            self._build_cycle(cycle)
        offset = (int(epoch) % self.pool_epochs) * self._total_count
        end = offset + self._total_count
        if self._current_peptides is None:
            peptides_slice = None
        else:
            peptides_slice = self._current_peptides[offset:end]
        assert self._current_encoded is not None
        encoded_slice = self._current_encoded[offset:end]
        return peptides_slice, encoded_slice

    @property
    def total_count(self):
        return self._total_count


# --- Device-resident random-negative encoding -----------------------------
#
# The host path generates peptides by sampling AA letters via
# ``numpy.random.choice``, joining each row into a Python string, and then
# round-tripping the strings through ``EncodableSequences.create`` →
# ``sequences_to_fixed_length_index_encoded_array`` to recover integer
# indices. On a release-exact run that string round-trip dominated random-
# negative generation: ~22.5 M Python string allocations + 1.5 M joins per
# epoch.
#
# The helpers below skip the round-trip entirely. They sample integer
# indices directly via ``torch.multinomial`` against the canonical AA
# distribution and apply the same per-(allele, length) alignment math as
# the host path, writing into a pre-allocated device-resident int8 tensor.
# Output rows match ``planner.get_peptides()`` order: outer loop over
# pool epochs, then ``plan_df`` row-major iteration of (allele, length,
# count). Within a (allele, length) block, the row order is the order
# returned by torch.multinomial — not the same RNG stream as the numpy
# path, but the row layout (which (allele, length) sits where) is
# byte-identical.


_SUPPORTED_DEVICE_ALIGNMENTS = (
    "left_pad_centered_right_pad",
    "pad_middle",
)


def supports_device_random_negative_encoding(peptide_encoding):
    """Return whether random negatives can be encoded directly on device."""
    return peptide_encoding.get("alignment_method") in _SUPPORTED_DEVICE_ALIGNMENTS


def _place_indices_with_alignment(
        out_rows,
        block,
        length,
        alignment,
        max_length,
        left_edge=4,
        right_edge=4):
    """Write a ``(count, length)`` index block into ``out_rows`` in place.

    ``out_rows`` is a (count, encoded_length) tensor or array prefilled
    with the X index. Mirrors the per-length branch of
    :func:`EncodableSequences.sequences_to_fixed_length_index_encoded_array`
    for the supported alignment methods, but operates on already-sampled
    integer indices instead of peptide strings.

    Factored out so the device-aware encoder and host-side parity tests
    share one source of truth for the alignment math.
    """
    L = int(length)
    if alignment == "left_pad_centered_right_pad":
        # Mirror the reference encoder, which arbitrarily sets a minimum
        # length of 5 for this alignment (see
        # EncodableSequences.sequences_to_fixed_length_index_encoded_array).
        # Keeping the same floor means the device path rejects exactly the
        # lengths the host path would, rather than silently accepting 1..4.
        min_length = 5
        if L < min_length or L > int(max_length):
            raise ValueError(
                "left_pad_centered_right_pad requires %d <= length <= "
                "max_length=%d; got %d" % (min_length, max_length, L)
            )
        out_rows[:, :L] = block
        out_rows[:, -L:] = block
        center_left_padding = (int(max_length) - L) // 2
        center_left_offset = int(max_length) + center_left_padding
        out_rows[:, center_left_offset : center_left_offset + L] = block
        return
    if alignment == "pad_middle":
        min_length = int(left_edge) + int(right_edge)
        if L < min_length or L > int(max_length):
            raise ValueError(
                "pad_middle requires %d <= length <= max_length=%d; "
                "got %d" % (min_length, max_length, L)
            )
        middle_length = int(max_length) - int(left_edge) - int(right_edge)
        num_null = int(max_length) - L
        num_null_left = int(math.ceil(num_null / 2))
        num_middle_filled = middle_length - num_null
        middle_start = int(left_edge) + num_null_left
        out_rows[:, : int(left_edge)] = block[:, : int(left_edge)]
        out_rows[:, -int(right_edge) :] = block[:, -int(right_edge) :]
        if num_middle_filled > 0:
            out_rows[
                :, middle_start : middle_start + num_middle_filled
            ] = block[
                :, int(left_edge) : int(left_edge) + num_middle_filled
            ]
        return
    raise NotImplementedError(
        "Device-resident RN encoder supports alignment_method in %r; "
        "got %r." % (_SUPPORTED_DEVICE_ALIGNMENTS, alignment)
    )


def encoded_length_for_alignment(alignment, max_length):
    """Return the per-row encoded length for an alignment method.

    Mirrors the shape contract of
    :func:`EncodableSequences.sequences_to_fixed_length_index_encoded_array`.
    Covers every alignment method for shape bookkeeping / host-path parity;
    note the device random-negative encoder only supports the subset in
    ``_SUPPORTED_DEVICE_ALIGNMENTS`` (left_pad_centered_right_pad / pad_middle),
    so the ``left_pad_right_pad`` / ``right_pad`` / ``left_pad`` branches here
    are reachable only on the host path, not on device.
    """
    if alignment == "left_pad_centered_right_pad":
        return 3 * int(max_length)
    if alignment == "pad_middle":
        return int(max_length)
    if alignment == "left_pad_right_pad":
        return 2 * int(max_length)
    if alignment in ("right_pad", "left_pad"):
        return int(max_length)
    raise NotImplementedError(
        "encoded_length_for_alignment: unknown alignment %r" % (alignment,)
    )


def aa_distribution_to_index_weights(distribution, device=None, dtype=None):
    """Convert a letter-indexed AA distribution to a torch index-weight vector.

    Parameters
    ----------
    distribution : pandas.Series or None
        Letter→probability map (typically the planner's
        ``aa_distribution``). When ``None``, weights are uniform over
        the 20 common amino acids.
    device, dtype : forwarded to the result tensor. ``dtype`` defaults
        to ``torch.float32`` (multinomial requires float).

    Returns
    -------
    torch.Tensor of shape ``(len(amino_acid.AMINO_ACIDS),)`` — index 20
    (X) is always zero so X is never sampled.
    """
    import torch as _torch

    if dtype is None:
        dtype = _torch.float32
    weights = _torch.zeros(
        len(amino_acid.AMINO_ACIDS), dtype=dtype, device=device
    )
    if distribution is None:
        for letter in amino_acid.COMMON_AMINO_ACIDS:
            weights[amino_acid.AMINO_ACID_INDEX[letter]] = 1.0
    else:
        for letter, prob in distribution.items():
            idx = amino_acid.AMINO_ACID_INDEX[letter]
            if idx == amino_acid.X_INDEX:
                continue
            weights[idx] = float(prob)
    total = weights.sum()
    if float(total) <= 0.0:
        raise ValueError(
            "aa_distribution_to_index_weights: all weights are zero. "
            "Either supply a distribution covering common AAs or pass "
            "distribution=None for a uniform fallback."
        )
    weights = weights / total
    return weights


def encode_random_negatives_on_device(
        *,
        planner,
        pool_epochs,
        peptide_encoding,
        device,
        generator=None,
        dtype=None,
        out=None):
    """Sample + encode ``pool_epochs`` cycles of random negatives on device.

    Parameters
    ----------
    planner : RandomNegativePeptides
        Already had ``plan(...)`` called.
    pool_epochs : int
        Number of consecutive get_peptides() epochs to materialize. The
        result has ``pool_epochs * planner.get_total_count()`` rows.
    peptide_encoding : dict
        Subset of ``Class1NeuralNetwork.network_hyperparameter_defaults``
        that controls peptide encoding. Required keys:
        ``alignment_method``, ``max_length``. For ``pad_middle``,
        ``left_edge`` and ``right_edge`` are also consulted (default 4
        each, matching the historical defaults).
    device : torch.device or str
        Output tensor device. Sampling and alignment writes happen here
        (no host round-trip).
    generator : torch.Generator, optional
        When supplied, all multinomial draws are routed through it. The
        caller is responsible for seeding (the numpy / torch RNG streams
        are not bridged — for reproducible parity tests, seed both).
    dtype : torch.dtype, optional
        Output dtype. Default ``torch.int8`` (alphabet size 21 fits with
        room to spare).
    out : torch.Tensor, optional
        Pre-allocated output tensor of the correct shape, dtype, and
        device. When supplied, this function refills it in place — the
        usual pattern for the device-resident fit path, where the
        per-fit RN buffer is allocated once and reused per cycle.

    Returns
    -------
    torch.Tensor of shape ``(pool_epochs * total_count, encoded_length)``,
    dtype int8 by default, on ``device``. Rows are the per-(allele,
    length) blocks in canonical ``planner.plan_df`` row-major order,
    repeated ``pool_epochs`` times — same layout the host path produces
    after encoding ``planner.get_peptides()``.
    """
    import torch as _torch

    if planner.plan_df is None:
        raise ValueError(
            "encode_random_negatives_on_device: planner has no plan; "
            "call planner.plan(...) before encoding."
        )
    pool_epochs = max(int(pool_epochs), 1)
    if dtype is None:
        dtype = _torch.int8

    alignment = peptide_encoding["alignment_method"]
    max_length = int(peptide_encoding["max_length"])
    if not supports_device_random_negative_encoding(peptide_encoding):
        raise NotImplementedError(
            "encode_random_negatives_on_device: alignment_method %r not "
            "supported on device. Callers should gate on "
            "supports_device_random_negative_encoding() and use the host "
            "EncodableSequences path instead." % (alignment,)
        )
    left_edge = int(peptide_encoding.get("left_edge", 4))
    right_edge = int(peptide_encoding.get("right_edge", 4))
    encoded_length = encoded_length_for_alignment(alignment, max_length)

    total_count = int(planner.get_total_count())
    expected_rows = pool_epochs * total_count
    expected_shape = (expected_rows, encoded_length)
    if out is None:
        out = _torch.full(
            expected_shape,
            int(amino_acid.X_INDEX),
            dtype=dtype,
            device=device,
        )
    else:
        if tuple(out.shape) != expected_shape:
            raise ValueError(
                "out shape mismatch: expected %r, got %r" % (
                    expected_shape, tuple(out.shape),
                )
            )
        if out.dtype != dtype:
            raise ValueError(
                "out dtype mismatch: expected %r, got %r" % (dtype, out.dtype)
            )
        out.fill_(int(amino_acid.X_INDEX))

    weights = aa_distribution_to_index_weights(
        planner.aa_distribution, device=device
    )

    plan_df = planner.plan_df
    alleles = list(plan_df.index)
    length_columns = list(plan_df.columns)

    cursor = 0
    for _epoch in range(pool_epochs):
        for allele in alleles:
            for length in length_columns:
                num = int(plan_df.at[allele, length])
                if num <= 0:
                    continue
                L = int(length)
                flat = _torch.multinomial(
                    weights,
                    num_samples=num * L,
                    replacement=True,
                    generator=generator,
                )
                block = flat.view(num, L).to(dtype)
                _place_indices_with_alignment(
                    out[cursor : cursor + num],
                    block,
                    length=L,
                    alignment=alignment,
                    max_length=max_length,
                    left_edge=left_edge,
                    right_edge=right_edge,
                )
                cursor += num
    if cursor != expected_rows:
        raise AssertionError(
            "encode_random_negatives_on_device: wrote %d rows, expected "
            "%d (planner.get_total_count() drift?)" % (
                cursor, expected_rows,
            )
        )
    return out
