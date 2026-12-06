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
import datetime
import hashlib
import logging
import random
import shlex
import sys
import os
import json

import numpy
import pandas
from mhcgnomes import (
    parse,
    parse_gene_class,
    AccessionedAllele,
    Allele,
    AlleleWithoutGene,
    Gene,
    Haplotype,
    MhcClass,
    Serotype,
    Species,
)


from . import amino_acid
from .cli_args import (
    DEFAULT_RANDOM_SEED as DEFAULT_RANDOM_SEED,
    add_alleles_arg as add_alleles_arg,
    add_data_arg as add_data_arg,
    add_debug_arg as add_debug_arg,
    add_hyperparameters_arg as add_hyperparameters_arg,
    add_max_epochs_arg as add_max_epochs_arg,
    add_models_dir_arg as add_models_dir_arg,
    add_out_arg as add_out_arg,
    add_out_models_dir_arg as add_out_models_dir_arg,
    add_random_seed_arg as add_random_seed_arg,
    add_verbosity_arg as add_verbosity_arg,
    fraction_arg as fraction_arg,
    positive_float_arg as positive_float_arg,
    positive_int_arg as positive_int_arg,
)


def configure_random_seed(seed=None, name="mhcflurry"):
    """Resolve, apply, and log a master random seed.

    Seeds numpy's, Python's, and torch's *global* RNGs so every randomness
    source in this process derives from one value. When ``seed`` is None a
    value is drawn from system entropy. Returns the resolved seed so callers
    can derive worker-local sub-seeds via :func:`derive_seed`.
    """
    resolved = (
        int(seed) if seed is not None
        else int.from_bytes(os.urandom(4), "little"))
    numpy.random.seed(resolved % (2 ** 32))
    random.seed(resolved)
    try:
        import torch
        torch.manual_seed(resolved & ((1 << 63) - 1))
    except ImportError:
        pass
    print("%s random seed: %d%s" % (
        name, resolved, "" if seed is not None else " (drawn from entropy)"))
    return resolved


def install_sigusr1_stack_trace_handler():
    """Install a SIGUSR1 handler that prints this process's stack trace."""
    import signal
    import traceback

    signum = getattr(signal, "SIGUSR1", None)
    if signum is None:
        return False
    print("To show stack trace, run:\nkill -s USR1 %d" % os.getpid())
    signal.signal(signum, lambda _signum, _frame: traceback.print_stack())
    return True


def derive_seed(master_seed, *parts):
    """Derive a stable sub-seed from a master seed and identity ``parts``.

    Gives independent units of work (e.g. one training fit, keyed by
    architecture/fold/replicate) decorrelated but reproducible seeds, all
    rooted in the run's single master seed. ``master_seed`` may be None
    (e.g. a legacy run with no recorded seed); the result is still stable.
    """
    pieces = [str(p) for p in ((master_seed,) + parts)]
    # The "|" join is unambiguous only because no coordinate contains "|"
    # (parts are integers / allele names today). Guard it so a future caller
    # passing a "|"-containing identity fails loudly rather than silently
    # colliding with a differently-split set of parts -- e.g. ("a|b",) vs
    # ("a", "b"). Kept as a guard rather than a new length-prefixed encoding
    # so every existing derived seed is unchanged.
    assert not any("|" in piece for piece in pieces), (
        "derive_seed parts must not contain '|': %r" % (parts,))
    identity = "|".join(pieces)
    return int(hashlib.sha1(identity.encode()).hexdigest()[:16], 16)


def _parse_class1_allele(
        raw_name,
        forbidden_substrings=("MIC", "HFE"),
        raise_on_error=True,
        use_allele_aliases=True):
    """Parse and validate a class-I MHC allele object, or return None."""
    if not isinstance(raw_name, str) or not raw_name.strip():
        message = (
            "Invalid MHC allele name: %r. Expected a non-empty string."
            % (raw_name,)
        )
        if raise_on_error:
            raise ValueError(message)
        return None

    result = parse(
        raw_name,
        only_class1=True,
        required_result_types=[Allele, AlleleWithoutGene, AccessionedAllele, Gene],
        preferred_result_types=[Allele, AccessionedAllele],
        use_allele_aliases=use_allele_aliases,
        infer_class2_pairing=False,
        collapse_singleton_haplotypes=True,
        collapse_singleton_serotypes=True,
        raise_on_error=False,
    )
    if result is None:
        parsed_any_class = parse(
            raw_name,
            only_class1=False,
            use_allele_aliases=use_allele_aliases,
            infer_class2_pairing=False,
            collapse_singleton_haplotypes=True,
            collapse_singleton_serotypes=True,
            raise_on_error=False,
        )
        if isinstance(parsed_any_class, Serotype):
            message = (
                "Ambiguous MHC serotype is not a specific allele: %s. "
                "Provide a sequence-resolved allele such as HLA-A*02:01, or "
                "opt in to serotype expansion with --expand-serotypes (CLI) "
                "or expand_serotypes=True / expand_serotype() (Python)."
                % raw_name
            )
        elif getattr(parsed_any_class, "is_class2", False):
            message = (
                "Unsupported MHC class II allele for a class I predictor: "
                "%s. Use an MHC class I allele and a model containing its "
                "pseudosequence." % raw_name
            )
        elif parsed_any_class is not None:
            message = (
                "Unsupported MHC name for class I allele prediction: %s "
                "(parsed as %s, not a class I allele)."
                % (raw_name, type(parsed_any_class).__name__)
            )
        else:
            message = (
                "Invalid MHC allele name: %s. Provide a sequence-resolved "
                "MHC class I allele such as HLA-A*02:01." % raw_name
            )
        if raise_on_error:
            raise ValueError(message)
        return None
    gene_name = getattr(result, "gene_name", "") or ""
    gene_class = parse_gene_class(raw_name, raise_on_error=False)
    for forbidden_gene in forbidden_substrings:
        is_forbidden = (
            gene_name == forbidden_gene
            or (
                forbidden_gene == "MIC"
                and getattr(gene_class, "mhc_class", None) == "Ic"
            )
        )
        if is_forbidden:
            if raise_on_error:
                raise ValueError(
                    "Unsupported gene in MHC allele name: %s. MHCflurry "
                    "affinity models support classical MHC class I alleles, "
                    "not %s-family genes." % (raw_name, forbidden_gene)
                )
            return None
    if getattr(result, "is_pseudogene", False):
        if raise_on_error:
            raise ValueError(
                "Unsupported pseudogene MHC allele: %s. Pseudogene alleles "
                "do not have a usable class I product for affinity "
                "prediction." % raw_name
            )
        return None
    if result.annotation_null:
        if raise_on_error:
            raise ValueError(
                "Unsupported null-expression MHC allele: %s. Null alleles "
                "are not expressed and are not supported for prediction."
                % raw_name
            )
        return None
    if result.annotation_questionable:
        if raise_on_error:
            raise ValueError(
                "Unsupported questionable-expression MHC allele: %s. "
                "Alleles with uncertain expression are not supported for "
                "prediction." % raw_name
            )
        return None
    return result.restrict_allele_fields(2)


def normalize_allele_name(
        raw_name,
        forbidden_substrings=("MIC", "HFE"),
        raise_on_error=True,
        default_value=None,
        use_allele_aliases=True):
    """
    Parses a string into a normalized allele representation.

    Parameters
    ----------
    raw_name : str
        Input string to normalize

    forbidden_substrings : tuple of str
        Legacy argument naming retained for compatibility. Values identify
        exact genes; ``MIC`` identifies the mhcgnomes class-Ic family. Input
        names are never rejected by substring matching.

    raise_on_error : bool
        If an allele fails to parse raise an exception if this argument is True

    default_value : str or None
        If raise_on_error is False and allele fails to parse, return this value

    use_allele_aliases : bool
        If True, use mhcgnomes allele alias table (IMGT historical name
        reassignments). Some old allele names (e.g. B*44:01, Cw*0201) were
        retired by IMGT when the original sequences were found to contain
        errors. Defaults to True, so retired/aliased names resolve to their
        current canonical form. Callers that must preserve current IMGT
        nomenclature (e.g. pseudosequence-key matching, which is no-alias-first
        with explicit fallback) pass use_allele_aliases=False.

    Returns
    -------
    str or None
    """
    result = _parse_class1_allele(
        raw_name,
        forbidden_substrings=forbidden_substrings,
        raise_on_error=raise_on_error,
        use_allele_aliases=use_allele_aliases,
    )
    if result is None:
        return default_value
    return result.to_string()


def normalize_sequence_resolved_allele_name(raw_name):
    """Return a canonical, sequence-resolved class-I allele name.

    HLA allele groups require at least two fields because a one-field group
    can contain multiple protein sequences. Other species require at least one
    allele field. Sequence-backed accessioned alleles
    (:class:`mhcgnomes.AccessionedAllele`, e.g.
    ``TriakisScyllium-UAA*uniprot:O46817`` or ``Saha-uniprot:G3V1L5``)
    uniquely identify a protein sequence and are accepted directly. Serotypes,
    genes, class-II names, pseudogenes, and invalid spellings fail through
    :func:`normalize_allele_name` with its specific diagnostic.
    """
    # Inspect the validated parse result directly rather than re-parsing
    # normalized.to_string() with only_class1=True (avoids a redundant parse
    # and handles mhcgnomes 3.92+ gene-less AccessionedAllele serialization;
    # upstream round-trip tracked in pirl-unc/mhcgnomes#328).
    parsed = _parse_class1_allele(raw_name, raise_on_error=True)
    normalized = parsed.to_string()
    if isinstance(parsed, AccessionedAllele):
        return normalized
    species = getattr(parsed, "species", None)
    required_fields = 2 if getattr(species, "mhc_prefix", None) == "HLA" else 1
    if len(getattr(parsed, "allele_fields", ())) < required_fields:
        raise ValueError(
            "Expected a sequence-resolved class-I allele with at least %d "
            "field%s; got %r." % (
                required_fields,
                "" if required_fields == 1 else "s",
                raw_name,
            )
        )
    return normalized


def _coerce_allele_resolver(supported_alleles):
    if supported_alleles is None:
        return None
    if isinstance(supported_alleles, AlleleKeyResolver):
        return supported_alleles
    if isinstance(supported_alleles, (set, frozenset, dict)):
        return AlleleKeyResolver(supported_alleles)
    return AlleleKeyResolver(set(supported_alleles))


def _validate_max_members(max_members):
    if max_members is None:
        return None
    if (
        isinstance(max_members, bool)
        or not isinstance(max_members, int)
        or max_members < 1
    ):
        raise ValueError(
            "max_members must be a positive integer or None; got %r"
            % (max_members,)
        )
    return max_members


def expand_serotype(
        raw_name,
        supported_alleles=None,
        max_members=None,
        use_allele_aliases=True,
        raise_on_error=True):
    """Expand a class-I MHC serotype name into its member alleles.

    When ``raw_name`` parses as a class-I :class:`mhcgnomes.Serotype` (such as
    ``HLA-A2``, ``A2``, ``HLA-B7``, or ``HLA-Bw4``), returns a deduplicated
    list of normalized class-I member allele names. Non-serotype inputs
    (specific alleles, custom registered keys, coarse ``Gene`` / ``MhcClass`` /
    ``Haplotype`` labels, class-II names, or invalid strings) are NOT expanded
    and fall through as ``[raw_name]`` so downstream allele validation applies
    its standard strict behavior.

    Parameters
    ----------
    raw_name : str
        Allele or class-I serotype name.
    supported_alleles : collection of str or AlleleKeyResolver, optional
        If provided, filter expanded serotype members to alleles supported by
        the target predictor (resolving retired/aliased keys via
        :class:`AlleleKeyResolver`). Verbatim keys present in
        ``supported_alleles`` pass through unchanged.
    max_members : int, optional
        Optional cap on the number of expanded member alleles returned.
    use_allele_aliases : bool, default True
        Passed to :func:`mhcgnomes.parse` when parsing the serotype and
        normalizing member alleles.
    raise_on_error : bool, default True
        If True, raise ``ValueError`` for blank/non-string input or when a
        class-I serotype has no supported member alleles. If False, return
        ``[]`` for those cases.

    Returns
    -------
    list of str
    """
    max_members = _validate_max_members(max_members)
    if not isinstance(raw_name, str) or not raw_name.strip():
        message = (
            "Invalid MHC allele or serotype name: %r. Expected a non-empty string."
            % (raw_name,)
        )
        if raise_on_error:
            raise ValueError(message)
        return []

    resolver = _coerce_allele_resolver(supported_alleles)
    if resolver is not None and resolver.valid_keys and raw_name in resolver.valid_keys:
        return [raw_name]

    parsed = parse(
        raw_name,
        only_class1=True,
        use_allele_aliases=use_allele_aliases,
        infer_class2_pairing=False,
        collapse_singleton_haplotypes=True,
        collapse_singleton_serotypes=True,
        raise_on_error=False,
    )
    if not isinstance(parsed, Serotype):
        return [raw_name]

    members = []
    seen = set()
    for member in getattr(parsed, "alleles", ()):
        normalized = normalize_allele_name(
            member.to_string(),
            raise_on_error=False,
            use_allele_aliases=use_allele_aliases,
        )
        if normalized is None:
            continue
        if resolver is not None:
            normalized = resolver.resolve_to_key(normalized)
            if normalized is None:
                continue
        if normalized not in seen:
            seen.add(normalized)
            members.append(normalized)
            if max_members is not None and len(members) >= max_members:
                break

    if not members:
        message = (
            "MHC serotype %s has no supported class-I member alleles."
            % raw_name
        )
        if raise_on_error:
            raise ValueError(message)
        return []
    return members


def expand_allele_list(
        alleles,
        supported_alleles=None,
        max_members=None,
        use_allele_aliases=True,
        raise_on_error=True):
    """Expand any class-I serotypes in ``alleles`` while preserving order.

    Deduplicates the resulting allele list while preserving first-seen order.
    """
    max_members = _validate_max_members(max_members)
    resolver = _coerce_allele_resolver(supported_alleles)
    expanded = []
    seen = set()
    for raw_name in alleles:
        for member in expand_serotype(
            raw_name,
            supported_alleles=resolver,
            max_members=max_members,
            use_allele_aliases=use_allele_aliases,
            raise_on_error=raise_on_error,
        ):
            if member not in seen:
                seen.add(member)
                expanded.append(member)
    return expanded


def classify_unusable_training_allele(raw_name, use_allele_aliases=True):
    """Classify why a raw training allele string is dropped during curation.

    Returns ``None`` if ``raw_name`` is a valid sequence-resolved class-I
    allele (accepted by :func:`normalize_sequence_resolved_allele_name`).
    Otherwise returns one of:

    - ``"missing"``: null/blank value
    - ``"serotype"``: ambiguous class-I MHC serotype (e.g. ``HLA-A2``)
    - ``"coarse_gene"``: gene-level label (e.g. ``RT1-A``, ``H2-K``) or
      one-field HLA allele group (e.g. ``HLA-A*02``)
    - ``"coarse_class_or_haplotype"``: species/class/haplotype bucket
      (e.g. ``HLA class I``, ``ELA-A1``)
    - ``"class2_or_nonclassical"``: class-II allele/serotype, pseudogene,
      null/questionable expression allele, or MIC/HFE gene
    - ``"unparseable"``: not recognized by ``mhcgnomes``
    """
    if raw_name is None or (isinstance(raw_name, float) and numpy.isnan(raw_name)):
        return "missing"
    if not isinstance(raw_name, str) or not raw_name.strip():
        return "missing"

    try:
        normalize_sequence_resolved_allele_name(raw_name)
        return None
    except ValueError:
        pass

    parsed_class1 = parse(
        raw_name,
        only_class1=True,
        use_allele_aliases=use_allele_aliases,
        infer_class2_pairing=False,
        collapse_singleton_haplotypes=True,
        collapse_singleton_serotypes=True,
        raise_on_error=False,
    )
    if isinstance(parsed_class1, Serotype):
        return "serotype"
    if isinstance(parsed_class1, Gene):
        return "coarse_gene"
    if isinstance(parsed_class1, (Allele, AlleleWithoutGene)):
        # A class-I allele rejected by normalize_sequence_resolved_allele_name
        # is either excluded (MIC/HFE/pseudogene/null/questionable) or a
        # one-field HLA group lacking protein-level resolution.
        if _parse_class1_allele(
            raw_name, raise_on_error=False, use_allele_aliases=use_allele_aliases
        ) is None:
            return "class2_or_nonclassical"
        return "coarse_gene"
    if isinstance(parsed_class1, (MhcClass, Haplotype, Species)):
        return "coarse_class_or_haplotype"

    parsed_any = parse(
        raw_name,
        only_class1=False,
        use_allele_aliases=use_allele_aliases,
        infer_class2_pairing=False,
        collapse_singleton_haplotypes=True,
        collapse_singleton_serotypes=True,
        raise_on_error=False,
    )
    if parsed_any is None:
        return "unparseable"
    if isinstance(parsed_any, (MhcClass, Haplotype, Species)):
        if getattr(parsed_any, "is_class2", False):
            return "class2_or_nonclassical"
        return "coarse_class_or_haplotype"
    if getattr(parsed_any, "is_class2", False):
        return "class2_or_nonclassical"
    if isinstance(parsed_any, Serotype):
        return "class2_or_nonclassical"
    if isinstance(parsed_any, Gene):
        return "coarse_gene"
    return "class2_or_nonclassical"


def normalize_class1_genotype(value):
    """Canonicalize whitespace-delimited class-I MHC alleles into a tuple."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            "Expected a non-empty whitespace-delimited class-I genotype; "
            "got %r." % value
        )
    return tuple(dict.fromkeys(
        normalize_sequence_resolved_allele_name(allele)
        for allele in value.split()
    ))


def allele_locus_name(
        raw_name,
        raise_on_error=False,
        default_value="other",
        use_allele_aliases=True):
    """Return a class-I MHC locus label using mhcgnomes parsing.

    Human loci are returned as ``HLA-A``, ``HLA-B``, etc. Mouse H-2 loci are
    collapsed to ``H2`` for the plotting/MHC-sampling code that only needs
    a species-level bucket. Unparseable inputs raise when ``raise_on_error`` is
    true. Valid but unhandled loci still return ``default_value``.
    """
    result = parse(
        str(raw_name),
        only_class1=True,
        required_result_types=[
            Allele, AlleleWithoutGene, AccessionedAllele, Gene, Serotype,
        ],
        preferred_result_types=[Allele, AccessionedAllele],
        use_allele_aliases=use_allele_aliases,
        infer_class2_pairing=False,
        collapse_singleton_haplotypes=True,
        collapse_singleton_serotypes=True,
        raise_on_error=False,
    )
    if result is None:
        if raise_on_error:
            raise ValueError("Invalid MHC allele name: %s" % raw_name)
        return default_value

    species = getattr(result, "species", None)
    prefix = getattr(species, "mhc_prefix", None)
    gene_name = getattr(result, "gene_name", None)
    if prefix == "HLA" and gene_name:
        return "HLA-%s" % gene_name
    if prefix == "H2":
        return "H2"
    return default_value


def filter_canonicalizable_alleles(alleles, log_label="alleles"):
    """Drop alleles that ``normalize_allele_name`` refuses to canonicalize.

    Returns the surviving names **unchanged** (raw input strings), having only
    removed the un-canonicalizable ones. ``predictor.supported_alleles`` (and
    any user-supplied ``--alleles-file``) can contain pseudogenes / null
    alleles / questionable annotations — those are real entries in the public
    ``allele_sequences.csv`` (which aims to be exhaustive), but
    ``predict_to_dataframe`` raises on them mid-iteration. Filter once up front
    so iteration doesn't crash partway through, and log the dropped sample so
    the missing rows in the resulting output table are explainable.

    Survivors are returned verbatim rather than canonicalized: callers that
    need names to match a predictor's pseudosequence keys must map them through
    ``predictor.canonicalize_allele_name`` (which prefers the no-alias form,
    matching how ``allele_to_sequence`` keys are built). A generic
    alias-applying normalization here would silently remap retired alleles
    (e.g. ``HLA-B*44:01`` -> ``HLA-B*44:02``) away from their own key.

    A local memo keeps the per-allele ``normalize_allele_name`` cost bounded.
    mhcgnomes also caches its own parses, so even the full ~20K-allele predictor
    set is a one-time ~1-2 sec single-threaded pre-pass (measured), not the
    minutes a naive uncached parse would cost.
    """
    seen = {}

    def _ok(allele):
        if allele not in seen:
            try:
                normalize_allele_name(allele)
                seen[allele] = True
            except (ValueError, TypeError):
                seen[allele] = False
        return seen[allele]

    filtered = []
    dropped = []
    for a in alleles:
        (filtered if _ok(a) else dropped).append(a)
    if dropped:
        sample = ", ".join(dropped[:5]) + (
            ", ..." if len(dropped) > 5 else ""
        )
        logging.warning(
            "Skipping %d %s that fail canonicalization "
            "(pseudogene/null/questionable): %s",
            len(dropped),
            log_label,
            sample,
        )
    return filtered


def build_allele_alias_map(valid_keys):
    """Map mhcgnomes-aliased names back to the canonical keys in ``valid_keys``.

    For each key, compute its alias-applied normalization; if that differs from
    the key and isn't itself a key, record ``alias -> key``. Mirrors the map the
    affinity predictor builds at load time (``allele_to_canonical``), but for an
    arbitrary key set — e.g. an allele-sequences table at training time.
    """
    valid = set(valid_keys)
    alias_map = {}
    for key in valid:
        aliased = normalize_allele_name(
            key, raise_on_error=False, use_allele_aliases=True)
        if aliased is not None and aliased != key and aliased not in valid:
            alias_map[aliased] = key
    return alias_map


class AlleleKeyResolver(object):
    """Resolves allele names to a fixed set of canonical keys, no-alias-first.

    A name is resolved by this priority (each step checked against
    ``valid_keys``):

      1. its own no-alias normalization, if that is already a key — so an
         allele with its own pseudosequence isn't remapped onto an alias target
         (e.g. retired ``HLA-B*44:01`` keeps its own entry rather than
         collapsing to ``HLA-B*44:02``);
      2. its alias-applied normalization, if *that* is a key;
      3. the key it is a retired alias of, via the reverse alias map.

    Two resolution modes, deliberately distinct:

      * :meth:`resolve_to_key` — strict. Returns the resolved key, or None for
        any name that maps to no key (whether unsupported or unparseable). Use
        this when an unmatched name should be dropped (e.g. training ingestion).
      * :meth:`resolve` — best effort. Like ``resolve_to_key`` for names that do
        match a key, but a name that *normalizes* yet matches no key is returned
        as its normalized form (not None), so callers can surface it as an
        unsupported allele downstream. Returns None only when the name can't be
        normalized at all (and ``raise_on_error=False``).

    The reverse alias map (``build_allele_alias_map``, an O(len(valid_keys))
    scan) is built once and cached on first use — so already-canonical inputs,
    which resolve at step 1 or 2, never pay for it. Pass it prebuilt (e.g. a
    predictor's load-time ``allele_to_canonical``) to skip the scan entirely.

    ``valid_keys`` should support O(1) ``in`` (a dict or set); an empty/falsy
    value skips steps 1-2 (e.g. allele-specific predictors with no
    pseudosequences), so every name falls through to the reverse-map step.
    """

    def __init__(self, valid_keys, alias_map=None):
        self.valid_keys = valid_keys
        self._alias_map = alias_map  # built lazily by reverse_alias_map()

    def reverse_alias_map(self):
        """The alias -> key map, built once on first use and cached."""
        if self._alias_map is None:
            self._alias_map = build_allele_alias_map(self.valid_keys)
        return self._alias_map

    def resolve(self, raw_name, raise_on_error=False):
        """Best-effort resolution. See the class docstring for the contract."""
        if self.valid_keys:
            if isinstance(raw_name, str) and raw_name in self.valid_keys:
                return raw_name
            no_alias = normalize_allele_name(
                raw_name, raise_on_error=False, use_allele_aliases=False)
            if no_alias is not None and no_alias in self.valid_keys:
                return no_alias
        normalized = normalize_allele_name(
            raw_name, raise_on_error=raise_on_error)
        if normalized is None:
            return None
        if self.valid_keys and normalized in self.valid_keys:
            return normalized
        return self.reverse_alias_map().get(normalized, normalized)

    def resolve_to_key(self, raw_name):
        """Strict resolution: a key in ``valid_keys``, or None.

        Drops the best-effort fallback of :meth:`resolve` — an unsupported or
        unparseable name both return None.
        """
        resolved = self.resolve(raw_name, raise_on_error=False)
        if self.valid_keys and resolved in self.valid_keys:
            return resolved
        return None


def canonicalize_allele_series(alleles, valid_keys, log_label="alleles"):
    """Map allele names to canonical keys (no-alias-first), strictly.

    Returns a list parallel to ``alleles`` with each name resolved to a key in
    ``valid_keys``, or None when it resolves to no key (so the row can be
    dropped). Memoizes per unique input, so it is cheap over a long training
    column with few distinct alleles, and the reverse alias map is built lazily
    (only if some name is a current-name request for a retired key) — so
    already-canonical data never pays the ~O(len(valid_keys)) scan. Logs a
    sample of names that did not resolve. Use this for training ingestion.
    """
    resolver = AlleleKeyResolver(set(valid_keys))  # alias map built lazily
    resolved = {}
    dropped = []

    def _resolve(name):
        if name not in resolved:
            key = resolver.resolve_to_key(name)  # key, or None to drop
            resolved[name] = key
            if key is None:
                dropped.append(name)
        return resolved[name]

    out = [_resolve(a) for a in alleles]
    if dropped:
        sample = ", ".join(map(str, dropped[:5])) + (
            ", ..." if len(dropped) > 5 else "")
        logging.warning(
            "Dropping %d %s that resolve to no supported allele key: %s",
            len(dropped), log_label, sample)
    return out


_pytorch_backend = "auto"
_PYTORCH_BACKEND_ALIASES = {
    "default": "auto",
}
_VALID_PYTORCH_BACKENDS = ("auto", "gpu", "mps", "cpu")


def normalize_pytorch_backend(backend):
    """
    Normalize a requested backend name and validate it.

    Parameters
    ----------
    backend : str or None

    Returns
    -------
    str or None
    """
    if backend is None:
        return None
    backend = _PYTORCH_BACKEND_ALIASES.get(backend, backend)
    if backend not in _VALID_PYTORCH_BACKENDS:
        raise ValueError(
            "Invalid backend %r. Expected one of: %s" % (
                backend,
                ", ".join(_VALID_PYTORCH_BACKENDS),
            )
        )
    return backend


def configure_pytorch(backend=None, gpu_device_nums=None, num_threads=None):
    """
    Configure PyTorch device backend and threading.

    Can be called multiple times. Each call updates the settings provided.

    Parameters
    ----------
    backend : str, optional
        Device backend: "auto", "gpu", "mps", or "cpu".
        "auto" selects the best available device (GPU > MPS > CPU).
    gpu_device_nums : list of str or int, optional
        CUDA device identifiers to expose via CUDA_VISIBLE_DEVICES. An empty
        list hides CUDA entirely for the current process.
    num_threads : int, optional
        Number of threads for PyTorch operations
    """
    global _pytorch_backend

    if backend is not None:
        _pytorch_backend = normalize_pytorch_backend(backend)

    if gpu_device_nums is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, gpu_device_nums))

    if num_threads:
        import torch
        torch.set_num_threads(num_threads)


def get_pytorch_device():
    """
    Get the PyTorch device based on the backend set by ``configure_pytorch``.

    Returns
    -------
    torch.device
    """
    import torch

    backend = _pytorch_backend

    if backend == "gpu":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Backend 'gpu' requested but CUDA is not available")
        return torch.device('cuda')
    elif backend == "mps":
        if not (hasattr(torch.backends, 'mps') and
                torch.backends.mps.is_available()):
            raise RuntimeError(
                "Backend 'mps' requested but MPS is not available")
        return torch.device('mps')
    elif backend == "cpu":
        return torch.device('cpu')
    else:
        # auto: GPU > MPS > CPU
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif (hasattr(torch.backends, 'mps') and
              torch.backends.mps.is_available()):
            return torch.device('mps')
        else:
            return torch.device('cpu')


def configure_logging(verbose=False):
    """
    Configure logging module using defaults.

    Parameters
    ----------
    verbose : boolean
        If true, output will be at level DEBUG, otherwise, INFO.
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s.%(msecs)d %(levelname)s %(module)s - %(funcName)s:"
        " %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stderr,
        level=level,
    )



def amino_acid_distribution(peptides, smoothing=0.0):
    """
    Compute the fraction of each amino acid across a collection of peptides.

    Parameters
    ----------
    peptides : list of string
    smoothing : float, optional
        Small number (e.g. 0.01) to add to all amino acid fractions. The higher
        the number the more uniform the distribution.

    Returns
    -------
    pandas.Series indexed by amino acids
    """
    counts: collections.Counter[str] = collections.Counter()
    for peptide in peptides:
        counts.update(peptide)
    aa_counts = pandas.Series(counts, dtype=float)
    normalized = aa_counts / aa_counts.sum()
    if smoothing:
        normalized += smoothing
        normalized /= normalized.sum()
    return normalized


def random_peptides(num, length=9, distribution=None, rng=None):
    """
    Generate random peptides (kmers).

    Parameters
    ----------
    num : int
        Number of peptides to return

    length : int
        Length of each peptide

    distribution : pandas.Series
        Maps 1-letter amino acid abbreviations to
        probabilities. If not specified a uniform
        distribution is used.

    rng : numpy.random.Generator, optional
        If provided, peptides are sampled from this generator instead of the
        global ``numpy.random`` state. Used by callers that need deterministic
        peptide generation, such as pre-generated random-negative pools. When
        None the global state is used, preserving legacy call-site semantics.

    Returns
    -------
    list of string

    """
    if num == 0:
        return []
    if distribution is None:
        distribution = pandas.Series(1, index=sorted(amino_acid.COMMON_AMINO_ACIDS))
        distribution /= distribution.sum()

    if rng is None:
        sampled = numpy.random.choice(
            distribution.index.to_numpy(),
            p=distribution.to_numpy(),
            size=(int(num), int(length)),
        )
    else:
        sampled = rng.choice(
            distribution.index.to_numpy(),
            p=distribution.values,
            size=(int(num), int(length)),
        )
    return ["".join(peptide_sequence) for peptide_sequence in sampled]


def positional_frequency_matrix(peptides):
    """
    Given a set of peptides, calculate a length x amino acids frequency matrix.

    Parameters
    ----------
    peptides : list of string
        All of same length

    Returns
    -------
    pandas.DataFrame
        Index is position, columns are amino acids
    """
    length = len(peptides[0])
    assert all(len(peptide) == length for peptide in peptides)
    counts = pandas.DataFrame(
        index=[a for a in amino_acid.BLOSUM62_MATRIX.index if a != "X"],
        columns=numpy.arange(1, length + 1),
    )
    for i in range(length):
        counts[i + 1] = pandas.Series([p[i] for p in peptides]).value_counts()
    result = (counts / len(peptides)).fillna(0.0).T
    result.index.name = "position"
    return result


def save_weights(weights_list, filename):
    """
    Save model weights to the given filename using numpy's ".npz" format.

    Parameters
    ----------
    weights_list : list of numpy array

    filename : string
    """
    numpy.savez(
        filename, **dict((("array_%d" % i), w) for (i, w) in enumerate(weights_list))
    )


def load_weights(filename):
    """
    Restore model weights from the given filename, which should have been
    created with `save_weights`.

    Parameters
    ----------
    filename : string

    Returns
    -------
    list of array
    """
    with numpy.load(filename) as loaded:
        weights = [loaded["array_%d" % i] for i in range(len(loaded.keys()))]
    return weights


class NumpyJSONEncoder(json.JSONEncoder):
    """
    JSON encoder (used with json module) that can handle numpy arrays.
    """

    def default(self, o):
        if isinstance(o, numpy.integer):
            return int(o)
        elif isinstance(o, numpy.floating):
            return float(o)
        elif isinstance(o, numpy.bool_):
            return bool(o)
        if isinstance(o, numpy.ndarray):
            return o.tolist()
        return json.JSONEncoder.default(self, o)


_GENERATE_SH_TEMPLATE = """\
#!/usr/bin/env bash
# Auto-generated by mhcflurry {version} on {timestamp}.
#
# Run this script with no arguments to produce a tar.gz snapshot of
# the artifact directory it lives in:
#
#     bash {filename}
#
# Pass `regenerate` as the first argument to re-run the originating
# mhcflurry command (which recreates the directory) and then snapshot:
#
#     bash {filename} regenerate
#
# The originating command is recorded in ORIGINAL_COMMAND below; paths
# inside it may need adjustment if you run from a different machine.
set -euo pipefail
HERE="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
NAME="$(basename "$HERE")"
PARENT="$(dirname "$HERE")"

ORIGINAL_CWD={cwd}
ORIGINAL_COMMAND=(
    {cmd}
)

if [ "${{1:-}}" = "regenerate" ]; then
    # Safety checks before destroying the artifact dir:
    #   * $HERE must resolve to a directory we own,
    #   * not be the filesystem root or $HOME,
    #   * and contain the {filename} we are running -- the canonical
    #     marker that this dir was produced by mhcflurry. Without these
    #     checks, a user re-running {filename} from inside an already-
    #     replaced mountpoint, or with $HERE corrupted by a path edit,
    #     could rm -rf an unrelated tree.
    if [ -z "$HERE" ] || [ "$HERE" = "/" ] || [ "$HERE" = "$HOME" ]; then
        echo "regenerate: refusing to rm -rf suspicious path: $HERE" >&2
        exit 1
    fi
    if [ ! -d "$HERE" ] || [ ! -O "$HERE" ]; then
        echo "regenerate: $HERE is not a directory we own" >&2
        exit 1
    fi
    if [ ! -f "$HERE/{filename}" ]; then
        echo "regenerate: {filename} missing in $HERE -- refusing" >&2
        exit 1
    fi
    cd "$ORIGINAL_CWD"
    rm -rf "$HERE"
    "${{ORIGINAL_COMMAND[@]}}"
fi

TARBALL="$PARENT/$NAME.tar.gz"
echo "Snapshotting $HERE -> $TARBALL ..."
tar czf "$TARBALL" -C "$PARENT" "$NAME"
echo "Snapshot complete: $TARBALL"
"""

_GENERATE_SH_IN_PLACE_TEMPLATE = """\
#!/usr/bin/env bash
# Auto-generated by mhcflurry {version} on {timestamp}.
#
# Run this script with no arguments to produce a tar.gz snapshot of
# the artifact directory it lives in:
#
#     bash {filename}
#
# Pass `regenerate` as the first argument to re-run the originating
# in-place mhcflurry command (updating this directory without deleting it)
# and then snapshot:
#
#     bash {filename} regenerate
#
# The originating command is recorded in ORIGINAL_COMMAND below; paths
# inside it may need adjustment if you run from a different machine.
set -euo pipefail
HERE="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
NAME="$(basename "$HERE")"
PARENT="$(dirname "$HERE")"

ORIGINAL_CWD={cwd}
ORIGINAL_COMMAND=(
    {cmd}
)

if [ "${{1:-}}" = "regenerate" ]; then
    if [ ! -d "$HERE" ] || [ ! -f "$HERE/{filename}" ]; then
        echo "regenerate: {filename} missing in $HERE -- refusing" >&2
        exit 1
    fi
    cd "$ORIGINAL_CWD"
    "${{ORIGINAL_COMMAND[@]}}"
fi

TARBALL="$PARENT/$NAME.tar.gz"
echo "Snapshotting $HERE -> $TARBALL ..."
tar czf "$TARBALL" -C "$PARENT" "$NAME"
echo "Snapshot complete: $TARBALL"
"""


def write_generate_sh(
        out_dir,
        argv=None,
        mhcflurry_version=None,
        filename="GENERATE.sh",
        in_place=False):
    """
    Write a reproduction/snapshot shell script in ``out_dir``.

    Called by artifact-producing CLIs (train/select/calibrate) so each output
    directory ships a one-liner snapshot script. In-place commands (such as
    percentile-rank calibration) should pass a separate ``filename`` (e.g.
    ``GENERATE_CALIBRATE.sh``) and ``in_place=True`` so they neither overwrite
    the originating ``GENERATE.sh`` nor delete the artifact directory on
    ``regenerate``.

    Parameters
    ----------
    out_dir : str
        Directory to write the script into. Created by the caller.
    argv : list of str, optional
        Command-line invocation to record. Defaults to ``sys.argv``.
    mhcflurry_version : str, optional
        Version string for the audit comment. Defaults to current.
    filename : str, optional
        Script filename inside ``out_dir``. Defaults to ``"GENERATE.sh"``.
    in_place : bool, optional
        When True, ``regenerate`` re-runs ``ORIGINAL_COMMAND`` without
        removing ``out_dir`` first. Defaults to False.

    Returns
    -------
    str
        Absolute path to the script that was written.
    """
    if not filename or os.path.basename(filename) != filename:
        raise ValueError("Expected a bare script filename, got %r" % (filename,))
    if argv is None:
        argv = list(sys.argv)
    if mhcflurry_version is None:
        try:
            from mhcflurry.version import __version__ as mhcflurry_version
        except Exception:
            mhcflurry_version = "unknown"

    timestamp = datetime.datetime.now().isoformat(timespec="seconds")
    cmd_lines = " \\\n    ".join(shlex.quote(a) for a in argv)
    cwd = shlex.quote(os.getcwd())

    template = (
        _GENERATE_SH_IN_PLACE_TEMPLATE if in_place else _GENERATE_SH_TEMPLATE
    )
    contents = template.format(
        version=mhcflurry_version,
        timestamp=timestamp,
        filename=filename,
        cwd=cwd,
        cmd=cmd_lines,
    )
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    with open(path, "w") as f:
        f.write(contents)
    os.chmod(path, 0o755)
    return path
