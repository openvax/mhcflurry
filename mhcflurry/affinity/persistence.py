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

"""Persistence helpers for class I affinity predictors."""

import collections
import csv
import json
import logging
import sys
from collections.abc import MutableMapping
from functools import cached_property, partial
from pathlib import Path
from os import makedirs, mkdir
from os.path import abspath, commonpath, dirname, exists, join, realpath, relpath

import pandas
from mhcgnomes import parse, parse_gene_class

from ..class1_encoding import peptide_sequences_to_network_input
from ..common import load_weights, normalize_allele_name, save_weights
from ..downloads import (
    get_default_class1_models_dir,
    get_default_class1_presentation_models_dir,
)
from ..encodable_sequences import EncodingError
from ..percentile_calibration import (
    decode_percent_rank_entry, percent_rank_source, read_percent_rank_entries,
    save_percent_rank_transforms,
)
from ..pseudosequences import (
    LEGACY_ALLELE_SEQUENCES_FILENAME,
    pseudosequence_filename_candidates,
    pseudosequence_filename_for_mapping,
)
from ..model_provenance import write_info_txt


# The public 2.2.0 model artifact contains this malformed spelling of the
# official Caja-PS2*01 processed-pseudogene allele. Keep only this exact
# artifact compatibility case until pirl-unc/mhcgnomes#88 supplies the
# ontology property and, if appropriate, the historical alias. Do not infer
# pseudogene status from a ``PS`` substring.
_LEGACY_NON_PREDICTOR_PSEUDOSEQUENCE_KEYS = frozenset({"Caja-PS*02:01"})
_CHECKPOINT_POLICIES = ("terminal", "best")


def _checkpoint_manifest_column(policy):
    """Return the manifest column containing a checkpoint's relative path."""
    return "checkpoint_%s_weights" % policy


def _parse_mhc_name(raw_name, only_class1):
    """Parse an MHC name with mhcgnomes, returning None on failure."""
    return parse(
        str(raw_name),
        only_class1=only_class1,
        infer_class2_pairing=False,
        collapse_singleton_haplotypes=True,
        collapse_singleton_serotypes=True,
        raise_on_error=False,
    )


def _is_non_predictor_pseudosequence(name):
    """Return true for known non-class-I predictor pseudosequence rows."""
    parsed_any_class = _parse_mhc_name(name, only_class1=False)
    if parsed_any_class is None:
        gene_class = parse_gene_class(str(name), raise_on_error=False)
        if gene_class is not None:
            # Use mhcgnomes' lenient, species-aware classification for names
            # outside its strict allele ontology, including DAA/DAB/DR-family
            # class-II genes and known non-MHC helper genes.
            return gene_class.is_class2 or gene_class.non_mhc

        return str(name) in _LEGACY_NON_PREDICTOR_PSEUDOSEQUENCE_KEYS

    parsed_class1 = _parse_mhc_name(name, only_class1=True)
    if parsed_class1 is None:
        # Known non-class-I MHC names such as class II and TAP entries do not
        # belong in a class-I predictor.
        return True

    gene_name = getattr(parsed_class1, "gene_name", None)
    return (
        gene_name in {"HFE", "MICA", "MICB"}
        or getattr(parsed_class1, "is_pseudogene", False)
        or parsed_class1.annotation_null
        or parsed_class1.annotation_questionable
    )


def save_predictor(predictor, models_dir, model_names_to_write=None, write_metadata=True):
    """
    Serialize the predictor to a directory on disk. If the directory does
    not exist it will be created.

    The serialization format consists of a file called "manifest.csv" with
    the configurations of each Class1NeuralNetwork, along with per-network
    files giving the model weights. If there are pan-allele predictors in
    the ensemble, the pseudosequences are also stored in the
    directory. There is also a small file "info.txt" with basic metadata:
    the save time, user and host (not the original training time).

    Parameters
    ----------
    predictor : Class1AffinityPredictor
        Predictor to serialize.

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
    full_save = model_names_to_write is None
    if full_save:
        model_names_to_write = list(predictor.manifest_df.model_name.values)
        write_model_artifacts = True
    else:
        model_names_to_write = list(model_names_to_write)
        write_model_artifacts = len(model_names_to_write) > 0

    if write_model_artifacts:
        predictor.check_consistency()

    if not exists(models_dir):
        mkdir(models_dir)

    if write_model_artifacts:
        sub_manifest_df = predictor.manifest_df.loc[
            predictor.manifest_df.model_name.isin(model_names_to_write)
        ].copy()

        # Network JSON configs may have changed since the models were added,
        # for example due to changes to the allele representation layer.
        # So we update the JSON configs here also.
        updated_network_config_jsons = []
        for (_, row) in sub_manifest_df.iterrows():
            updated_network_config_jsons.append(
                json.dumps(row.model.get_config()))
            weights_path = predictor.weights_path(models_dir, row.model_name)
            save_weights(row.model.weights_for_serialization(), weights_path)
            logging.info("Wrote: %s", weights_path)

            # A refit may discard one or both previously retained policies.
            # Never leave references to sidecars from the previous fit.
            for policy in ("terminal", "best"):
                column = _checkpoint_manifest_column(policy)
                if column in predictor.manifest_df.columns:
                    predictor.manifest_df.at[row.name, column] = None
            for policy in row.model.available_checkpoint_policies():
                checkpoint_path = predictor.checkpoint_weights_path(
                    models_dir, row.model_name, policy)
                makedirs(dirname(checkpoint_path), exist_ok=True)
                checkpoint_weights = row.model.get_checkpoint_weights(policy)
                save_weights(checkpoint_weights, checkpoint_path)
                column = _checkpoint_manifest_column(policy)
                if column not in predictor.manifest_df.columns:
                    predictor.manifest_df[column] = None
                if predictor.manifest_df[column].dtype != object:
                    predictor.manifest_df[column] = predictor.manifest_df[column].astype(object)
                predictor.manifest_df.at[row.name, column] = relpath(
                    checkpoint_path, models_dir)
                row.model.set_checkpoint_weights_loader(
                    policy,
                    partial(load_weights, abspath(checkpoint_path)),
                    weight_path=abspath(checkpoint_path),
                )
                logging.info("Wrote: %s", checkpoint_path)
        sub_manifest_df["config_json"] = updated_network_config_jsons
        predictor.manifest_df.loc[
            sub_manifest_df.index,
            "config_json"
        ] = updated_network_config_jsons

        write_manifest_df = predictor.manifest_df[[
            c for c in predictor.manifest_df.columns if c != "model"
        ]]
        manifest_path = join(models_dir, "manifest.csv")
        write_manifest_df.to_csv(manifest_path, index=False)
        logging.info("Wrote: %s", manifest_path)

        if write_metadata:
            write_info_txt(models_dir)

        # Save pseudosequences. New artifacts get an explicit
        # pseudosequences.<source>.<length>aa.csv filename while still
        # writing allele_sequences.csv for older MHCflurry releases and
        # external tooling.
        if predictor.allele_to_sequence is not None:
            allele_to_sequence_df = pandas.DataFrame(
                list(predictor.allele_to_sequence.items()),
                columns=['allele', 'sequence']
            )
            legacy_path = join(models_dir, LEGACY_ALLELE_SEQUENCES_FILENAME)
            allele_to_sequence_df.to_csv(legacy_path, index=False)
            logging.info("Wrote: %s", legacy_path)

            pseudosequences_filename = (
                pseudosequence_filename_for_mapping(
                    predictor.allele_to_sequence))
            if pseudosequences_filename is not None:
                pseudosequences_path = join(
                    models_dir, pseudosequences_filename)
                pseudosequences_df = pandas.DataFrame(
                    list(predictor.allele_to_sequence.items()),
                    columns=['allele', 'pseudosequence'])
                pseudosequences_df.to_csv(
                    pseudosequences_path, index=False)
                logging.info("Wrote: %s", pseudosequences_path)
            else:
                logging.info(
                    "Pseudosequences have mixed or unknown lengths; "
                    "skipping explicit pseudosequences.*.*aa.csv alias.")

    if write_metadata and predictor.metadata_dataframes:
        for (name, df) in predictor.metadata_dataframes.items():
            metadata_df_path = join(models_dir, "%s.csv.bz2" % name)
            df.to_csv(metadata_df_path, index=False, compression="bz2")

    save_percent_rank_transforms(models_dir, predictor.allele_to_percent_rank_transform)

    optimization_path = Path(models_dir) / "optimization_info.json"
    if write_model_artifacts and predictor.optimization_info:
        with optimization_path.open("w") as fd:
            json.dump(predictor.optimization_info, fd, indent=4)
    elif full_save:
        optimization_path.unlink(missing_ok=True)
    predictor.models_dir = abspath(models_dir)


def _resolve_affinity_models_dir(models_dir):
    """Return the affinity predictor directory for an affinity or presentation bundle."""
    if exists(join(models_dir, "weights.csv")):
        return join(models_dir, "affinity_predictor")
    return models_dir


def _load_allele_sequences(models_dir, build_alias_map=True):
    """Load and normalize pseudosequences from a saved affinity predictor directory.

    Returns ``(allele_to_sequence, allele_to_canonical)`` where
    ``allele_to_sequence`` is ``None`` when no pseudosequence file is present.
    """
    return _normalize_allele_sequences(_read_allele_sequences(models_dir), build_alias_map)


def _read_allele_sequences(models_dir):
    candidates = pseudosequence_filename_candidates(models_dir)
    if not candidates:
        return None
    return pandas.read_csv(
        join(models_dir, candidates[0]), index_col=0).iloc[:, 0].to_dict()


def _normalize_allele_sequences(allele_to_sequence, build_alias_map=True):
    allele_to_canonical = {}
    if allele_to_sequence is not None:
        # Re-normalize allele names. We first try without IMGT allele
        # aliases to preserve current nomenclature. If the parse fails
        # or the pseudosequence contains unknown (X) positions, we
        # retry with aliases — retired allele names like B*44:01 (an
        # IMGT error reassigned to B*44:02 in 1994) often have
        # incomplete pseudosequences, and the alias target may have a
        # complete one. Keys that mhcgnomes cannot parse are omitted: keeping
        # them would make supported_alleles advertise a value that the public
        # prediction API cannot canonicalize back to that key.
        renormalized = {}
        skipped_non_class1 = []
        skipped_unparseable = []
        for (name, value) in allele_to_sequence.items():
            normalized = normalize_allele_name(
                name, raise_on_error=False, use_allele_aliases=False)
            if normalized is None or "X" in value:
                alias_normalized = normalize_allele_name(
                    name, raise_on_error=False, use_allele_aliases=True)
                if alias_normalized is not None:
                    normalized = alias_normalized
            if normalized is None:
                # Detect class II, TAP, and pseudogene entries. Unknown raw
                # keys are also unusable because prediction inputs cannot be
                # canonicalized to them.
                if _is_non_predictor_pseudosequence(name):
                    skipped_non_class1.append(str(name))
                else:
                    skipped_unparseable.append(str(name))
                continue
            if normalized in renormalized and name != normalized:
                existing = renormalized[normalized]
                if value.count("X") < existing.count("X"):
                    renormalized[normalized] = value
                continue
            renormalized[normalized] = value
        allele_to_sequence = renormalized
        if skipped_non_class1:
            logging.debug(
                "Skipped %d non-class-I entries from pseudosequence "
                "file (class II / TAP / pseudogene with incomplete "
                "pseudosequences): %s",
                len(skipped_non_class1),
                ", ".join(sorted(skipped_non_class1)[:10])
                + (" ..." if len(skipped_non_class1) > 10 else ""))
        if skipped_unparseable:
            logging.debug(
                "Skipped %d unparseable pseudosequence allele key(s) that "
                "cannot be resolved by the predictor API: %s",
                len(skipped_unparseable),
                ", ".join(sorted(skipped_unparseable)[:10])
                + (" ..." if len(skipped_unparseable) > 10 else ""))

        if build_alias_map:
            # Map mhcgnomes-aliased forms back to pseudosequence keys.
            # e.g. Mamu-A1*007:01 -> Mamu-A*07:01
            for canonical_name in allele_to_sequence:
                aliased = normalize_allele_name(
                    canonical_name, raise_on_error=False,
                    use_allele_aliases=True)
                if (aliased is not None and aliased != canonical_name
                        and aliased not in allele_to_sequence):
                    allele_to_canonical[aliased] = canonical_name

    return allele_to_sequence, allele_to_canonical


class PanAlleleTable:
    """A pan-only manifest needs no allele lookups until prediction."""

    def __init__(self, raw):
        self.raw = raw
        self.verified = {}

    def exact_key(self, name):
        # An exact, complete canonical row always wins the collision rules
        # above. Anything else (including X, aliases and misses) needs the
        # original whole-table normalization and reverse lookup.
        if not isinstance(name, str):
            return False
        if name in self.verified:
            return True
        sequence = self.raw.get(name)
        if (sequence is not None and "X" not in sequence and
                normalize_allele_name(
                    name, raise_on_error=False, use_allele_aliases=False) == name):
            self.verified[name] = sequence
            return True
        return False

    @cached_property
    def normalized(self):
        return _normalize_allele_sequences(self.raw)


class AffinityPercentRanks(MutableMapping):
    """Lazily decode affinity ranks, retaining the mutable mapping API."""

    def __init__(self, source, table, aliases):
        self.source = source
        self.table = table
        self.aliases = aliases
        self.decoded = {}
        self._canonical = False

    @cached_property
    def entries(self):
        entries = read_percent_rank_entries(self.source)
        self.source = None
        return entries

    def _ensure_keys(self):
        if self._canonical:
            return
        aliases = self.table.normalized[1] if self.table is not None else self.aliases
        canonical = {}
        for name, entry in self.entries.items():
            normalized = normalize_allele_name(name, raise_on_error=False) or name
            key = aliases.get(normalized, normalized)
            if key not in canonical or name == key:
                canonical[key] = entry
        self.entries = canonical
        self.table = None
        self.aliases = {}
        self._canonical = True

    def __bool__(self):
        return bool(self.entries)

    def __len__(self):
        self._ensure_keys()
        return len(self.entries)

    def __iter__(self):
        self._ensure_keys()
        return iter(self.entries)

    def __contains__(self, key):
        if not self._canonical and key not in self.decoded:
            # A canonical calibration wins over any aliased spelling. A
            # verified sequence key cannot be a reverse alias.
            if not (key in self.entries and self.table is not None
                    and self.table.exact_key(key)
                    and normalize_allele_name(key, raise_on_error=False) == key):
                self._ensure_keys()
        return key in self.entries

    def __getitem__(self, key):
        if key not in self.decoded:
            if key not in self:
                raise KeyError(key)
            self.decoded[key] = decode_percent_rank_entry(self.entries[key])
            self.entries[key] = None
        return self.decoded[key]

    def __setitem__(self, key, value):
        self._ensure_keys()
        self.entries[key] = None
        self.decoded[key] = value

    def __delitem__(self, key):
        self._ensure_keys()
        del self.entries[key]
        self.decoded.pop(key, None)

    def copy(self):
        return dict(self)


def _read_manifest_rows(manifest_path):
    """Read manifest.csv rows without hitting Python's 128 KB CSV field limit."""
    previous_limit = csv.field_size_limit()
    try:
        try:
            csv.field_size_limit(sys.maxsize)
        except OverflowError:
            csv.field_size_limit(2 ** 31 - 1)
        with open(manifest_path, newline="") as fd:
            return list(csv.DictReader(fd))
    finally:
        csv.field_size_limit(previous_limit)


def read_supported_alleles(models_dir):
    """Read supported alleles from a predictor directory without loading weights or torch."""
    affinity_dir = _resolve_affinity_models_dir(models_dir)
    rows = _read_manifest_rows(join(affinity_dir, "manifest.csv"))
    allele_specific = {
        row["allele"]
        for row in rows
        if row.get("allele") and row["allele"] != "pan-class1"
    }
    allele_to_sequence, allele_to_canonical = _load_allele_sequences(
        affinity_dir, build_alias_map=bool(allele_specific))

    def to_canonical(raw_name):
        normalized = normalize_allele_name(raw_name, raise_on_error=False) or raw_name
        return allele_to_canonical.get(normalized, normalized)

    result = {to_canonical(allele) for allele in allele_specific}
    if allele_to_sequence:
        result.update(allele_to_sequence)
    return sorted(result)


def read_supported_peptide_lengths(models_dir):
    """Read supported ``(min_len, max_len)`` from a predictor directory without loading weights or torch."""
    affinity_dir = _resolve_affinity_models_dir(models_dir)
    rows = _read_manifest_rows(join(affinity_dir, "manifest.csv"))
    unique_configs = {
        row["config_json"]
        for row in rows
        if row.get("config_json")
    }
    length_ranges = set()
    for config_json in unique_configs:
        config = json.loads(config_json)
        peptide_encoding = config["hyperparameters"]["peptide_encoding"]
        try:
            peptide_sequences_to_network_input([""], peptide_encoding=peptide_encoding)
        except EncodingError as error:
            length_ranges.add(error.supported_peptide_lengths)
        else:
            raise RuntimeError("peptide_sequences_to_network_input did not raise")
    return (
        max(lower for (lower, upper) in length_ranges),
        min(upper for (lower, upper) in length_ranges),
    )


def load_predictor(
        predictor_class,
        models_dir=None,
        max_models=None,
        optimization_level=None,
        optimization_level_default=None):
    """
    Deserialize a predictor from a directory on disk.

    Parameters
    ----------
    predictor_class : type
        Predictor class to instantiate.

    models_dir : string
        Path to directory. If unspecified the default downloaded models are
        used.

    max_models : int, optional
        Maximum number of `Class1NeuralNetwork` instances to load

    optimization_level : int or None
        If >0, model optimization will be attempted. When None, use
        optimization_level_default supplied by the public loader.

    optimization_level_default : int or None
        Fallback supplied by the public loader when no explicit level is set.
        That loader reads MHCFLURRY_OPTIMIZATION_LEVEL with a default of 1.

    Returns
    -------
    `Class1AffinityPredictor` instance
    """
    from ..class1_neural_network import Class1NeuralNetwork

    if models_dir is None:
        try:
            models_dir = get_default_class1_models_dir()
        except RuntimeError as e:
            # Fall back to the affinity predictor embedded in the default
            # presentation bundle when standalone models_class1_pan is absent.
            try:
                candidate = join(
                    get_default_class1_presentation_models_dir(),
                    "affinity_predictor")
            except (RuntimeError, IOError):
                raise e
            if not exists(join(candidate, "manifest.csv")):
                raise e
            models_dir = candidate

    if optimization_level is None:
        optimization_level = optimization_level_default

    manifest_path = join(models_dir, "manifest.csv")
    manifest_df = pandas.read_csv(manifest_path, nrows=max_models)

    # Mixed manifests need the full reverse map to index their models.
    raw = _read_allele_sequences(models_dir)
    table = None
    if raw and len(manifest_df) and (manifest_df.allele == "pan-class1").all():
        table = PanAlleleTable(raw)
        allele_to_sequence, allele_to_canonical = table, {}
    else:
        allele_to_sequence, allele_to_canonical = _normalize_allele_sequences(raw)

    def to_canonical(raw_name):
        """Normalize a raw allele name to its canonical pseudosequence key."""
        n = normalize_allele_name(raw_name, raise_on_error=False) or raw_name
        return allele_to_canonical.get(n, n)

    # ----- Load manifest -----
    allele_to_allele_specific_models = collections.defaultdict(list)
    class1_pan_allele_models = []
    all_models = []
    for row in manifest_df.to_dict("records"):
        weights_filename = predictor_class.weights_path(
            models_dir, row["model_name"])
        config = json.loads(row["config_json"])

        model = Class1NeuralNetwork.from_config(
            config,
            weights_loader=partial(load_weights, abspath(weights_filename)),
            weight_paths=abspath(weights_filename))
        for policy in _CHECKPOINT_POLICIES:
            column = _checkpoint_manifest_column(policy)
            if column not in manifest_df.columns or pandas.isna(row.get(column)):
                continue
            relative_checkpoint_path = str(row[column])
            checkpoint_path = realpath(join(
                models_dir, relative_checkpoint_path))
            models_dir_absolute = realpath(models_dir)
            if commonpath((checkpoint_path, models_dir_absolute)) != (
                    models_dir_absolute):
                raise ValueError(
                    "Checkpoint path escapes predictor directory: %s" %
                    relative_checkpoint_path)
            if not exists(checkpoint_path):
                raise IOError(
                    "Missing retained %s checkpoint for %s: %s" % (
                        policy, row["model_name"], checkpoint_path))
            model.set_checkpoint_weights_loader(
                policy,
                partial(load_weights, checkpoint_path),
                weight_path=checkpoint_path,
            )
        if row["allele"] == "pan-class1":
            class1_pan_allele_models.append(model)
        else:
            allele_to_allele_specific_models[
                to_canonical(row["allele"])].append(model)
        all_models.append(model)

    manifest_df["model"] = all_models

    source = percent_rank_source(models_dir)
    ranks = AffinityPercentRanks(source, table, allele_to_canonical) if source else {}

    logging.info(
        "Loaded %d class1 pan allele predictors, %d pseudosequence rows "
        "and %d allele specific models: %s",
        len(class1_pan_allele_models),
        len(raw or {}),
        sum(len(v) for v in allele_to_allele_specific_models.values()),
        ", ".join(
            "%s (%d)" % (allele, len(v))
            for (allele, v)
            in sorted(allele_to_allele_specific_models.items())))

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

    optimization_info = None
    try:
        optimization_info_path = join(models_dir, "optimization_info.json")
        with open(optimization_info_path) as fd:
            optimization_info = json.load(fd)
    except OSError:
        pass

    result = predictor_class(
        allele_to_allele_specific_models=allele_to_allele_specific_models,
        class1_pan_allele_models=class1_pan_allele_models,
        allele_to_sequence=allele_to_sequence,
        manifest_df=manifest_df,
        allele_to_percent_rank_transform=ranks,
        provenance_string=provenance_string,
        optimization_info=optimization_info,
        models_dir=abspath(models_dir),
    )
    if table is None:
        result.allele_to_canonical = allele_to_canonical
    if optimization_level is not None and optimization_level >= 1:
        optimized = result.optimize()
        logging.info(
            "Model optimization %s",
            "succeeded" if optimized else "not supported for these models")
    return result
