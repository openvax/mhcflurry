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

"""Frozen Hitlist bundle verification, task-specific adapters, and lineage audits.

Implements the prospective 3.x training-input contract (openvax/mhcflurry#494)
without depending on the locally installed ``hitlist`` package version:

- Verifies frozen bundle manifests (schema version, artifact SHA-256 digests
  and byte sizes, producer version, effective filters, and explicit freshness
  status) before reading training inputs.
- Provides distinct ``affinity``, ``processing``, and ``presentation`` adapters
  that preserve assay endpoints (distinguishing ``IC50``, ``KD``, and
  ``stability``), ``nM`` units, censoring inequalities, monoallelic vs.
  multiallelic evidence, proteome mapping alternatives vs. independent
  observations, scoped detectability evidence, and observation/contributor/
  donor/specimen/origin lineage.
- Freezes partition membership and audits both peptide disjointness and
  biological independence, retaining incomplete lineage as an explicit limit
  rather than certifying specimen independence from peptide disjointness.
"""

import collections
import dataclasses
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy
import pandas

from .common import normalize_sequence_resolved_allele_name
from .experiment_archive import sha256_file


SUPPORTED_BUNDLE_SCHEMA_VERSION = 1

REQUIRED_BUNDLE_FILES: Mapping[str, str] = {
    "training": "training.parquet",
    "identities": "identities.parquet",
    "contributors": "contributors.parquet",
    "lineage": "lineage.json",
}

CANONICAL_PEPTIDE_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")

MOLAR_AFFINITY_ENDPOINTS = frozenset({"IC50", "KD", "EC50"})
STABILITY_ENDPOINTS = frozenset({"stability", "stability_t_half", "stability_tm", "t_half", "tm"})
VALID_INEQUALITIES = frozenset({"=", "<", ">"})
BULK_ABSENCE_DETECTABILITY_STATUSES = frozenset({
    "bulk_absent",
    "not_observed_bulk",
    "absent_in_bulk",
})

LINEAGE_IDENTITY_COLUMNS: tuple[str, ...] = (
    "evidence_row_id",
    "evidence_source_id",
    "evidence_kind",
    "provenance_id",
    "provenance_status",
    "contributor_resolution",
    "contributor_pmids",
    "contributor_study_status",
    "pmid",
    "condition_id",
    "sample_id",
    "sample_attribution",
    "attributed_sample_label",
    "assay_iri",
    "reference_iri",
    "assay_method",
    "assay_preparation",
    "apm_context",
    "acquisition_context",
    "donor_ids",
    "donor_status",
    "specimen_ids",
    "specimen_status",
    "origin_ids",
    "origin_status",
)

_QUALITATIVE_TO_AFFINITY_NM = {
    "Negative": (5000.0, ">"),
    "Positive": (100.0, "<"),
    "Positive-High": (100.0, "<"),
    "Positive-Intermediate": (1000.0, "<"),
    "Positive-Low": (5000.0, "<"),
}


@dataclasses.dataclass(frozen=True)
class HitlistBundleMetadata:
    """Verified metadata extracted from a frozen Hitlist bundle manifest."""

    bundle_dir: Path
    manifest_sha256: str
    schema_version: int
    hitlist_version: str
    dependency_versions: dict[str, str]
    training_options: dict[str, Any]
    split_policy: str
    input_validation: dict[str, Any]
    artifacts: dict[str, dict[str, Any]]
    coverage: dict[str, Any]
    n_rows: int


@dataclasses.dataclass(frozen=True)
class AdaptedTaskDataset:
    """Task-adapted table paired with explicit policies and exclusion counts."""

    task: str
    frame: pandas.DataFrame
    policies: dict[str, Any]
    support_counts: dict[str, Any]
    exclusions: dict[str, int]


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and numpy.isnan(value):
        return ""
    try:
        if pandas.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _first_nonempty_text(
        row: Mapping[Any, Any], *keys: str, default: str = "") -> str:
    for key in keys:
        text = _normalize_text(row.get(key))
        if text:
            return text
    return default


def _optional_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, float) and numpy.isnan(value):
        return default
    try:
        if pandas.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower in ("true", "1", "yes"):
            return True
        if lower in ("false", "0", "no"):
            return False
        if not lower:
            return default
    return bool(value)


def _read_bundle_table(path: Path) -> pandas.DataFrame:
    """Read a Parquet table from a frozen Hitlist bundle."""
    try:
        return pandas.read_parquet(path)
    except ImportError as exc:
        raise ImportError(
            "Reading frozen Hitlist Parquet bundle artifact %s requires "
            "'pyarrow' or 'fastparquet'. Install pyarrow (e.g. `pip install "
            "pyarrow`) or pass a custom table_reader." % path.name
        ) from exc


def _parse_id_list(value: Any) -> list[str]:
    """Decode a JSON list or scalar biological identity field."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return sorted({_normalize_text(v) for v in value if _normalize_text(v)})
    text = _normalize_text(value)
    if not text or text == "[]":
        return []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return sorted(
                    {_normalize_text(v) for v in parsed if _normalize_text(v)}
                )
        except ValueError:
            pass
    return [text]


def _parse_allele_set_tokens(value: Any) -> list[str]:
    text = _normalize_text(value)
    if not text:
        return []
    tokens = [
        tok.strip()
        for tok in re.split(r"[;,\s]+", text)
        if tok.strip()
    ]
    return tokens


def _normalize_inequality(value: Any) -> str:
    text = _normalize_text(value)
    if not text:
        return "="
    mapping = {"<=": "<", ">=": ">", "==": "="}
    normalized = mapping.get(text, text)
    if normalized not in VALID_INEQUALITIES:
        raise ValueError(
            "Unsupported measurement inequality %r; expected one of %s."
            % (value, sorted(VALID_INEQUALITIES))
        )
    return normalized


def _normalize_endpoint(value: Any) -> str:
    text = _normalize_text(value)
    if not text:
        return "IC50"
    upper = text.upper()
    if upper in ("IC50", "KD", "EC50"):
        return upper
    lower = text.lower()
    producer_endpoints = {
        "half maximal inhibitory concentration (ic50)": "IC50",
        "dissociation constant kd": "KD",
        "half maximal effective concentration (ec50)": "EC50",
        "half life": "stability_t_half",
        "50% dissociation temperature": "stability_tm",
        "melting temperature": "stability_tm",
    }
    if lower in producer_endpoints:
        return producer_endpoints[lower]
    if lower in ("t_half", "half_life", "half-life", "stability_t_half"):
        return "stability_t_half"
    if lower in ("tm", "melting_temp", "stability_tm"):
        return "stability_tm"
    if "stabil" in lower:
        return "stability"
    return text


def verify_frozen_hitlist_bundle(
        bundle_dir: str | Path,
        *,
        allow_stale_indexes: bool = False,
        expected_schema_version: int = SUPPORTED_BUNDLE_SCHEMA_VERSION,
) -> HitlistBundleMetadata:
    """Verify a frozen Hitlist training bundle before reading training rows.

    Validates schema version, producer version, effective filters, explicit
    freshness status, and exact SHA-256 digests and byte sizes for every
    required bundle artifact without relying on the installed ``hitlist``
    package version.
    """
    root = Path(bundle_dir).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(
            "Missing frozen Hitlist bundle manifest: %s" % manifest_path
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(
            "Unreadable Hitlist bundle manifest %s: %s" % (manifest_path, exc)
        ) from exc

    if not isinstance(manifest, dict):
        raise ValueError("Hitlist bundle manifest must be a JSON object")

    schema_version = manifest.get("schema_version")
    if schema_version != expected_schema_version:
        raise ValueError(
            "Unsupported Hitlist bundle schema_version: %r (expected %d)"
            % (schema_version, expected_schema_version)
        )

    hitlist_version = _normalize_text(manifest.get("hitlist_version"))
    if not hitlist_version:
        raise ValueError(
            "Hitlist bundle manifest is missing producer 'hitlist_version'"
        )

    training_options = manifest.get("training_options")
    if not isinstance(training_options, dict):
        raise ValueError(
            "Hitlist bundle manifest is missing 'training_options' effective filters"
        )

    input_validation = manifest.get("input_validation")
    if not isinstance(input_validation, dict):
        raise ValueError(
            "Hitlist bundle manifest is missing 'input_validation' freshness status"
        )
    obs_status = _normalize_text(input_validation.get("observations"))
    map_status = _normalize_text(input_validation.get("mappings"))
    if not obs_status or not map_status:
        raise ValueError(
            "Hitlist bundle input_validation must declare 'observations' and "
            "'mappings' freshness statuses; got %r" % (input_validation,)
        )
    if not allow_stale_indexes:
        if obs_status != "current" or map_status not in {"current", "not_used"}:
            raise ValueError(
                "Frozen Hitlist bundle has non-current input indexes "
                "(observations=%r, mappings=%r). Rebuild the bundle or pass "
                "allow_stale_indexes=True for an explicit historical replay."
                % (obs_status, map_status)
            )

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("Hitlist bundle manifest is missing 'artifacts'")
    missing_keys = sorted(set(REQUIRED_BUNDLE_FILES) - set(artifacts))
    if missing_keys:
        raise ValueError(
            "Incomplete Hitlist bundle manifest; missing artifact(s): %s"
            % ", ".join(missing_keys)
        )

    verified_artifacts: dict[str, dict[str, Any]] = {}
    for key, expected_filename in REQUIRED_BUNDLE_FILES.items():
        entry = artifacts[key]
        if not isinstance(entry, dict):
            raise ValueError(
                "Invalid artifact entry for %r in Hitlist bundle manifest" % key
            )
        filename = _normalize_text(entry.get("file"))
        expected_sha = _normalize_text(entry.get("sha256"))
        expected_size = entry.get("size_bytes")
        if filename != expected_filename:
            raise ValueError(
                "Hitlist bundle artifact %r filename mismatch: %r != %r"
                % (key, filename, expected_filename)
            )
        if len(expected_sha) != 64:
            raise ValueError(
                "Hitlist bundle artifact %r is missing a valid SHA-256 digest"
                % key
            )
        if not isinstance(expected_size, int) or expected_size < 0:
            raise ValueError(
                "Hitlist bundle artifact %r is missing valid size_bytes" % key
            )
        artifact_path = root / filename
        if not artifact_path.is_file():
            raise ValueError(
                "Missing Hitlist bundle artifact file: %s" % artifact_path
            )
        actual_size = artifact_path.stat().st_size
        actual_sha = sha256_file(artifact_path)
        if actual_size != expected_size or actual_sha != expected_sha:
            raise ValueError(
                "Hitlist bundle artifact hash/size mismatch for %s "
                "(expected sha256=%s size=%d; got sha256=%s size=%d)"
                % (filename, expected_sha, expected_size, actual_sha, actual_size)
            )
        verified_artifacts[key] = {
            "file": filename,
            "sha256": actual_sha,
            "size_bytes": actual_size,
        }

    # Validate lineage.json is valid JSON.
    lineage_path = root / REQUIRED_BUNDLE_FILES["lineage"]
    try:
        lineage_doc = json.loads(lineage_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(
            "Malformed Hitlist bundle lineage.json: %s" % exc
        ) from exc
    if not isinstance(lineage_doc, dict):
        raise ValueError("Hitlist bundle lineage.json must be a JSON object")

    return HitlistBundleMetadata(
        bundle_dir=root,
        manifest_sha256=sha256_file(manifest_path),
        schema_version=schema_version,
        hitlist_version=hitlist_version,
        dependency_versions=dict(manifest.get("dependency_versions") or {}),
        training_options=dict(training_options),
        split_policy=_normalize_text(manifest.get("split_policy")) or "unspecified",
        input_validation=dict(input_validation),
        artifacts=verified_artifacts,
        coverage=dict(manifest.get("coverage") or {}),
        n_rows=int(manifest.get("n_rows", 0)),
    )


def _merge_identities(
        training_df: pandas.DataFrame,
        identities_df: pandas.DataFrame | None) -> pandas.DataFrame:
    """Attach identity/lineage columns onto training rows by ``evidence_row_id``."""
    if "evidence_row_id" not in training_df.columns:
        raise ValueError(
            "Hitlist training table is missing required 'evidence_row_id' column"
        )
    df = training_df.copy()
    if identities_df is None or len(identities_df) == 0:
        return df
    if "evidence_row_id" not in identities_df.columns:
        raise ValueError(
            "Hitlist identities table is missing required 'evidence_row_id' column"
        )
    if identities_df["evidence_row_id"].duplicated().any():
        raise ValueError(
            "Hitlist identities table contains duplicate evidence_row_id values"
        )
    missing_obs = set(df["evidence_row_id"]) - set(identities_df["evidence_row_id"])
    if missing_obs:
        raise ValueError(
            "Hitlist training table references %d evidence_row_id(s) absent "
            "from identities table" % len(missing_obs)
        )
    new_cols = [
        col for col in identities_df.columns
        if col == "evidence_row_id" or col not in df.columns
    ]
    if len(new_cols) > 1:
        df = df.merge(
            identities_df[new_cols],
            on="evidence_row_id",
            how="left",
            validate="many_to_one",
        )
    return df


def _collapse_mapping_alternatives(df: pandas.DataFrame) -> tuple[pandas.DataFrame, int]:
    """Collapse multiple proteome mapping rows per ``evidence_row_id`` into 1 row.

    Distinguishes mapping alternatives from independent observations by
    retaining ``n_mapping_alternatives`` (count of collapsed rows per
    observation) while choosing the canonical/first mapping deterministically.
    """
    if len(df) == 0:
        out = df.copy()
        out["n_mapping_alternatives"] = pandas.Series(dtype="int64")
        return out, 0

    work = df.copy()
    if "is_canonical_transcript" in work.columns:
        work["_canon_sort"] = work["is_canonical_transcript"].fillna(False).astype(bool)
    else:
        work["_canon_sort"] = False
    if "protein_id" in work.columns:
        work["_prot_sort"] = work["protein_id"].map(_normalize_text)
    elif "primary_protein_id" in work.columns:
        work["_prot_sort"] = work["primary_protein_id"].map(_normalize_text)
    else:
        work["_prot_sort"] = ""

    counts = work.groupby("evidence_row_id", sort=False).size()
    work = work.sort_values(
        by=["evidence_row_id", "_canon_sort", "_prot_sort"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    collapsed = work.drop_duplicates(subset=["evidence_row_id"], keep="first").copy()
    collapsed["n_mapping_alternatives"] = (
        collapsed["evidence_row_id"].map(counts).astype("int64")
    )
    collapsed = collapsed.drop(columns=["_canon_sort", "_prot_sort"]).reset_index(
        drop=True
    )
    dropped = int(len(df) - len(collapsed))
    return collapsed, dropped


def _validate_detectability_column(df: pandas.DataFrame) -> None:
    """Reject reinterpreting bulk absence as intrinsic undetectability."""
    if "detectability_status" not in df.columns:
        return
    statuses = df["detectability_status"].map(lambda v: _normalize_text(v).lower())
    if "is_intrinsically_undetectable" in df.columns:
        flagged = df["is_intrinsically_undetectable"].fillna(False).astype(bool)
        bad = flagged & statuses.isin(BULK_ABSENCE_DETECTABILITY_STATUSES)
        if bad.any():
            raise ValueError(
                "Invalid detectability labels: %d row(s) mark bulk absence as "
                "intrinsic undetectability. Bulk absence is not evidence of "
                "intrinsic undetectability." % int(bad.sum())
            )


def _lineage_columns_present(df: pandas.DataFrame) -> list[str]:
    present = [col for col in LINEAGE_IDENTITY_COLUMNS if col in df.columns]
    extra_axes = [
        col for col in df.columns
        if (col.endswith("_ids") or col.endswith("_status"))
        and col not in present
    ]
    return present + sorted(extra_axes)


def adapt_affinity_table(
        training_df: pandas.DataFrame,
        identities_df: pandas.DataFrame | None = None,
        *,
        include_endpoints: Sequence[str] = ("IC50", "KD"),
        allow_stability_as_affinity: bool = False,
        include_monoallelic_ms: bool = False,
        include_qualitative: bool = True,
        negative_sampling_policy: str = "random_length_matched",
) -> AdaptedTaskDataset:
    """Adapt a frozen Hitlist bundle table into a typed Class I affinity dataset.

    Preserves assay endpoint (``IC50`` vs. ``KD`` vs. ``stability``), ``nM``
    units, censoring inequalities, and full observation/contributor/specimen
    lineage. Collapses proteome mapping alternatives per ``evidence_row_id``
    so one observation is never duplicated into multiple training rows.
    """
    df = _merge_identities(training_df, identities_df)
    exclusions: collections.Counter[str] = collections.Counter()
    df, collapsed_mappings = _collapse_mapping_alternatives(df)
    if collapsed_mappings:
        exclusions["mapping_alternatives_collapsed"] += collapsed_mappings

    allowed_endpoints = {_normalize_endpoint(ep) for ep in include_endpoints}
    if not allow_stability_as_affinity:
        overlap_stab = allowed_endpoints & STABILITY_ENDPOINTS
        if overlap_stab:
            raise ValueError(
                "Stability endpoint(s) %s require allow_stability_as_affinity=True"
                % sorted(overlap_stab)
            )
    elif not (allowed_endpoints & STABILITY_ENDPOINTS):
        allowed_endpoints |= STABILITY_ENDPOINTS

    rows = []
    lineage_cols = _lineage_columns_present(df)
    endpoint_counts: collections.Counter[str] = collections.Counter()

    for row in df.to_dict("records"):
        kind = _normalize_text(row.get("evidence_kind")).lower()
        peptide = _normalize_text(row.get("peptide")).upper()
        if not peptide or not CANONICAL_PEPTIDE_RE.match(peptide):
            exclusions["non_canonical_peptide"] += 1
            continue

        mhc_class = _normalize_text(row.get("mhc_class")).upper()
        if mhc_class and mhc_class not in {"I", "CLASS I", "1"}:
            exclusions["non_class1"] += 1
            continue

        raw_alleles = _parse_allele_set_tokens(
            _first_nonempty_text(row, "allele", "mhc_allele_set", "mhc_restriction")
        )
        if len(raw_alleles) != 1:
            exclusions["multiallelic_or_missing_allele"] += 1
            continue
        try:
            canonical_allele = normalize_sequence_resolved_allele_name(raw_alleles[0])
        except ValueError:
            exclusions["non_specific_or_unusable_allele"] += 1
            continue

        if kind in {"ms", "mass_spec", "elution", "eluted_ligand"}:
            if not include_monoallelic_ms:
                exclusions["ms_excluded_from_affinity"] += 1
                continue
            is_mono = _optional_bool(row.get("is_monoallelic"), default=True)
            if not is_mono:
                exclusions["multiallelic_ms_excluded"] += 1
                continue
            endpoint = "monoallelic_ms"
            value_nm, inequality = _QUALITATIVE_TO_AFFINITY_NM["Positive"]
            measurement_type = "qualitative"
        elif kind in {"binding", "affinity", "stability", ""}:
            normalized_value = _first_nonempty_text(row, "value_nm", "measurement_value")
            normalized = normalized_value or _normalize_text(row.get("qualitative"))
            endpoint_text = _first_nonempty_text(
                row, "assay_endpoint", "measurement_kind", "response_measured",
                default="IC50" if normalized else ""
            )
            endpoint = _normalize_endpoint(endpoint_text) if endpoint_text else ""
            if endpoint in STABILITY_ENDPOINTS and not allow_stability_as_affinity:
                exclusions["stability_endpoint_excluded"] += 1
                continue
            if endpoint not in allowed_endpoints:
                exclusions["unsupported_endpoint"] += 1
                continue

            raw_val = normalized_value
            default_units = "nM"
            if not raw_val:
                raw_val = _normalize_text(row.get("quantitative_value"))
                default_units = ""  # Raw producer measurements need explicit units.
            if raw_val:
                units = _first_nonempty_text(row, "measurement_units", default=default_units)
                if units.lower() != "nm":
                    raise ValueError(
                        "Affinity row %r has non-nM units %r; convert to linear nM "
                        "before training." % (row.get("evidence_row_id"), units)
                    )
                value_nm = float(raw_val)
                if not numpy.isfinite(value_nm) or value_nm <= 0:
                    exclusions["invalid_numeric_value"] += 1
                    continue
                inequality = _normalize_inequality(
                    _first_nonempty_text(
                        row, "inequality", "measurement_inequality", default="="
                    )
                )
                measurement_type = (
                    "quantitative" if inequality == "=" else "censored_quantitative"
                )
            else:
                qual = _first_nonempty_text(row, "qualitative", "qualitative_measurement")
                if not include_qualitative or qual not in _QUALITATIVE_TO_AFFINITY_NM:
                    exclusions["missing_or_excluded_qualitative"] += 1
                    continue
                value_nm, inequality = _QUALITATIVE_TO_AFFINITY_NM[qual]
                measurement_type = "qualitative"
        else:
            exclusions["other_evidence_kind"] += 1
            continue

        record = {
            "allele": canonical_allele,
            "peptide": peptide,
            "measurement_value": value_nm,
            "measurement_units": "nM",
            "measurement_inequality": inequality,
            "measurement_type": measurement_type,
            "assay_endpoint": endpoint,
            "is_monoallelic": True,
            "n_mapping_alternatives": int(row["n_mapping_alternatives"]),
        }
        for col in lineage_cols:
            record[col] = row.get(col)
        if "partition" in df.columns:
            record["partition"] = row.get("partition")
        rows.append(record)
        endpoint_counts[endpoint] += 1

    out_df = pandas.DataFrame(rows)
    return AdaptedTaskDataset(
        task="affinity",
        frame=out_df,
        policies={
            "include_endpoints": sorted(allowed_endpoints),
            "allow_stability_as_affinity": bool(allow_stability_as_affinity),
            "include_monoallelic_ms": bool(include_monoallelic_ms),
            "include_qualitative": bool(include_qualitative),
            "negative_sampling_policy": negative_sampling_policy,
            "units": "nM",
        },
        support_counts={
            "n_rows": int(len(out_df)),
            "n_unique_peptides": int(out_df["peptide"].nunique()) if len(out_df) else 0,
            "n_unique_alleles": int(out_df["allele"].nunique()) if len(out_df) else 0,
            "by_endpoint": dict(sorted(endpoint_counts.items())),
        },
        exclusions=dict(sorted(exclusions.items())),
    )


def _adapt_ms_task_table(
        task: str,
        training_df: pandas.DataFrame,
        identities_df: pandas.DataFrame | None = None,
        *,
        require_flanks: bool = False,
        flank_policy: str = "primary_host",
        detectability_policy: str = "scoped_explicit",
        negative_sampling_policy: str = "proteome_length_matched",
) -> AdaptedTaskDataset:
    df = _merge_identities(training_df, identities_df)
    _validate_detectability_column(df)
    exclusions: collections.Counter[str] = collections.Counter()
    df, collapsed_mappings = _collapse_mapping_alternatives(df)
    if collapsed_mappings:
        exclusions["mapping_alternatives_collapsed"] += collapsed_mappings

    lineage_cols = _lineage_columns_present(df)
    optional_context_cols = [
        col for col in (
            "primary_proteome_id",
            "primary_protein_id",
            "primary_gene_name",
            "cohort_flank_coverage",
            "detectability_scope",
            "detectability_status",
            "detectability_score",
            "partition",
        )
        if col in df.columns
    ]

    rows = []
    mono_count = 0
    multi_count = 0
    flanked_count = 0

    for row in df.to_dict("records"):
        kind = _normalize_text(row.get("evidence_kind")).lower()
        if kind and kind not in {"ms", "mass_spec", "elution", "eluted_ligand"}:
            exclusions["non_ms_evidence"] += 1
            continue

        peptide = _normalize_text(row.get("peptide")).upper()
        if not peptide or not CANONICAL_PEPTIDE_RE.match(peptide):
            exclusions["non_canonical_peptide"] += 1
            continue

        mhc_class = _normalize_text(row.get("mhc_class")).upper()
        if mhc_class and mhc_class not in {"I", "CLASS I", "1"}:
            exclusions["non_class1"] += 1
            continue

        raw_alleles = _parse_allele_set_tokens(
            _first_nonempty_text(row, "mhc_allele_set", "mhc_restriction", "allele")
        )
        canonical_alleles = []
        invalid_allele = False
        for token in raw_alleles:
            try:
                canonical_alleles.append(
                    normalize_sequence_resolved_allele_name(token)
                )
            except ValueError:
                invalid_allele = True
                break
        if task == "presentation" and (not canonical_alleles or invalid_allele):
            exclusions["non_specific_or_missing_allele_set"] += 1
            continue
        canonical_alleles = list(dict.fromkeys(canonical_alleles))

        n_flank = _normalize_text(row.get("n_flank")).upper()
        c_flank = _normalize_text(row.get("c_flank")).upper()
        has_flank = _optional_bool(
            row.get("has_flank"), default=bool(n_flank or c_flank)
        )
        if require_flanks and not has_flank:
            exclusions["missing_host_flanks"] += 1
            continue
        if has_flank:
            flanked_count += 1

        is_mono = _optional_bool(
            row.get("is_monoallelic"), default=(len(canonical_alleles) == 1)
        )
        if is_mono:
            mono_count += 1
        else:
            multi_count += 1

        record = {
            "peptide": peptide,
            "mhc_allele_set": ";".join(canonical_alleles),
            "allele_count": len(canonical_alleles),
            "is_monoallelic": is_mono,
            "n_flank": n_flank,
            "c_flank": c_flank,
            "has_flank": has_flank,
            "n_mapping_alternatives": int(row["n_mapping_alternatives"]),
            "is_generated_negative": False,
        }
        for col in lineage_cols:
            record[col] = row.get(col)
        for col in optional_context_cols:
            record[col] = row.get(col)
        rows.append(record)

    out_df = pandas.DataFrame(rows)
    return AdaptedTaskDataset(
        task=task,
        frame=out_df,
        policies={
            "require_flanks": bool(require_flanks),
            "flank_policy": flank_policy,
            "detectability_policy": detectability_policy,
            "negative_sampling_policy": negative_sampling_policy,
            "bulk_absence_treated_as_undetectable": False,
        },
        support_counts={
            "n_rows": int(len(out_df)),
            "n_unique_peptides": int(out_df["peptide"].nunique()) if len(out_df) else 0,
            "n_monoallelic_rows": mono_count,
            "n_multiallelic_rows": multi_count,
            "n_flanked_rows": flanked_count,
        },
        exclusions=dict(sorted(exclusions.items())),
    )


def adapt_processing_table(
        training_df: pandas.DataFrame,
        identities_df: pandas.DataFrame | None = None,
        *,
        require_flanks: bool = False,
        flank_policy: str = "primary_host",
        detectability_policy: str = "scoped_explicit",
        negative_sampling_policy: str = "proteome_length_matched",
) -> AdaptedTaskDataset:
    """Adapt a frozen Hitlist bundle into an antigen-processing training table."""
    return _adapt_ms_task_table(
        "processing",
        training_df,
        identities_df,
        require_flanks=require_flanks,
        flank_policy=flank_policy,
        detectability_policy=detectability_policy,
        negative_sampling_policy=negative_sampling_policy,
    )


def adapt_presentation_table(
        training_df: pandas.DataFrame,
        identities_df: pandas.DataFrame | None = None,
        *,
        require_flanks: bool = False,
        flank_policy: str = "primary_host",
        detectability_policy: str = "scoped_explicit",
        negative_sampling_policy: str = "proteome_length_matched",
) -> AdaptedTaskDataset:
    """Adapt a frozen Hitlist bundle into a presentation training table."""
    return _adapt_ms_task_table(
        "presentation",
        training_df,
        identities_df,
        require_flanks=require_flanks,
        flank_policy=flank_policy,
        detectability_policy=detectability_policy,
        negative_sampling_policy=negative_sampling_policy,
    )


def annotate_generated_negatives(
        negatives_df: pandas.DataFrame,
        *,
        source_parent_column: str = "source_protein_id",
        negative_policy: str = "proteome_length_matched",
        parent_sample_column: str = "sample_id",
        parent_lineage_df: pandas.DataFrame | None = None,
) -> pandas.DataFrame:
    """Attach source-parent, generation policy, and inherited lineage to decoys."""
    if source_parent_column not in negatives_df.columns:
        raise ValueError(
            "Generated negatives must retain source-parent column %r"
            % source_parent_column
        )
    if not _normalize_text(negative_policy):
        raise ValueError("negative_policy must be a non-empty string")

    out = negatives_df.copy()
    missing_parents = out[source_parent_column].map(_normalize_text).eq("")
    if missing_parents.any():
        raise ValueError(
            "%d generated negative row(s) are missing source-parent identity in %r"
            % (int(missing_parents.sum()), source_parent_column)
        )
    out["is_generated_negative"] = True
    out["negative_generation_policy"] = negative_policy
    out["source_parent_id"] = out[source_parent_column].map(_normalize_text)

    if parent_lineage_df is not None and parent_sample_column in out.columns:
        if parent_sample_column not in parent_lineage_df.columns:
            raise ValueError(
                "parent_lineage_df is missing join column %r" % parent_sample_column
            )
        inherit_cols = [
            col for col in (
                "donor_ids",
                "donor_status",
                "specimen_ids",
                "specimen_status",
                "origin_ids",
                "origin_status",
                "pmid",
            )
            if col in parent_lineage_df.columns and col not in out.columns
        ]
        if inherit_cols:
            dedup = parent_lineage_df[
                [parent_sample_column] + inherit_cols
            ].drop_duplicates(subset=[parent_sample_column])
            out = out.merge(
                dedup,
                on=parent_sample_column,
                how="left",
                validate="many_to_one",
            )
    return out


def freeze_partitions(
        df: pandas.DataFrame,
        *,
        partition_column: str = "partition",
        id_column: str = "evidence_row_id",
) -> dict[str, Any]:
    """Create a deterministic, content-hashed frozen partition manifest."""
    for col in (id_column, partition_column):
        if col not in df.columns:
            raise ValueError(
                "Cannot freeze partitions: missing column %r" % col
            )
    pairs = []
    seen: dict[str, str] = {}
    counts: collections.Counter[str] = collections.Counter()
    for obs_id, part in zip(df[id_column], df[partition_column], strict=True):
        obs_key = _normalize_text(obs_id)
        part_key = _normalize_text(part)
        if not obs_key or not part_key:
            raise ValueError(
                "Cannot freeze partitions with blank %r or %r"
                % (id_column, partition_column)
            )
        if obs_key in seen and seen[obs_key] != part_key:
            raise ValueError(
                "Conflicting partition assignments for %s=%r: %r vs %r"
                % (id_column, obs_key, seen[obs_key], part_key)
            )
        if obs_key not in seen:
            seen[obs_key] = part_key
            pairs.append((obs_key, part_key))
            counts[part_key] += 1
    pairs.sort()
    payload = json.dumps(pairs, separators=(",", ":")).encode("utf-8")
    return {
        "schema_version": 1,
        "id_column": id_column,
        "partition_column": partition_column,
        "n_observations": len(pairs),
        "partition_counts": dict(sorted(counts.items())),
        "partition_sha256": hashlib.sha256(payload).hexdigest(),
        "assignments": dict(pairs),
    }


def audit_partition_independence(
        df: pandas.DataFrame,
        *,
        partition_column: str = "partition",
        peptide_column: str = "peptide",
        lineage_axes: Sequence[str] = ("donor", "specimen", "origin"),
) -> dict[str, Any]:
    """Audit peptide disjointness and biological-identity independence across splits.

    Explicitly separates peptide disjointness from biological-sample
    independence: if any biological axis has unresolved rows,
    ``biological_independence_certified`` is ``False`` even when peptide
    overlap is zero.
    """
    for col in (partition_column, peptide_column):
        if col not in df.columns:
            raise ValueError("Missing required audit column %r" % col)

    partitions = sorted({
        _normalize_text(p) for p in df[partition_column] if _normalize_text(p)
    })
    peptides_by_part: dict[str, set[str]] = {
        part: set(
            df.loc[df[partition_column].map(_normalize_text).eq(part), peptide_column]
            .map(lambda s: _normalize_text(s).upper())
        )
        - {""}
        for part in partitions
    }

    peptide_overlaps: dict[str, int] = {}
    for idx, p1 in enumerate(partitions):
        for p2 in partitions[idx + 1:]:
            shared = peptides_by_part[p1] & peptides_by_part[p2]
            if shared:
                peptide_overlaps[f"{p1}__vs__{p2}"] = len(shared)
    peptide_disjoint = len(peptide_overlaps) == 0

    axis_reports: dict[str, dict[str, Any]] = {}
    any_bio_overlap = False
    any_unresolved_lineage = False

    for axis in lineage_axes:
        ids_col = f"{axis}_ids"
        status_col = f"{axis}_status"
        if ids_col not in df.columns and status_col not in df.columns:
            any_unresolved_lineage = True
            axis_reports[axis] = {
                "present": False,
                "n_unresolved_rows": int(len(df)),
                "cross_partition_overlaps": {},
                "disjoint": False,
                "certified": False,
            }
            continue

        ids_by_part: dict[str, set[str]] = {part: set() for part in partitions}
        unresolved_rows = 0
        for row in df.to_dict("records"):
            part = _normalize_text(row.get(partition_column))
            if not part:
                continue
            status = (
                _normalize_text(row.get(status_col)).lower()
                if status_col in df.columns
                else ""
            )
            ids = _parse_id_list(row.get(ids_col)) if ids_col in df.columns else []
            if status != "resolved" or not ids:
                unresolved_rows += 1
            else:
                ids_by_part[part].update(ids)

        overlaps: dict[str, int] = {}
        for idx, p1 in enumerate(partitions):
            for p2 in partitions[idx + 1:]:
                shared = ids_by_part[p1] & ids_by_part[p2]
                if shared:
                    overlaps[f"{p1}__vs__{p2}"] = len(shared)
        if overlaps:
            any_bio_overlap = True
        if unresolved_rows > 0:
            any_unresolved_lineage = True

        axis_reports[axis] = {
            "present": True,
            "n_unresolved_rows": unresolved_rows,
            "cross_partition_overlaps": overlaps,
            "disjoint": len(overlaps) == 0,
            "certified": len(overlaps) == 0 and unresolved_rows == 0,
        }

    biological_independence_certified = (
        (not any_bio_overlap) and (not any_unresolved_lineage) and len(partitions) >= 2
    )
    incomplete_lineage_limit = (
        "Incomplete biological lineage on one or more axes prevents certifying "
        "specimen/donor independence from peptide disjointness alone."
        if any_unresolved_lineage
        else None
    )

    return {
        "partitions": partitions,
        "peptide_disjoint": peptide_disjoint,
        "peptide_overlaps": peptide_overlaps,
        "axes": axis_reports,
        "biological_overlap_detected": any_bio_overlap,
        "incomplete_lineage_detected": any_unresolved_lineage,
        "biological_independence_certified": biological_independence_certified,
        "incomplete_lineage_limit": incomplete_lineage_limit,
    }


def run_bundle_preflight(
        bundle_dir: str | Path,
        *,
        allow_stale_indexes: bool = False,
        require_flanks_for_processing: bool = False,
        table_reader: Callable[[Path], pandas.DataFrame] | None = None,
) -> dict[str, Any]:
    """Verify a frozen Hitlist bundle and run bounded preflight across all tasks."""
    meta = verify_frozen_hitlist_bundle(
        bundle_dir, allow_stale_indexes=allow_stale_indexes
    )
    reader = table_reader or _read_bundle_table
    training_df = reader(
        meta.bundle_dir / REQUIRED_BUNDLE_FILES["training"]
    )
    identities_df = reader(
        meta.bundle_dir / REQUIRED_BUNDLE_FILES["identities"]
    )

    if "partition" in training_df.columns:
        freeze_partitions(training_df)

    affinity = adapt_affinity_table(training_df, identities_df)
    processing = adapt_processing_table(
        training_df,
        identities_df,
        require_flanks=require_flanks_for_processing,
    )
    presentation = adapt_presentation_table(training_df, identities_df)

    partition_audit = None
    if "partition" in training_df.columns:
        merged = _merge_identities(training_df, identities_df)
        merged, _ = _collapse_mapping_alternatives(merged)
        partition_audit = audit_partition_independence(merged)

    return {
        "bundle_dir": str(meta.bundle_dir),
        "manifest_sha256": meta.manifest_sha256,
        "schema_version": meta.schema_version,
        "hitlist_version": meta.hitlist_version,
        "input_validation": meta.input_validation,
        "tasks": {
            "affinity": {
                "support_counts": affinity.support_counts,
                "exclusions": affinity.exclusions,
                "policies": affinity.policies,
            },
            "processing": {
                "support_counts": processing.support_counts,
                "exclusions": processing.exclusions,
                "policies": processing.policies,
            },
            "presentation": {
                "support_counts": presentation.support_counts,
                "exclusions": presentation.exclusions,
                "policies": presentation.policies,
            },
        },
        "partition_audit": partition_audit,
    }
