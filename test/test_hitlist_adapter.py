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

import hashlib
import json
from pathlib import Path

import pandas
import pytest

from mhcflurry.hitlist_adapter import (
    REQUIRED_BUNDLE_FILES,
    adapt_affinity_table,
    adapt_presentation_table,
    adapt_processing_table,
    annotate_generated_negatives,
    audit_partition_independence,
    freeze_partitions,
    run_bundle_preflight,
    verify_frozen_hitlist_bundle,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_synthetic_bundle(
        bundle_dir: Path,
        training_df: pandas.DataFrame,
        identities_df: pandas.DataFrame,
        *,
        schema_version: int = 1,
        hitlist_version: str = "2.38.2",
        input_validation: dict | None = None,
        lineage_doc: dict | None = None,
) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        "training": training_df.to_json(orient="records").encode("utf-8"),
        "identities": identities_df.to_json(orient="records").encode("utf-8"),
        "contributors": json.dumps([{"contributor_id": "c1"}]).encode("utf-8"),
        "lineage": json.dumps(
            lineage_doc
            if lineage_doc is not None
            else {"axes": ["donor", "specimen", "origin"], "n_rows": len(training_df)}
        ).encode("utf-8"),
    }
    artifacts = {}
    for key, filename in REQUIRED_BUNDLE_FILES.items():
        raw = payloads[key]
        path = bundle_dir / filename
        path.write_bytes(raw)
        artifacts[key] = {
            "file": filename,
            "sha256": _sha256_bytes(raw),
            "size_bytes": len(raw),
        }

    manifest = {
        "schema_version": schema_version,
        "hitlist_version": hitlist_version,
        "dependency_versions": {"mhcgnomes": "3.103.0", "mhcseqs": "2.33.0"},
        "training_options": {"mhc_class": "I", "require_current_indexes": True},
        "split_policy": "donor_specimen_disjoint",
        "input_validation": (
            input_validation
            if input_validation is not None
            else {
                "observations": "current",
                "mappings": "current",
                "require_current_indexes": True,
            }
        ),
        "artifacts": artifacts,
        "coverage": {"n_identities": len(identities_df)},
        "n_rows": len(training_df),
    }
    (bundle_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return bundle_dir


def _json_table_reader(path: Path) -> pandas.DataFrame:
    return pandas.DataFrame(json.loads(path.read_text(encoding="utf-8")))


def _sample_training_and_identities():
    training_df = pandas.DataFrame([
        # Quantitative IC50 with two proteome mapping alternatives
        {
            "evidence_row_id": "obs_ic50_1",
            "evidence_kind": "binding",
            "mhc_class": "I",
            "peptide": "SIINFEKL",
            "allele": "H-2-Kb",
            "assay_endpoint": "IC50",
            "value_nm": 12.5,
            "measurement_units": "nM",
            "inequality": "=",
            "is_canonical_transcript": False,
            "protein_id": "P99999",
            "partition": "train",
        },
        {
            "evidence_row_id": "obs_ic50_1",
            "evidence_kind": "binding",
            "mhc_class": "I",
            "peptide": "SIINFEKL",
            "allele": "H-2-Kb",
            "assay_endpoint": "IC50",
            "value_nm": 12.5,
            "measurement_units": "nM",
            "inequality": "=",
            "is_canonical_transcript": True,
            "protein_id": "P01012",
            "partition": "train",
        },
        # Censored KD
        {
            "evidence_row_id": "obs_kd_1",
            "evidence_kind": "binding",
            "mhc_class": "I",
            "peptide": "GILGFVFTL",
            "allele": "HLA-A*02:01",
            "assay_endpoint": "KD",
            "value_nm": 5000.0,
            "measurement_units": "nM",
            "inequality": ">=",
            "is_canonical_transcript": True,
            "protein_id": "P03485",
            "partition": "train",
        },
        # Stability endpoint (must NOT be silently mixed into affinity)
        {
            "evidence_row_id": "obs_stab_1",
            "evidence_kind": "stability",
            "mhc_class": "I",
            "peptide": "NLVPMVATV",
            "allele": "HLA-A*02:01",
            "assay_endpoint": "stability_t_half",
            "value_nm": 18.0,
            "measurement_units": "nM",
            "inequality": "=",
            "is_canonical_transcript": True,
            "protein_id": "P06725",
            "partition": "train",
        },
        # Qualitative binding row
        {
            "evidence_row_id": "obs_qual_1",
            "evidence_kind": "binding",
            "mhc_class": "I",
            "peptide": "ELAGIGILTV",
            "allele": "HLA-A0201",
            "assay_endpoint": "IC50",
            "qualitative": "Positive-Intermediate",
            "is_canonical_transcript": True,
            "protein_id": "Q16655",
            "partition": "train",
        },
        # Coarse serotype (must be excluded from sequence-resolved training)
        {
            "evidence_row_id": "obs_sero_1",
            "evidence_kind": "binding",
            "mhc_class": "I",
            "peptide": "YLLEMLWRL",
            "allele": "HLA-A2",
            "assay_endpoint": "IC50",
            "value_nm": 50.0,
            "measurement_units": "nM",
            "inequality": "=",
            "is_canonical_transcript": True,
            "protein_id": "P03230",
            "partition": "train",
        },
        # Monoallelic MS with flanks
        {
            "evidence_row_id": "obs_ms_mono_1",
            "evidence_kind": "ms",
            "mhc_class": "I",
            "peptide": "FLKEKGGL",
            "mhc_allele_set": "HLA-B*08:01",
            "is_monoallelic": True,
            "n_flank": "AAAK",
            "c_flank": "TTTG",
            "has_flank": True,
            "assay_method": "DDA",
            "apm_context": "wildtype",
            "acquisition_context": "orbitrap",
            "detectability_scope": "cohort_ms",
            "detectability_status": "observed",
            "is_canonical_transcript": True,
            "protein_id": "P04608",
            "partition": "test",
        },
        # Multiallelic MS with duplicate mapping row and no flanks
        {
            "evidence_row_id": "obs_ms_multi_1",
            "evidence_kind": "ms",
            "mhc_class": "I",
            "peptide": "KLQCVDLHV",
            "mhc_allele_set": "HLA-A*02:01;HLA-B*07:02",
            "is_monoallelic": False,
            "n_flank": "",
            "c_flank": "",
            "has_flank": False,
            "assay_method": "DIA",
            "apm_context": "wildtype",
            "acquisition_context": "timstof",
            "detectability_scope": "cohort_ms",
            "detectability_status": "bulk_absent",
            "is_intrinsically_undetectable": False,
            "is_canonical_transcript": True,
            "protein_id": "P07288",
            "partition": "test",
        },
        {
            "evidence_row_id": "obs_ms_multi_1",
            "evidence_kind": "ms",
            "mhc_class": "I",
            "peptide": "KLQCVDLHV",
            "mhc_allele_set": "HLA-A*02:01;HLA-B*07:02",
            "is_monoallelic": False,
            "n_flank": "",
            "c_flank": "",
            "has_flank": False,
            "assay_method": "DIA",
            "apm_context": "wildtype",
            "acquisition_context": "timstof",
            "detectability_scope": "cohort_ms",
            "detectability_status": "bulk_absent",
            "is_intrinsically_undetectable": False,
            "is_canonical_transcript": False,
            "protein_id": "P07288-2",
            "partition": "test",
        },
    ])

    identities_df = pandas.DataFrame([
        {
            "evidence_row_id": "obs_ic50_1",
            "sample_id": "S_train_1",
            "pmid": "11111111",
            "donor_ids": '["D1"]',
            "donor_status": "resolved",
            "specimen_ids": '["SP1"]',
            "specimen_status": "resolved",
            "origin_ids": '["OR1"]',
            "origin_status": "resolved",
        },
        {
            "evidence_row_id": "obs_kd_1",
            "sample_id": "S_train_1",
            "pmid": "11111111",
            "donor_ids": '["D1"]',
            "donor_status": "resolved",
            "specimen_ids": '["SP1"]',
            "specimen_status": "resolved",
            "origin_ids": '["OR1"]',
            "origin_status": "resolved",
        },
        {
            "evidence_row_id": "obs_stab_1",
            "sample_id": "S_train_1",
            "pmid": "11111111",
            "donor_ids": '["D1"]',
            "donor_status": "resolved",
            "specimen_ids": '["SP1"]',
            "specimen_status": "resolved",
            "origin_ids": '["OR1"]',
            "origin_status": "resolved",
        },
        {
            "evidence_row_id": "obs_qual_1",
            "sample_id": "S_train_2",
            "pmid": "22222222",
            "donor_ids": '["D2"]',
            "donor_status": "resolved",
            "specimen_ids": '["SP2"]',
            "specimen_status": "resolved",
            "origin_ids": '["OR2"]',
            "origin_status": "resolved",
        },
        {
            "evidence_row_id": "obs_sero_1",
            "sample_id": "S_train_2",
            "pmid": "22222222",
            "donor_ids": '["D2"]',
            "donor_status": "resolved",
            "specimen_ids": '["SP2"]',
            "specimen_status": "resolved",
            "origin_ids": '["OR2"]',
            "origin_status": "resolved",
        },
        {
            "evidence_row_id": "obs_ms_mono_1",
            "sample_id": "S_test_1",
            "pmid": "33333333",
            "donor_ids": '["D3"]',
            "donor_status": "resolved",
            "specimen_ids": '["SP3"]',
            "specimen_status": "resolved",
            "origin_ids": '["OR3"]',
            "origin_status": "resolved",
        },
        {
            "evidence_row_id": "obs_ms_multi_1",
            "sample_id": "S_test_2",
            "pmid": "44444444",
            "donor_ids": '["D4"]',
            "donor_status": "resolved",
            "specimen_ids": '["SP4"]',
            "specimen_status": "resolved",
            "origin_ids": '["OR4"]',
            "origin_status": "resolved",
        },
    ])
    return training_df, identities_df


def test_verify_frozen_hitlist_bundle_valid_and_not_used_mappings(tmp_path):
    training_df, identities_df = _sample_training_and_identities()
    bundle = _write_synthetic_bundle(
        tmp_path / "bundle_ok",
        training_df,
        identities_df,
        input_validation={
            "observations": "current",
            "mappings": "not_used",
            "require_current_indexes": True,
        },
    )
    meta = verify_frozen_hitlist_bundle(bundle)
    assert meta.schema_version == 1
    assert meta.hitlist_version == "2.38.2"
    assert meta.n_rows == len(training_df)
    assert len(meta.manifest_sha256) == 64
    assert set(meta.artifacts) == set(REQUIRED_BUNDLE_FILES)


def test_verify_frozen_hitlist_bundle_rejects_tamper_and_stale_indexes(tmp_path):
    training_df, identities_df = _sample_training_and_identities()
    bundle = _write_synthetic_bundle(tmp_path / "bundle_tamper", training_df, identities_df)

    # Tamper with artifact bytes -> hash/size mismatch
    (bundle / "contributors.parquet").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="hash/size mismatch"):
        verify_frozen_hitlist_bundle(bundle)

    # Stale index rejected by default, allowed with explicit flag
    stale_bundle = _write_synthetic_bundle(
        tmp_path / "bundle_stale",
        training_df,
        identities_df,
        input_validation={"observations": "stale", "mappings": "current"},
    )
    with pytest.raises(ValueError, match="non-current input indexes"):
        verify_frozen_hitlist_bundle(stale_bundle)

    meta = verify_frozen_hitlist_bundle(stale_bundle, allow_stale_indexes=True)
    assert meta.input_validation["observations"] == "stale"

    # Unsupported schema_version rejected
    bad_schema = _write_synthetic_bundle(
        tmp_path / "bundle_v99",
        training_df,
        identities_df,
        schema_version=99,
    )
    with pytest.raises(ValueError, match="Unsupported Hitlist bundle schema_version"):
        verify_frozen_hitlist_bundle(bad_schema)


def test_adapt_affinity_table_preserves_endpoints_censoring_and_collapses_mappings():
    training_df, identities_df = _sample_training_and_identities()
    result = adapt_affinity_table(training_df, identities_df)

    assert result.task == "affinity"
    assert result.policies["units"] == "nM"
    assert result.policies["allow_stability_as_affinity"] is False
    assert result.exclusions["mapping_alternatives_collapsed"] == 2
    assert result.exclusions["stability_endpoint_excluded"] == 1
    assert result.exclusions["non_specific_or_unusable_allele"] == 1
    assert result.exclusions["ms_excluded_from_affinity"] == 1
    assert result.exclusions["multiallelic_or_missing_allele"] == 1

    df = result.frame.set_index("evidence_row_id")
    assert set(df.index) == {"obs_ic50_1", "obs_kd_1", "obs_qual_1"}
    assert df.loc["obs_ic50_1", "assay_endpoint"] == "IC50"
    assert df.loc["obs_ic50_1", "n_mapping_alternatives"] == 2
    assert df.loc["obs_ic50_1", "measurement_inequality"] == "="
    assert df.loc["obs_ic50_1", "donor_ids"] == '["D1"]'

    assert df.loc["obs_kd_1", "assay_endpoint"] == "KD"
    assert df.loc["obs_kd_1", "measurement_inequality"] == ">"
    assert df.loc["obs_kd_1", "measurement_type"] == "censored_quantitative"

    assert df.loc["obs_qual_1", "allele"] == "HLA-A*02:01"
    assert df.loc["obs_qual_1", "measurement_value"] == 1000.0
    assert df.loc["obs_qual_1", "measurement_inequality"] == "<"
    assert df.loc["obs_qual_1", "measurement_type"] == "qualitative"


def test_adapt_affinity_table_stability_opt_in_and_unit_guard():
    training_df, identities_df = _sample_training_and_identities()

    with pytest.raises(ValueError, match="allow_stability_as_affinity=True"):
        adapt_affinity_table(
            training_df,
            identities_df,
            include_endpoints=("IC50", "stability_t_half"),
        )

    with_stab = adapt_affinity_table(
        training_df,
        identities_df,
        allow_stability_as_affinity=True,
        include_monoallelic_ms=True,
    )
    endpoints = set(with_stab.frame["assay_endpoint"])
    assert {"IC50", "KD", "stability_t_half", "monoallelic_ms"} <= endpoints

    bad_units = pandas.DataFrame([
        {
            "evidence_row_id": "bad_u",
            "evidence_kind": "binding",
            "peptide": "SIINFEKL",
            "allele": "H-2-Kb",
            "assay_endpoint": "IC50",
            "value_nm": 1.5,
            "measurement_units": "uM",
        }
    ])
    with pytest.raises(ValueError, match="non-nM units"):
        adapt_affinity_table(bad_units)


def test_adapt_processing_and_presentation_tables_and_detectability_guard():
    training_df, identities_df = _sample_training_and_identities()

    proc_all = adapt_processing_table(training_df, identities_df, require_flanks=False)
    assert proc_all.support_counts["n_rows"] == 2
    assert proc_all.support_counts["n_monoallelic_rows"] == 1
    assert proc_all.support_counts["n_multiallelic_rows"] == 1
    assert proc_all.support_counts["n_flanked_rows"] == 1
    assert proc_all.policies["bulk_absence_treated_as_undetectable"] is False

    proc_flanked = adapt_processing_table(training_df, identities_df, require_flanks=True)
    assert proc_flanked.support_counts["n_rows"] == 1
    assert proc_flanked.exclusions["missing_host_flanks"] == 1

    pres = adapt_presentation_table(training_df, identities_df)
    df = pres.frame.set_index("evidence_row_id")
    assert df.loc["obs_ms_mono_1", "is_monoallelic"]
    assert df.loc["obs_ms_mono_1", "allele_count"] == 1
    assert df.loc["obs_ms_mono_1", "assay_method"] == "DDA"
    assert not df.loc["obs_ms_multi_1", "is_monoallelic"]
    assert df.loc["obs_ms_multi_1", "allele_count"] == 2
    assert df.loc["obs_ms_multi_1", "n_mapping_alternatives"] == 2
    assert df.loc["obs_ms_multi_1", "detectability_status"] == "bulk_absent"

    # Reject mislabeling bulk_absent as intrinsic undetectability
    bad_det = training_df.copy()
    bad_det.loc[
        bad_det["evidence_row_id"] == "obs_ms_multi_1",
        "is_intrinsically_undetectable",
    ] = True
    with pytest.raises(ValueError, match="Bulk absence is not evidence"):
        adapt_presentation_table(bad_det, identities_df)


def test_annotate_generated_negatives_preserves_parent_and_lineage():
    _, identities_df = _sample_training_and_identities()
    decoys = pandas.DataFrame([
        {"peptide": "AAAAAAAAA", "source_protein_id": "P04608", "sample_id": "S_test_1"},
        {"peptide": "GGGGGGGGG", "source_protein_id": "P07288", "sample_id": "S_test_2"},
    ])
    annotated = annotate_generated_negatives(
        decoys,
        negative_policy="proteome_length_matched",
        parent_lineage_df=identities_df,
    )
    assert annotated["is_generated_negative"].all()
    assert set(annotated["source_parent_id"]) == {"P04608", "P07288"}
    assert set(annotated["donor_ids"]) == {'["D3"]', '["D4"]'}
    assert set(annotated["negative_generation_policy"]) == {"proteome_length_matched"}

    bad_decoys = decoys.copy()
    bad_decoys.loc[0, "source_protein_id"] = ""
    with pytest.raises(ValueError, match="missing source-parent identity"):
        annotate_generated_negatives(bad_decoys)


def test_freeze_partitions_deterministic_and_rejects_conflicts():
    df = pandas.DataFrame([
        {"evidence_row_id": "obs_2", "partition": "test"},
        {"evidence_row_id": "obs_1", "partition": "train"},
    ])
    frozen_a = freeze_partitions(df)
    frozen_b = freeze_partitions(df.iloc[::-1].reset_index(drop=True))
    assert frozen_a["partition_sha256"] == frozen_b["partition_sha256"]
    assert frozen_a["partition_counts"] == {"test": 1, "train": 1}

    conflict_df = pandas.DataFrame([
        {"evidence_row_id": "obs_1", "partition": "train"},
        {"evidence_row_id": "obs_1", "partition": "test"},
    ])
    with pytest.raises(ValueError, match="Conflicting partition assignments"):
        freeze_partitions(conflict_df)


def test_audit_partition_independence_distinguishes_peptide_and_lineage_limits():
    # 1. Fully resolved and disjoint -> certified
    clean_df = pandas.DataFrame([
        {
            "peptide": "SIINFEKL",
            "partition": "train",
            "donor_ids": '["D1"]',
            "donor_status": "resolved",
            "specimen_ids": '["SP1"]',
            "specimen_status": "resolved",
            "origin_ids": '["OR1"]',
            "origin_status": "resolved",
        },
        {
            "peptide": "FLKEKGGL",
            "partition": "test",
            "donor_ids": '["D2"]',
            "donor_status": "resolved",
            "specimen_ids": '["SP2"]',
            "specimen_status": "resolved",
            "origin_ids": '["OR2"]',
            "origin_status": "resolved",
        },
    ])
    clean_audit = audit_partition_independence(clean_df)
    assert clean_audit["peptide_disjoint"] is True
    assert clean_audit["biological_overlap_detected"] is False
    assert clean_audit["incomplete_lineage_detected"] is False
    assert clean_audit["biological_independence_certified"] is True
    assert clean_audit["incomplete_lineage_limit"] is None

    # 2. Peptide-disjoint but unresolved donor lineage -> NOT certified
    unresolved_df = clean_df.copy()
    unresolved_df.loc[1, "donor_status"] = "unresolved"
    unresolved_df.loc[1, "donor_ids"] = "[]"
    unresolved_audit = audit_partition_independence(unresolved_df)
    assert unresolved_audit["peptide_disjoint"] is True
    assert unresolved_audit["incomplete_lineage_detected"] is True
    assert unresolved_audit["biological_independence_certified"] is False
    assert unresolved_audit["incomplete_lineage_limit"] is not None

    # 3. Peptide-disjoint but shared donor -> overlap detected & NOT certified
    donor_leak_df = clean_df.copy()
    donor_leak_df.loc[1, "donor_ids"] = '["D1"]'
    leak_audit = audit_partition_independence(donor_leak_df)
    assert leak_audit["peptide_disjoint"] is True
    assert leak_audit["biological_overlap_detected"] is True
    assert leak_audit["biological_independence_certified"] is False
    assert leak_audit["axes"]["donor"]["cross_partition_overlaps"] == {
        "test__vs__train": 1
    }

    # 4. Peptide overlap detected
    pep_leak_df = clean_df.copy()
    pep_leak_df.loc[1, "peptide"] = "SIINFEKL"
    pep_audit = audit_partition_independence(pep_leak_df)
    assert pep_audit["peptide_disjoint"] is False
    assert pep_audit["peptide_overlaps"] == {"test__vs__train": 1}


def test_run_bundle_preflight_end_to_end(tmp_path):
    training_df, identities_df = _sample_training_and_identities()
    bundle = _write_synthetic_bundle(
        tmp_path / "preflight_bundle", training_df, identities_df
    )
    report = run_bundle_preflight(
        bundle,
        require_flanks_for_processing=True,
        table_reader=_json_table_reader,
    )
    assert report["schema_version"] == 1
    assert report["hitlist_version"] == "2.38.2"
    assert report["tasks"]["affinity"]["support_counts"]["n_rows"] == 3
    assert report["tasks"]["processing"]["support_counts"]["n_rows"] == 1
    assert report["tasks"]["presentation"]["support_counts"]["n_rows"] == 2
    assert report["partition_audit"]["peptide_disjoint"] is True
    assert report["partition_audit"]["biological_independence_certified"] is True


def test_identities_join_validation_errors():
    training_df, identities_df = _sample_training_and_identities()

    # Duplicate evidence_row_id in identities rejected
    dup_id = pandas.concat([identities_df, identities_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate evidence_row_id"):
        adapt_affinity_table(training_df, dup_id)

    # Orphan evidence_row_id missing from identities rejected
    missing_id = identities_df.iloc[1:].reset_index(drop=True)
    with pytest.raises(ValueError, match="absent from identities table"):
        adapt_affinity_table(training_df, missing_id)


def test_mixed_export_preserves_normalized_default_endpoint():
    rows = pandas.DataFrame([
        {"evidence_row_id": "legacy", "value_nm": 11},
        {"evidence_row_id": "raw", "response_measured": "dissociation constant KD",
         "quantitative_value": 27, "measurement_units": "nM"},
        {"evidence_row_id": "unknown", "quantitative_value": 33, "measurement_units": "nM"},
    ]).assign(allele="HLA-A*02:01", peptide="AAAAAAAA", evidence_kind="binding")
    result = adapt_affinity_table(rows).frame
    assert result.measurement_value.tolist() == [11, 27]
    assert result.assay_endpoint.tolist() == ["IC50", "KD"]


def test_producer_binding_export_support_and_values(tmp_path):
    training = pandas.DataFrame({
        "evidence_row_id": ["a", "b", "c", "d", "e"],
        "mhc_restriction": "HLA-A*02:01", "evidence_kind": "binding",
        "peptide": "AAAAAAAA", "measurement_units": "nM",
        "response_measured": ["half maximal inhibitory concentration (IC50)"] * 3
        + ["dissociation constant KD", "off rate"],
        "quantitative_value": [12.5, 50, 5000, 100, 25],
        "measurement_inequality": ["=", "<", ">", "=", "="],
    })
    ids = training[["evidence_row_id"]]
    bundle = _write_synthetic_bundle(tmp_path, training, ids)
    report = run_bundle_preflight(bundle, table_reader=_json_table_reader)
    assert report["tasks"]["affinity"]["support_counts"]["by_endpoint"] == {"IC50": 3, "KD": 1}
    frame = adapt_affinity_table(training).frame
    assert frame.measurement_value.tolist() == [12.5, 50, 5000, 100]
    assert frame.measurement_inequality.tolist() == ["=", "<", ">", "="]
    assert frame.measurement_units.tolist() == ["nM"] * 4


def test_preflight_rejects_conflict_between_mapping_alternatives(tmp_path):
    rows, identities = _sample_training_and_identities()
    rows.loc[rows.protein_id.eq("P99999"), "partition"] = "test"
    bundle = _write_synthetic_bundle(tmp_path, rows, identities)
    with pytest.raises(ValueError, match="Conflicting partition assignments.*obs_ic50_1"):
        run_bundle_preflight(bundle, table_reader=_json_table_reader)
