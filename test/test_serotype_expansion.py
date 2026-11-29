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

"""Unit tests for #293 (serotype expansion) and #295 (curation drop policy)."""

import importlib.util
import pathlib

import numpy
import pandas
import pytest

from mhcflurry.class1_presentation_predictor import Class1PresentationPredictor
from mhcflurry.cli import predict_command, predict_scan_command
from mhcflurry.common import (
    AlleleKeyResolver,
    classify_unusable_training_allele,
    expand_allele_list,
    expand_serotype,
    normalize_allele_name,
)


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class _StubAffinityPredictor:
    """Fast deterministic affinity predictor for serotype-pooling unit tests."""

    def __init__(self, scores_by_allele):
        self._scores = dict(scores_by_allele)
        self.allele_to_sequence = {k: "A" * 37 for k in self._scores}
        self.allele_to_canonical = {}

    @property
    def supported_alleles(self):
        return sorted(self._scores)

    def _allele_key_resolver(self):
        return AlleleKeyResolver(self.allele_to_sequence, self.allele_to_canonical)

    def predict(self, peptides, alleles=None, model_kwargs=None, throw=True):
        seq_list = getattr(peptides, "sequences", peptides)
        out = []
        resolver = self._allele_key_resolver()
        for pep, allele in zip(seq_list, alleles):
            resolved = resolver.resolve(allele, raise_on_error=throw)
            if resolved not in self._scores:
                if throw:
                    raise ValueError("Unsupported allele: %s" % allele)
                out.append(numpy.nan)
                continue
            allele_scores = self._scores[resolved]
            if isinstance(allele_scores, dict):
                out.append(float(allele_scores.get(pep, 5000.0)))
            else:
                out.append(float(allele_scores))
        return numpy.asarray(out, dtype=numpy.float64)

    def percentile_ranks(self, affinities, alleles=None, throw=True):
        out = []
        for aff, allele in zip(affinities, alleles):
            if allele is None or numpy.isnan(aff):
                out.append(numpy.nan)
            else:
                out.append(round(float(aff) / 100.0, 4))
        return numpy.asarray(out, dtype=numpy.float64)


def test_normalize_allele_name_still_rejects_serotype_with_hint():
    with pytest.raises(ValueError, match="serotype is not a specific allele") as exc:
        normalize_allele_name("HLA-A2")
    assert "--expand-serotypes" in str(exc.value)


def test_expand_serotype_class1_members_and_filters():
    members = expand_serotype("HLA-A2")
    assert len(members) > 10
    assert "HLA-A*02:01" in members
    assert "HLA-A*02:02" in members
    assert len(members) == len(set(members))
    assert expand_serotype("A2") == members

    # Supported-allele filtering drops unsupported members and preserves order.
    supported = {"HLA-A*02:01", "HLA-A*02:06", "HLA-B*07:02"}
    assert expand_serotype("HLA-A2", supported_alleles=supported) == [
        "HLA-A*02:01",
        "HLA-A*02:06",
    ]
    assert expand_serotype("HLA-A2", supported_alleles=supported, max_members=1) == [
        "HLA-A*02:01",
    ]

    # Zero supported members raises when raise_on_error=True, returns [] when False.
    with pytest.raises(ValueError, match="no supported class-I member alleles"):
        expand_serotype("HLA-A2", supported_alleles={"HLA-B*07:02"})
    assert expand_serotype(
        "HLA-A2", supported_alleles={"HLA-B*07:02"}, raise_on_error=False
    ) == []


def test_expand_serotype_gates_non_serotypes_and_custom_keys():
    # Non-serotype inputs MUST NOT expand.
    for value in (
        "HLA-A*02:01",
        "H2-Kb",
        "HLA-A",          # Gene (must not expand)
        "HLA class I",    # MhcClass (must not expand)
        "ELA-A1",         # Haplotype (must not expand)
        "HLA-DR4",        # Class-II serotype (must not expand)
        "NONSENSE",
    ):
        assert expand_serotype(value) == [value], value

    # Custom registered key passes through verbatim when present in supported_alleles.
    assert expand_serotype(
        "FLA-E*018:01_W167S",
        supported_alleles={"FLA-E*018:01_W167S"},
    ) == ["FLA-E*018:01_W167S"]

    # Invalid max_members or blank names raise.
    for bad_max in (0, -2, True, "3"):
        with pytest.raises(ValueError, match="max_members"):
            expand_serotype("HLA-A2", max_members=bad_max)
    with pytest.raises(ValueError, match="non-empty string"):
        expand_serotype("   ")
    assert expand_serotype("   ", raise_on_error=False) == []


def test_expand_allele_list_deduplicates_preserving_order():
    supported = {"HLA-A*02:01", "HLA-A*02:02", "HLA-B*07:02"}
    assert expand_allele_list(
        ["HLA-A*02:02", "HLA-A2", "HLA-B*07:02"],
        supported_alleles=supported,
    ) == ["HLA-A*02:02", "HLA-A*02:01", "HLA-B*07:02"]


@pytest.mark.parametrize("use_sample_names", [False, True])
def test_presentation_predictor_serotype_expansion_and_pooling(use_sample_names):
    stub = _StubAffinityPredictor({
        "HLA-A*02:01": {"SIINFEKL": 120.0, "NLVPMVATV": 20.0},
        "HLA-A*02:02": {"SIINFEKL": 30.0, "NLVPMVATV": 80.0},
        "HLA-A*02:04": {"SIINFEKL": 300.0, "NLVPMVATV": 200.0},
        "HLA-B*07:02": {"SIINFEKL": 500.0, "NLVPMVATV": 500.0},
    })
    predictor = Class1PresentationPredictor(affinity_predictor=stub)
    peptides = ["SIINFEKL", "NLVPMVATV"]
    alleles = {"s1": ["HLA-A2"]}
    sample_names = ["s1", "s1"] if use_sample_names else None

    # Default (expand_serotypes=False) rejects the serotype.
    with pytest.raises(ValueError, match="serotype is not a specific allele"):
        predictor.predict_affinity(
            peptides=peptides,
            alleles=alleles,
            sample_names=sample_names,
            verbose=0,
        )

    # min pooling: tightest binder + best_allele + calibrated percentile.
    df_min = predictor.predict_affinity(
        peptides=peptides,
        alleles=alleles,
        sample_names=sample_names,
        expand_serotypes=True,
        affinity_pooling="min",
        include_affinity_percentile=True,
        verbose=0,
    )
    assert df_min["affinity"].tolist() == [30.0, 20.0]
    assert df_min["best_allele"].tolist() == ["HLA-A*02:02", "HLA-A*02:01"]
    assert df_min["affinity_percentile"].tolist() == [0.3, 0.2]

    # max_serotype_members=1 restricts HLA-A2 to HLA-A*02:01 only.
    df_cap = predictor.predict_affinity(
        peptides=peptides,
        alleles=alleles,
        sample_names=sample_names,
        expand_serotypes=True,
        max_serotype_members=1,
        verbose=0,
    )
    assert df_cap["affinity"].tolist() == [120.0, 20.0]
    assert df_cap["best_allele"].tolist() == ["HLA-A*02:01", "HLA-A*02:01"]

    # mean pooling: arithmetic mean of raw nM across the 3 supported members;
    # best_allele is None and affinity_percentile is NaN.
    df_mean = predictor.predict_affinity(
        peptides=peptides,
        alleles=alleles,
        sample_names=sample_names,
        expand_serotypes=True,
        affinity_pooling="mean",
        include_affinity_percentile=True,
        verbose=0,
    )
    assert numpy.allclose(df_mean["affinity"].values, [150.0, 100.0])
    assert all(x is None for x in df_mean["best_allele"].tolist())
    assert df_mean["affinity_percentile"].isna().all()

    # max pooling: weakest raw nM across the 3 supported members.
    df_max = predictor.predict_affinity(
        peptides=peptides,
        alleles=alleles,
        sample_names=sample_names,
        expand_serotypes=True,
        affinity_pooling="max",
        include_affinity_percentile=True,
        verbose=0,
    )
    assert df_max["affinity"].tolist() == [300.0, 200.0]
    assert all(x is None for x in df_max["best_allele"].tolist())
    assert df_max["affinity_percentile"].isna().all()


def test_presentation_predictor_predict_and_predict_sequences_expand_serotypes():
    stub = _StubAffinityPredictor({
        "HLA-A*02:01": {"SIINFEKL": 120.0, "NLVPMVATV": 20.0},
        "HLA-A*02:02": {"SIINFEKL": 30.0, "NLVPMVATV": 80.0},
    })
    predictor = Class1PresentationPredictor(affinity_predictor=stub)

    # List form alleles=["HLA-A2"] expands cleanly without hitting MAX_ALLELES_PER_SAMPLE.
    df = predictor.predict(
        peptides=["SIINFEKL", "NLVPMVATV"],
        alleles=["HLA-A2"],
        expand_serotypes=True,
        verbose=0,
    )
    assert df["affinity"].tolist() == [30.0, 20.0]
    assert df["best_allele"].tolist() == ["HLA-A*02:02", "HLA-A*02:01"]

    scan_df = predictor.predict_sequences(
        sequences={"p1": "AAASIINFEKLAAA"},
        alleles=["HLA-A2"],
        result="best",
        peptide_lengths=(8,),
        use_flanks=False,
        expand_serotypes=True,
        verbose=0,
    )
    assert scan_df["peptide"].tolist() == ["SIINFEKL"]
    assert scan_df["affinity"].tolist() == [30.0]
    assert scan_df["best_allele"].tolist() == ["HLA-A*02:02"]


def test_predict_and_predict_scan_cli_serotype_flags(tmp_path, monkeypatch):
    stub = _StubAffinityPredictor({
        "HLA-A*02:01": {"SIINFEKL": 120.0},
        "HLA-A*02:02": {"SIINFEKL": 30.0},
    })
    predictor = Class1PresentationPredictor(affinity_predictor=stub)
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    monkeypatch.setattr(
        predict_command,
        "_load_predictor_for_command",
        lambda _d: (predictor, True),
    )
    monkeypatch.setattr(
        predict_scan_command,
        "_load_predictor_for_command",
        lambda _d: predictor,
    )

    # Validation errors on bad flag combinations.
    with pytest.raises(SystemExit):
        predict_command.run([
            "--models", str(models_dir),
            "--alleles", "HLA-A2",
            "--peptides", "SIINFEKL",
            "--max-serotype-members", "2",
        ])
    with pytest.raises(SystemExit):
        predict_scan_command.run([
            "--models", str(models_dir),
            "--alleles", "HLA-A2",
            "--sequences", "AAASIINFEKLAAA",
            "--max-serotype-members", "2",
        ])

    # predict with --expand-serotypes keeps mhcflurry_best_allele under min pooling.
    out_min = tmp_path / "out_min.csv"
    predict_command.run([
        "--models", str(models_dir),
        "--affinity-only",
        "--alleles", "HLA-A2",
        "--peptides", "SIINFEKL",
        "--expand-serotypes",
        "--out", str(out_min),
    ])
    df_min = pandas.read_csv(out_min)
    assert df_min["mhcflurry_affinity"].tolist() == [30.0]
    assert df_min["mhcflurry_best_allele"].tolist() == ["HLA-A*02:02"]

    # predict with --serotype-pooling mean pools raw nM and omits redundant best_allele.
    out_mean = tmp_path / "out_mean.csv"
    predict_command.run([
        "--models", str(models_dir),
        "--affinity-only",
        "--alleles", "HLA-A2",
        "--peptides", "SIINFEKL",
        "--expand-serotypes",
        "--serotype-pooling", "mean",
        "--out", str(out_mean),
    ])
    df_mean = pandas.read_csv(out_mean)
    assert df_mean["mhcflurry_affinity"].tolist() == [75.0]
    assert "mhcflurry_best_allele" not in df_mean.columns

    # predict-scan with --expand-serotypes works end-to-end.
    out_scan = tmp_path / "out_scan.csv"
    predict_scan_command.run([
        "--models", str(models_dir),
        "--alleles", "HLA-A2",
        "--sequences", "AAASIINFEKLAAA",
        "--peptide-lengths", "8",
        "--no-flanking",
        "--results-all",
        "--expand-serotypes",
        "--out", str(out_scan),
    ])
    df_scan = pandas.read_csv(out_scan)
    hit = df_scan.loc[df_scan["peptide"] == "SIINFEKL"]
    assert hit["affinity"].tolist() == [30.0]
    assert hit["best_allele"].tolist() == ["HLA-A*02:02"]


def test_classify_unusable_training_allele_and_curate_summary():
    # Sequence-resolved specific class-I alleles return None (usable).
    for valid in (
        "HLA-A*02:01",
        "HLA-A0201",
        "H2-Kb",
        "Mamu-A*07",
        "Mamu-B*04",
        "Trvu-UB*01:01",
        "FLA-E*018:01",
    ):
        assert classify_unusable_training_allele(valid) is None, valid

    # Intentional drop categories (#295).
    assert classify_unusable_training_allele("HLA-A2") == "serotype"
    assert classify_unusable_training_allele("HLA-B7") == "serotype"
    assert classify_unusable_training_allele("HLA-B27") == "serotype"
    assert classify_unusable_training_allele("HLA-Bw4") == "serotype"
    assert classify_unusable_training_allele("HLA-Cw1") == "serotype"

    for coarse in ("RT1-A", "Mamu-E", "H2-D", "H2-K", "HLA-A", "HLA-A*02"):
        assert classify_unusable_training_allele(coarse) == "coarse_gene", coarse

    for bucket in ("HLA class I", "ELA-A1"):
        assert (
            classify_unusable_training_allele(bucket) == "coarse_class_or_haplotype"
        ), bucket

    for excluded in ("HLA-DRB1*01:01", "HLA-DR4", "HLA-A*01:01N", "MICA*001"):
        assert (
            classify_unusable_training_allele(excluded) == "class2_or_nonclassical"
        ), excluded

    assert classify_unusable_training_allele(None) == "missing"
    assert classify_unusable_training_allele(float("nan")) == "missing"
    assert classify_unusable_training_allele("   ") == "missing"
    assert classify_unusable_training_allele("NONSENSE_LABEL") == "unparseable"

    # Load downloads-generation/data_curated/curate.py and verify its helpers.
    curate_path = REPO_ROOT / "downloads-generation" / "data_curated" / "curate.py"
    spec = importlib.util.spec_from_file_location("curate_under_test", curate_path)
    curate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(curate)

    assert curate.normalize_training_allele_or_unknown("HLA-A0201") == "HLA-A*02:01"
    assert curate.normalize_training_allele_or_unknown("H2-Kb") == "H2-K*b"
    assert curate.normalize_training_allele_or_unknown("HLA-A2") == "UNKNOWN"
    assert curate.normalize_training_allele_or_unknown("RT1-A") == "UNKNOWN"

    summary = curate.summarize_dropped_training_alleles([
        "HLA-A2", "HLA-A2", "HLA-B7", "RT1-A", "H2-K", "HLA class I", "NONSENSE",
    ])
    assert summary["serotype"] == {"rows": 3, "alleles": ["HLA-A2", "HLA-B7"]}
    assert summary["coarse_gene"] == {"rows": 2, "alleles": ["H2-K", "RT1-A"]}
    assert summary["coarse_class_or_haplotype"] == {
        "rows": 1,
        "alleles": ["HLA class I"],
    }
    assert summary["unparseable"] == {"rows": 1, "alleles": ["NONSENSE"]}
