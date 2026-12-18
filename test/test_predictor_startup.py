"""Cold-path behavior, including fallbacks that need complete model metadata."""

import json
import pickle
import subprocess
import sys
import weakref

import numpy as np
import pandas as pd
import pytest

from mhcflurry import (
    Class1AffinityPredictor, Class1NeuralNetwork, Class1PresentationPredictor,
    HistogramPercentRankTransform,
)
from mhcflurry.affinity import persistence
from mhcflurry.downloads import get_path
from mhcflurry.percentile_calibration import (
    fit_percent_rank_transform, save_percent_rank_transforms,
)
from mhcflurry.pseudosequences import LEGACY_ALLELE_SEQUENCES_FILENAME


A = "HLA-A*02:01"
B = "HLA-B*07:02"


@pytest.fixture
def bundle(tmp_path):
    pd.DataFrame([{
        "model_name": "pan-0", "allele": "pan-class1",
        "config_json": json.dumps(Class1NeuralNetwork().get_config()),
    }]).to_csv(tmp_path / "manifest.csv", index=False)
    (tmp_path / LEGACY_ALLELE_SEQUENCES_FILENAME).write_text(
        "allele,sequence\n"
        "A0201,CCCC\n"
        "HLA-A*02:01,AAAA\n"
        "HLA-B*07:02,DDDD\n"
        "HLA-A*03:01,XXXX\n"
        "A0301,AAAA\n"
        "NONSENSE,EEEE\n")
    return tmp_path


@pytest.mark.parametrize("compact", [False, True])
def test_defer_allele_scan_and_curve_construction(bundle, compact, monkeypatch):
    values = np.geomspace(1, 50000, 1000)
    curve = (fit_percent_rank_transform(values, score_transform="log") if compact
             else HistogramPercentRankTransform().fit(values, [1., 100, 50000]))
    save_percent_rank_transforms(bundle, {A: curve, B: curve})
    calls = []
    for name in ("_normalize_allele_sequences", "read_percent_rank_entries",
                 "decode_percent_rank_entry"):
        original = getattr(persistence, name)

        def record(*args, name=name, original=original):
            calls.append(name)
            return original(*args)

        monkeypatch.setattr(persistence, name, record)

    def predict(self, peptides, allele_encoding, **kwargs):
        assert allele_encoding.allele_to_sequence == {A: "AAAA"}
        return np.full(len(peptides), 50.)

    monkeypatch.setattr(Class1NeuralNetwork, "predict", predict)
    predictor = Class1AffinityPredictor.load(bundle, optimization_level=0)
    assert predictor.predict(["SIINFEKL"], allele=A)[0] == pytest.approx(50.)
    assert predictor.canonicalize_allele_name("HLA-A0201") == A
    assert calls == []
    # On-disk replacement must not change the already loaded predictor.
    save_percent_rank_transforms(bundle, {B: curve})
    ranks = pickle.loads(pickle.dumps(predictor.allele_to_percent_rank_transform))
    assert calls == []
    assert A in ranks
    np.testing.assert_array_equal(ranks[A].transform([50.]), curve.transform([50.]))
    assert ranks[A] is ranks[A]
    assert calls == ["read_percent_rank_entries", "decode_percent_rank_entry"]
    assert set(ranks) == {A, B}
    assert calls.count("decode_percent_rank_entry") == 1
    del ranks[B]
    ranks[B] = ranks[A]
    assert ranks.copy() == {A: ranks[A], B: ranks[A]}
    predictor.allele_to_percent_rank_transform = ranks
    predictor.save(str(bundle), model_names_to_write=[])
    restored = Class1AffinityPredictor.load(bundle, optimization_level=0)
    assert set(restored.allele_to_percent_rank_transform) == {A, B}


def test_incomplete_rows_aliases_and_enumeration_use_original_resolver(bundle):
    predictor = Class1AffinityPredictor.load(bundle, optimization_level=0)
    assert predictor.canonicalize_allele_name(A) == A
    assert predictor.canonicalize_allele_name("HLA-A*03:01") == "HLA-A*03:01"
    assert predictor.allele_to_sequence == {A: "AAAA", B: "DDDD", "HLA-A*03:01": "AAAA"}
    assert predictor.canonicalize_allele_name("A0201") == A
    assert predictor.supported_alleles == persistence.read_supported_alleles(bundle)
    predictor.allele_to_sequence[A] = "GGGG"
    predictor.clear_cache()
    assert predictor._prediction_sequences()[A] == "GGGG"


def test_rank_alias_precedence_and_shared_sequence(bundle):
    first = HistogramPercentRankTransform().fit([10., 20.], [1., 100., 50000.])
    second = HistogramPercentRankTransform().fit([200., 300.], [1., 100., 50000.])
    save_percent_rank_transforms(bundle, {"A0201": first, A: second})
    predictor = Class1AffinityPredictor.load(bundle, optimization_level=0)
    for name in (A, "HLA-A*03:01"):
        np.testing.assert_array_equal(
            predictor.percentile_ranks([50.], allele=name), second.transform([50.]))
    assert list(predictor.allele_to_percent_rank_transform) == [A]


def test_stream_preserves_members_and_releases_networks(monkeypatch):
    path = get_path("models_class1_presentation", "models/affinity_predictor")
    ordinary = Class1AffinityPredictor.load(path, max_models=2, optimization_level=0)
    kwargs = dict(peptides=["SIINFEKL", "SIINFEKL"], alleles=[A, B],
                  include_individual_model_predictions=True)
    expected = ordinary.predict_to_dataframe(**kwargs)
    live = weakref.WeakSet()
    calls = []
    original = Class1NeuralNetwork.predict

    def observe(self, *args, **kwargs):
        assert not live
        result = original(self, *args, **kwargs)
        live.add(self._network)
        calls.append(len(live))
        return result

    monkeypatch.setattr(Class1NeuralNetwork, "predict", observe)
    predictor = Class1AffinityPredictor.load(path, max_models=2, stream_models=True)
    assert not predictor.optimize()
    for _ in range(2):
        pd.testing.assert_frame_equal(
            predictor.predict_to_dataframe(**kwargs), expected, check_exact=True)
        assert not live
    assert calls == [1, 1, 1, 1]


def test_stream_survives_serialization(tmp_path):
    path = get_path("models_class1_presentation", "models/affinity_predictor")
    kwargs = dict(peptides=["SIINFEKL", "SIINFEQL"], alleles=[A, B],
                  include_individual_model_predictions=True)
    ordinary = Class1AffinityPredictor.load(path, max_models=2, optimization_level=0)
    expected = ordinary.predict_to_dataframe(**kwargs)
    predictor = Class1AffinityPredictor.load(path, max_models=2, stream_models=True)
    restored = pickle.loads(pickle.dumps(predictor))
    predictor.save(tmp_path)
    for member in predictor.class1_pan_allele_models:
        assert member.network_weights is None
        assert member.network_weights_loader is not None
    for member in restored.class1_pan_allele_models:
        assert member.network_weights_loader is None
        assert member.network_weights is not None
    reloaded = Class1AffinityPredictor.load(tmp_path, stream_models=True)
    for candidate in (predictor, restored, reloaded):
        for _ in range(2):
            pd.testing.assert_frame_equal(
                candidate.predict_to_dataframe(**kwargs), expected, check_exact=True)
            assert all(member._network is None for member in candidate.class1_pan_allele_models)


def test_stream_rejects_a_member_without_weights(bundle):
    predictor = Class1AffinityPredictor.load(bundle, stream_models=True)
    predictor.class1_pan_allele_models[0].network_weights_loader = None
    with pytest.raises(ValueError, match="requires weights"):
        predictor.predict(["SIINFEKL"], allele=A)


def test_stream_rejects_merging_and_non_pan_bundles(bundle):
    with pytest.raises(ValueError, match="merging"):
        Class1AffinityPredictor.load(bundle, optimization_level=1, stream_models=True)
    (bundle / "optimization_info.json").write_text('{"pan_models_merged":true}')
    with pytest.raises(ValueError, match="unmerged pan-only"):
        Class1AffinityPredictor.load(bundle, stream_models=True)
    (bundle / "optimization_info.json").write_text("{}")
    manifest = pd.read_csv(bundle / "manifest.csv")
    manifest["allele"] = A
    manifest.to_csv(bundle / "manifest.csv", index=False)
    with pytest.raises(ValueError, match="unmerged pan-only"):
        Class1AffinityPredictor.load(bundle, stream_models=True)


def test_saved_presentation_prediction_does_not_import_sklearn():
    subprocess.run([sys.executable, "-c", """
import sys
from mhcflurry import Class1PresentationPredictor
p = Class1PresentationPredictor.load(max_models=1, stream_models=True)
p.predict(["SIINFEKL"], ["HLA-A*02:01"], verbose=0)
assert "sklearn" not in sys.modules
"""], check=True)


@pytest.mark.parametrize("with_flanks", [False, True])
def test_saved_coefficients_match_sklearn_with_missing_and_extreme_inputs(
        with_flanks, monkeypatch):
    name = "with_flanks" if with_flanks else "without_flanks"
    weights = pd.DataFrame({
        "intercept": [-1000.], "affinity_score": [0.4],
        "processing_score": [2000.]}, index=[name])
    curve = HistogramPercentRankTransform().fit([0., 0.5, 1.], [0., 0.5, 1.])
    predictor = Class1PresentationPredictor(
        affinity_predictor=object(), processing_predictor_with_flanks=object(),
        processing_predictor_without_flanks=object(), weights_dataframe=weights,
        percent_rank_transform=curve)
    monkeypatch.setattr(predictor, "predict_processing",
                        lambda **kwargs: [0., 0.5, 1., np.nan])
    monkeypatch.setattr(predictor, "predict_affinity", lambda **kwargs: pd.DataFrame(
        {"peptide": ["SIINFEKL"] * 4, "peptide_num": range(4), "affinity": [100.] * 4}))
    flanks = ["A"] * 4 if with_flanks else None
    kwargs = dict(peptides=["SIINFEKL"] * 4, alleles=[A],
                  n_flanks=flanks, c_flanks=flanks, verbose=0)
    actual = predictor.predict(**kwargs)
    predictor._models_cache[name] = predictor.get_model(name)
    expected = predictor.predict(**kwargs)
    pd.testing.assert_frame_equal(actual, expected, atol=1e-15, rtol=1e-15)
    assert np.isnan(actual.presentation_score.iloc[-1])
