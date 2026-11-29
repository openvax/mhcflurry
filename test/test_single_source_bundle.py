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

"""Unit tests for #521: single-source presentation bundle aliases & packaging."""

import hashlib
import json
import pathlib
import re
import subprocess

import pytest
import yaml

from mhcflurry import downloads
from mhcflurry.cli import downloads_command
from mhcflurry.version import __version__ as PACKAGE_VERSION


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEPLOY_SCRIPT = REPO_ROOT / "scripts" / "release" / "deploy_trained_models.sh"
RELEASE_VERSION = re.match(r"\d+\.\d+\.\d+", PACKAGE_VERSION).group()


def _synthetic_metadata(include_aliases=True):
    pres_url = "https://example.invalid/models_class1_presentation.tar.bz2"
    entries = []
    if include_aliases:
        entries.extend([
            {
                "name": "models_class1_pan",
                "alias_of": "models_class1_presentation",
                "alias_subdir": "models/affinity_predictor",
                "default": False,
            },
            {
                "name": "models_class1_processing",
                "alias_of": "models_class1_presentation",
                "alias_subdir": "models/processing_predictor_with_flanks",
                "default": False,
            },
        ])
    entries.append({
        "name": "models_class1_presentation",
        "url": pres_url,
        "default": True,
    })
    return {
        "current-release": "3.0.0",
        "current-compatibility-version": 2,
        "bundles": {
            "models_class1_presentation": {
                "kind": "models",
                "description": "Presentation bundle",
            },
            "models_class1_pan": {
                "kind": "models",
                "description": "Pan-allele affinity models",
            },
            "models_class1_processing": {
                "kind": "models",
                "description": "Antigen processing models",
            },
        },
        "releases": {
            "3.0.0": {
                "compatibility-version": 2,
                "downloads": entries,
            },
        },
    }


def _configure_synthetic_release(monkeypatch, tmp_path, include_aliases=True):
    meta = _synthetic_metadata(include_aliases=include_aliases)
    monkeypatch.setattr(downloads, "_METADATA", meta)
    monkeypatch.setattr(downloads, "_DOWNLOADS_DIR", str(tmp_path / "3.0.0"))
    monkeypatch.setattr(downloads, "_CURRENT_RELEASE", "3.0.0")
    monkeypatch.setattr(downloads, "_MHCFLURRY_DEFAULT_CLASS1_MODELS_DIR", None)
    monkeypatch.setattr(
        downloads, "_MHCFLURRY_DEFAULT_CLASS1_PRESENTATION_MODELS_DIR", None
    )
    monkeypatch.setattr(
        downloads, "_MHCFLURRY_DEFAULT_CLASS1_PROCESSING_MODELS_DIR", None
    )
    return meta


@pytest.mark.parametrize("include_aliases", [True, False])
def test_single_source_release_resolves_default_paths_from_presentation(
        monkeypatch, tmp_path, include_aliases):
    _configure_synthetic_release(
        monkeypatch, tmp_path, include_aliases=include_aliases
    )

    pres_root = tmp_path / "3.0.0" / "models_class1_presentation" / "models"
    (pres_root / "affinity_predictor").mkdir(parents=True)
    (pres_root / "processing_predictor_with_flanks").mkdir(parents=True)
    (pres_root / "processing_predictor_without_flanks").mkdir(parents=True)

    assert pathlib.Path(downloads.get_default_class1_models_dir()) == (
        pres_root / "affinity_predictor"
    )
    assert pathlib.Path(downloads.get_default_class1_processing_models_dir()) == (
        pres_root / "processing_predictor_with_flanks"
    )
    if include_aliases:
        assert pathlib.Path(
            downloads.get_path("models_class1_pan", "models.combined")
        ) == (pres_root / "affinity_predictor")
        assert pathlib.Path(
            downloads.get_path(
                "models_class1_processing", "models.selected.with_flanks"
            )
        ) == (pres_root / "processing_predictor_with_flanks")
        assert pathlib.Path(
            downloads.get_path(
                "models_class1_processing", "models.selected.no_flank"
            )
        ) == (pres_root / "processing_predictor_without_flanks")

        # Inspecting an aliased download reflects presentation installation.
        info = downloads.inspect_download("models_class1_pan", release="3.0.0")
        assert info["downloaded"] is True
        assert info["alias_of"] == "models_class1_presentation"
        assert pathlib.Path(info["path"]) == pres_root / "affinity_predictor"

        # URLs resolve cleanly through the alias target.
        rel = downloads.get_release_downloads("3.0.0")
        assert downloads.get_download_urls(
            rel["models_class1_pan"]["metadata"], release="3.0.0"
        ) == ["https://example.invalid/models_class1_presentation.tar.bz2"]


def test_fetch_deduplicates_aliased_bundles_to_single_presentation_install(
        monkeypatch, tmp_path):
    _configure_synthetic_release(monkeypatch, tmp_path, include_aliases=True)

    installed = []

    def fake_install(download_name, release=None, **kwargs):
        installed.append((download_name, release))
        out = tmp_path / "3.0.0" / download_name
        out.mkdir(parents=True, exist_ok=True)
        return out

    monkeypatch.setattr(downloads_command, "install_download", fake_install)
    import datacache

    monkeypatch.setattr(datacache, "require_online", lambda *a, **kw: None)

    downloads_command.run([
        "--quiet",
        "fetch",
        "models_class1_pan",
        "models_class1_processing",
        "models_class1_presentation",
        "--release", "3.0.0",
    ])
    assert installed == [("models_class1_presentation", "3.0.0")]


def test_alias_validation_rejects_cycles_and_unknown_targets(monkeypatch, tmp_path):
    meta = {
        "current-release": "3.0.0",
        "current-compatibility-version": 2,
        "bundles": {},
        "releases": {
            "3.0.0": {
                "compatibility-version": 2,
                "downloads": [
                    {"name": "a", "alias_of": "b", "default": False},
                    {"name": "b", "alias_of": "a", "default": False},
                    {"name": "dangling", "alias_of": "missing", "default": False},
                ],
            }
        },
    }
    monkeypatch.setattr(downloads, "_METADATA", meta)
    monkeypatch.setattr(downloads, "_DOWNLOADS_DIR", str(tmp_path / "3.0.0"))
    monkeypatch.setattr(downloads, "_CURRENT_RELEASE", "3.0.0")

    with pytest.raises(ValueError, match="Circular download alias"):
        downloads.get_path("a", test_exists=False, release="3.0.0")
    with pytest.raises(ValueError, match="unknown bundle"):
        downloads.get_path("dangling", test_exists=False, release="3.0.0")


def test_deploy_trained_models_presentation_only_packages_single_tarball(tmp_path):
    """End-to-end check of deploy_trained_models.sh --presentation-only."""
    commit = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    run_dir = tmp_path / "run"

    def write_component(path, payload):
        path.mkdir(parents=True, exist_ok=True)
        (path / "manifest.csv").write_text("model_name,config_json\nm0,{}\n")
        (path / "weights_m0.npz").write_bytes(payload)
        (path / "info.txt").write_text(
            "package\tmhcflurry %s\ngit commit\t%s\nworkflow id\twf-1\n"
            % (PACKAGE_VERSION, commit)
        )

    write_component(run_dir / "affinity" / "models.combined", b"aff-w")
    (run_dir / "affinity" / "models.combined" / "percent_ranks.csv").write_text(
        "bin,HLA-A*02:01\n0,1.0\n"
    )
    write_component(run_dir / "processing" / "models.selected.no_flank", b"nf-w")
    write_component(run_dir / "processing" / "models.selected.with_flanks", b"wf-w")

    pres_dir = run_dir / "presentation" / "models"
    pres_dir.mkdir(parents=True, exist_ok=True)
    (pres_dir / "weights.csv").write_text("model_name,weight\nwith_flanks,1.0\n")
    (pres_dir / "percent_ranks.csv").write_text("bin,score\n0,0.5\n")
    (pres_dir / "info.txt").write_text(
        "package\tmhcflurry %s\ngit commit\t%s\nworkflow id\twf-1\n"
        % (PACKAGE_VERSION, commit)
    )
    write_component(pres_dir / "affinity_predictor", b"aff-w")
    write_component(pres_dir / "processing_predictor_without_flanks", b"nf-w")
    write_component(pres_dir / "processing_predictor_with_flanks", b"wf-w")

    holdout_dir = run_dir / "release_holdout"
    holdout_dir.mkdir(parents=True, exist_ok=True)
    records = {}
    for fname in (
        "affinity_pmhcs.csv",
        "affinity_samples.csv",
        "processing_samples.csv",
        "presentation_samples.csv",
    ):
        fpath = holdout_dir / fname
        fpath.write_text("value\n")
        records[fname] = {
            "rows": 0,
            "sha256": hashlib.sha256(fpath.read_bytes()).hexdigest(),
        }
    policy_path = holdout_dir / "policy.json"
    policy_path.write_text(json.dumps({
        "schema_version": 1,
        "evaluation_hit_counts": {"monoallelic": 1, "multiallelic": 1},
        "holdout_files": records,
    }))
    (holdout_dir / "validation.json").write_text(json.dumps({
        "schema_version": 1,
        "policy_sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest(),
        "holdout_files": records,
        "affinity_overlap_rows": 0,
        "processing_overlap_rows": 0,
        "presentation_overlap_rows": 0,
    }))

    assets_dir = tmp_path / "assets"
    proc = subprocess.run(
        [
            "bash",
            str(DEPLOY_SCRIPT),
            "--run-dir", str(run_dir),
            "--release", RELEASE_VERSION,
            "--github-release", RELEASE_VERSION,
            "--date", "20261129",
            "--assets-dir", str(assets_dir),
            "--allow-dirty-repo",
            "--presentation-only",
            "--package-only",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # Only the presentation tarball is built (no duplicate pan/processing tarballs).
    tarballs = sorted(p.name for p in assets_dir.glob("*.tar.bz2"))
    assert tarballs == ["models_class1_presentation.20261129.tar.bz2"]

    sha_lines = [
        line for line in (assets_dir / "SHA256SUMS").read_text().splitlines()
        if line.strip()
    ]
    assert len(sha_lines) == 1
    assert "models_class1_presentation.20261129.tar.bz2" in sha_lines[0]

    snippet = yaml.safe_load(
        (assets_dir / ("downloads.%s.snippet.yml" % RELEASE_VERSION)).read_text()
    )
    by_name = {
        item["name"]: item for item in snippet[RELEASE_VERSION]["downloads"]
    }
    assert by_name["models_class1_pan"] == {
        "name": "models_class1_pan",
        "alias_of": "models_class1_presentation",
        "alias_subdir": "models/affinity_predictor",
        "default": False,
    }
    assert by_name["models_class1_processing"] == {
        "name": "models_class1_processing",
        "alias_of": "models_class1_presentation",
        "alias_subdir": "models/processing_predictor_with_flanks",
        "default": False,
    }
    assert by_name["models_class1_presentation"]["default"] is True
