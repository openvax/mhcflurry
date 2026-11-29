# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import hashlib
import json
import pathlib
import re
import subprocess

import pytest

from mhcflurry.version import __version__ as PACKAGE_VERSION


REPO = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "release" / "validate_release_provenance.py"
RELEASE_VERSION = re.match(r"\d+\.\d+\.\d+", PACKAGE_VERSION).group()


def load_module():
    spec = importlib.util.spec_from_file_location(
        "validate_release_provenance_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_model_info(run_dir, version, commit=None, workflow_id="run-123"):
    if commit is None:
        commit = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            text=True,
        ).strip()
    paths = [
        run_dir / "affinity" / "models.combined" / "info.txt",
        run_dir / "presentation" / "models" / "info.txt",
        run_dir / "processing" / "models.selected.with_flanks" / "info.txt",
    ]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "package\tmhcflurry %s\n"
            "git commit\t%s\n"
            "workflow id\t%s\n" % (version, commit, workflow_id)
        )


def sha256(path):
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def write_holdout_proof(run_dir, overlap=0):
    holdout_dir = run_dir / "release_holdout"
    holdout_dir.mkdir(parents=True, exist_ok=True)
    records = {}
    for filename in (
            "affinity_pmhcs.csv",
            "affinity_samples.csv",
            "processing_samples.csv",
            "presentation_samples.csv"):
        path = holdout_dir / filename
        path.write_text("value\n")
        records[filename] = {"rows": 0, "sha256": sha256(path)}
    policy_path = holdout_dir / "policy.json"
    policy_path.write_text(json.dumps({
        "schema_version": 1,
        "evaluation_hit_counts": {"monoallelic": 1, "multiallelic": 1},
        "holdout_files": records,
    }))
    (holdout_dir / "validation.json").write_text(json.dumps({
        "schema_version": 1,
        "policy_sha256": sha256(policy_path),
        "holdout_files": records,
        "affinity_overlap_rows": overlap,
        "processing_overlap_rows": 0,
        "presentation_overlap_rows": 0,
    }))


def test_collect_provenance_accepts_matching_release_candidate(tmp_path):
    module = load_module()
    write_model_info(tmp_path, PACKAGE_VERSION)
    write_holdout_proof(tmp_path)

    result = module.collect_provenance(
        repo=REPO,
        run_dir=tmp_path,
        release=RELEASE_VERSION,
        workflow_id="run-123",
        processing_variants=["with_flanks"],
        require_artifacts=True,
        allow_dirty_repo=True,
        expected_artifact_workflow_id="run-123",
    )

    assert result["release_base_version"] == RELEASE_VERSION
    assert result["source"]["package_version"] == PACKAGE_VERSION
    assert result["workflow_id"] == "run-123"
    assert {
        item["package_version"] for item in result["artifacts"].values()
    } == {PACKAGE_VERSION}


def test_collect_provenance_rejects_mislabeled_model(tmp_path):
    module = load_module()
    other_version = "999.0.0" if RELEASE_VERSION != "999.0.0" else "998.0.0"
    write_model_info(tmp_path, other_version)
    write_holdout_proof(tmp_path)

    with pytest.raises(ValueError, match=re.escape(
            "%s, not release %s" % (other_version, RELEASE_VERSION))):
        module.collect_provenance(
            repo=REPO,
            run_dir=tmp_path,
            release=RELEASE_VERSION,
            processing_variants=["with_flanks"],
            require_artifacts=True,
            allow_dirty_repo=True,
            expected_artifact_workflow_id="run-123",
        )


def test_collect_provenance_rejects_missing_model_info(tmp_path):
    module = load_module()

    with pytest.raises(ValueError, match="Missing required model provenance"):
        module.collect_provenance(
            repo=REPO,
            run_dir=tmp_path,
            release=RELEASE_VERSION,
            processing_variants=["with_flanks"],
            require_artifacts=True,
            allow_dirty_repo=True,
            expected_artifact_workflow_id="run-123",
        )


@pytest.mark.parametrize(
    ("variants", "message"),
    [
        (["with_flanks", "../../outside"], "Unknown processing variant"),
        (["with_flanks", "with_flanks"], "Duplicate processing variant"),
    ],
)
def test_artifact_paths_reject_invalid_processing_variants(
        tmp_path, variants, message):
    module = load_module()
    with pytest.raises(ValueError, match=message):
        module.artifact_info_paths(tmp_path, variants)


def test_collect_provenance_rejects_model_from_another_commit(tmp_path):
    module = load_module()
    write_model_info(tmp_path, PACKAGE_VERSION, commit="deadbeef")
    write_holdout_proof(tmp_path)

    with pytest.raises(ValueError, match="does not match source commit"):
        module.collect_provenance(
            repo=REPO,
            run_dir=tmp_path,
            release=RELEASE_VERSION,
            workflow_id="run-123",
            processing_variants=["with_flanks"],
            require_artifacts=True,
            allow_dirty_repo=True,
            expected_artifact_workflow_id="run-123",
        )


def test_collect_provenance_records_separate_postprocess_source(tmp_path):
    module = load_module()
    write_model_info(
        tmp_path,
        PACKAGE_VERSION,
        commit="training-commit",
        workflow_id="training-run",
    )
    write_holdout_proof(tmp_path)

    result = module.collect_provenance(
        repo=REPO,
        run_dir=tmp_path,
        release=RELEASE_VERSION,
        workflow_id="evaluation-run",
        processing_variants=["with_flanks"],
        require_artifacts=True,
        allow_dirty_repo=True,
        allow_artifact_source_mismatch=True,
    )

    assert result["artifact_training"] == {
        "git_commit": "training-commit",
        "workflow_id": "training-run",
        "matches_evaluation_source": False,
    }
    assert result["source"]["git_commit"] != "training-commit"


def test_cli_records_separate_postprocess_source(tmp_path, capsys):
    module = load_module()
    write_model_info(
        tmp_path,
        PACKAGE_VERSION,
        commit="training-commit",
        workflow_id="training-run",
    )
    write_holdout_proof(tmp_path)

    assert module.main([
        "--repo", str(REPO),
        "--run-dir", str(tmp_path),
        "--release", RELEASE_VERSION,
        "--workflow-id", "evaluation-run",
        "--processing-variants", "with_flanks",
        "--require-artifacts",
        "--allow-dirty-repo",
        "--allow-artifact-source-mismatch",
    ]) == 0

    result = json.loads(capsys.readouterr().out)
    assert result["artifact_training"]["git_commit"] == "training-commit"
    assert result["artifact_training"]["matches_evaluation_source"] is False


def test_collect_provenance_rejects_inconsistent_artifact_commits(tmp_path):
    module = load_module()
    write_model_info(
        tmp_path,
        PACKAGE_VERSION,
        commit="training-commit",
        workflow_id="training-run",
    )
    affinity_info = tmp_path / "affinity" / "models.combined" / "info.txt"
    affinity_info.write_text(
        affinity_info.read_text().replace(
            "git commit\ttraining-commit",
            "git commit\tanother-commit",
        )
    )
    write_holdout_proof(tmp_path)

    with pytest.raises(ValueError, match="do not agree on git commit"):
        module.collect_provenance(
            repo=REPO,
            run_dir=tmp_path,
            release=RELEASE_VERSION,
            workflow_id="evaluation-run",
            processing_variants=["with_flanks"],
            require_artifacts=True,
            allow_dirty_repo=True,
            allow_artifact_source_mismatch=True,
        )


def test_collect_provenance_allows_later_evaluation_workflow(tmp_path):
    module = load_module()
    write_model_info(tmp_path, PACKAGE_VERSION, workflow_id="training-run")
    write_holdout_proof(tmp_path)

    result = module.collect_provenance(
        repo=REPO,
        run_dir=tmp_path,
        release=RELEASE_VERSION,
        workflow_id="evaluation-run",
        processing_variants=["with_flanks"],
        require_artifacts=True,
        allow_dirty_repo=True,
    )

    assert result["workflow_id"] == "evaluation-run"
    assert result["artifacts"]["affinity"]["workflow_id"] == "training-run"


def test_collect_artifact_provenance_without_git_checkout(tmp_path):
    module = load_module()
    write_model_info(
        tmp_path,
        PACKAGE_VERSION,
        commit="remote-commit",
        workflow_id="remote-run",
    )

    result = module.collect_artifact_provenance(
        run_dir=tmp_path,
        release=RELEASE_VERSION,
        processing_variants=["with_flanks"],
        require_artifacts=True,
        expected_artifact_git_commit="remote-commit",
        expected_artifact_workflow_id="remote-run",
    )

    assert result["affinity"]["git_commit"] == "remote-commit"


def test_artifact_only_cli_requires_expected_identity(tmp_path):
    module = load_module()
    write_model_info(tmp_path, PACKAGE_VERSION)
    write_holdout_proof(tmp_path)

    with pytest.raises(SystemExit, match="expected-artifact-git-commit"):
        module.main([
            "--artifact-only",
            "--run-dir", str(tmp_path),
            "--release", RELEASE_VERSION,
            "--require-artifacts",
        ])


def test_collect_provenance_requires_holdout_proof(tmp_path):
    module = load_module()
    write_model_info(tmp_path, PACKAGE_VERSION)

    with pytest.raises(ValueError, match="Missing required release holdout"):
        module.collect_provenance(
            repo=REPO,
            run_dir=tmp_path,
            release=RELEASE_VERSION,
            processing_variants=["with_flanks"],
            require_artifacts=True,
            allow_dirty_repo=True,
        )


def test_collect_provenance_rejects_holdout_overlap(tmp_path):
    module = load_module()
    write_model_info(tmp_path, PACKAGE_VERSION)
    write_holdout_proof(tmp_path, overlap=1)

    with pytest.raises(ValueError, match="contains overlap"):
        module.collect_provenance(
            repo=REPO,
            run_dir=tmp_path,
            release=RELEASE_VERSION,
            processing_variants=["with_flanks"],
            require_artifacts=True,
            allow_dirty_repo=True,
        )


def test_packaging_preserves_explicit_original_training_version(tmp_path):
    module = load_module()
    # Keep this fixture outside the release family as package versions advance.
    other_major = int(RELEASE_VERSION.split(".")[0]) + 1
    trained_version = f"{other_major}.0.0rc3"
    write_model_info(tmp_path, trained_version)
    write_holdout_proof(tmp_path)
    kwargs = dict(
        repo=REPO, run_dir=tmp_path, release=RELEASE_VERSION,
        processing_variants=["with_flanks"], require_artifacts=True,
        allow_dirty_repo=True)
    with pytest.raises(ValueError, match="not release"):
        module.collect_provenance(**kwargs)
    result = module.collect_provenance(
        **kwargs, training_package_version=trained_version)
    assert result["release"] == RELEASE_VERSION
    assert result["artifacts"]["affinity"]["package_version"] == trained_version
    assert result["expected_training_package_version"] == trained_version
    with pytest.raises(ValueError, match="does not match explicit"):
        module.collect_provenance(
            **kwargs, training_package_version=f"{other_major}.0.0rc2")


def test_validate_presentation_component_weights_catches_mismatch(tmp_path):
    module = load_module()
    write_model_info(tmp_path, PACKAGE_VERSION)
    write_holdout_proof(tmp_path)

    def write_component(path, content):
        path.mkdir(parents=True, exist_ok=True)
        (path / "manifest.csv").write_text("model_name\nm0\n")
        (path / "weights_m0.npz").write_bytes(content)

    write_component(tmp_path / "affinity" / "models.combined", b"aff-weights")
    write_component(
        tmp_path / "presentation" / "models" / "affinity_predictor",
        b"aff-weights")
    write_component(
        tmp_path / "processing" / "models.selected.no_flank", b"no-flank")
    write_component(
        tmp_path / "presentation" / "models" /
        "processing_predictor_without_flanks", b"no-flank")
    write_component(
        tmp_path / "processing" / "models.selected.with_flanks", b"long-flank")
    write_component(
        tmp_path / "presentation" / "models" /
        "processing_predictor_with_flanks", b"long-flank")

    result = module.collect_provenance(
        repo=REPO,
        run_dir=tmp_path,
        release=RELEASE_VERSION,
        processing_variants=["with_flanks"],
        require_artifacts=True,
        allow_dirty_repo=True,
    )
    assert result["presentation_component_weights"]["affinity"]["matches"] is True
    assert result["presentation_component_weights"]["processing.with_flanks"]["matches"] is True

    # A mismatch in with-flanks fails unless explicitly opted in.
    (tmp_path / "presentation" / "models" /
     "processing_predictor_with_flanks" / "weights_m0.npz").write_bytes(b"hybrid")
    with pytest.raises(ValueError, match="processing.with_flanks weights do not match"):
        module.collect_provenance(
            repo=REPO,
            run_dir=tmp_path,
            release=RELEASE_VERSION,
            processing_variants=["with_flanks"],
            require_artifacts=True,
            allow_dirty_repo=True,
        )
    allowed = module.collect_provenance(
        repo=REPO,
        run_dir=tmp_path,
        release=RELEASE_VERSION,
        processing_variants=["with_flanks"],
        require_artifacts=True,
        allow_dirty_repo=True,
        allow_processing_with_flanks_mismatch=True,
    )
    assert allowed["presentation_component_weights"]["processing.with_flanks"][
        "allowed_mismatch"] is True

    # Affinity mismatches are never permitted.
    (tmp_path / "presentation" / "models" /
     "affinity_predictor" / "weights_m0.npz").write_bytes(b"different-aff")
    with pytest.raises(ValueError, match="affinity weights do not match"):
        module.collect_provenance(
            repo=REPO,
            run_dir=tmp_path,
            release=RELEASE_VERSION,
            processing_variants=["with_flanks"],
            require_artifacts=True,
            allow_dirty_repo=True,
            allow_processing_with_flanks_mismatch=True,
        )


def test_validate_provenance_record_supports_artifact_only_and_checkout(
        tmp_path, capsys):
    """Regression suite for #430: consumer supports both schema-v2 shapes."""
    from mhcflurry.cli import compare_models

    module = load_module()
    commit = "034c5da45588ad41b8a576ba23246d171a0c2139"
    workflow_id = "pr433-full-20260928"
    write_model_info(tmp_path, PACKAGE_VERSION, commit=commit, workflow_id=workflow_id)
    write_holdout_proof(tmp_path, overlap=0)

    # 1. Real --artifact-only CLI schema passes.
    assert module.main([
        "--artifact-only",
        "--run-dir", str(tmp_path),
        "--release", RELEASE_VERSION,
        "--workflow-id", workflow_id,
        "--processing-variants", "with_flanks",
        "--require-artifacts",
        "--expected-artifact-git-commit", commit,
        "--expected-artifact-workflow-id", workflow_id,
    ]) == 0
    artifact_only_prov = json.loads(capsys.readouterr().out)
    assert "git_commit" not in artifact_only_prov["source"]
    assert artifact_only_prov["source"]["expected_git_commit"] == commit

    clean_attestation = {
        "git_commit": commit,
        "tracked_worktree_dirty": False,
    }
    summary = module.validate_provenance_record(
        artifact_only_prov,
        expected_git_commit=commit,
        expected_workflow_id=workflow_id,
        required_artifacts=("affinity", "presentation", "processing.with_flanks"),
        clean_checkout_attestation=clean_attestation,
        require_clean_checkout_attestation=True,
        require_completed_workflow=True,
        workflow_exit_code=0,
    )
    assert summary["schema_mode"] == "artifact_only"
    assert summary["git_commit"] == commit
    assert summary["workflow_id"] == workflow_id

    # compare_models._side_to_json also handles artifact-only provenance cleanly.
    (tmp_path / "release_provenance.json").write_text(
        json.dumps(artifact_only_prov))
    side_json = compare_models._side_to_json({
        "letter": "A",
        "spec": str(tmp_path),
        "label": "candidate",
        "paths": {},
    })
    assert side_json["release_provenance_summary"] == {
        "schema_version": 2,
        "schema_mode": "artifact_only",
        "git_commit": commit,
        "tracked_worktree_dirty": None,
        "workflow_id": workflow_id,
    }

    # 2. Checkout schema passes.
    checkout_prov = dict(artifact_only_prov)
    checkout_prov["source"] = {
        "package_version": PACKAGE_VERSION,
        "git_commit": commit,
        "tracked_worktree_dirty": False,
    }
    summary_checkout = module.validate_provenance_record(
        checkout_prov,
        expected_git_commit=commit,
        expected_workflow_id=workflow_id,
        required_artifacts=("affinity", "presentation", "processing.with_flanks"),
        require_completed_workflow=True,
        workflow_exit_code=0,
    )
    assert summary_checkout["schema_mode"] == "checkout"

    # 3. Wrong commit fails.
    with pytest.raises(ValueError, match="does not match expected"):
        module.validate_provenance_record(
            artifact_only_prov, expected_git_commit="deadbeef"
        )

    # 4. Wrong workflow fails.
    with pytest.raises(ValueError, match="workflow_id"):
        module.validate_provenance_record(
            artifact_only_prov,
            expected_git_commit=commit,
            expected_workflow_id="other-workflow",
        )

    # 5. Dirty checkout fails.
    dirty_checkout = dict(checkout_prov)
    dirty_checkout["source"] = dict(
        checkout_prov["source"], tracked_worktree_dirty=True
    )
    with pytest.raises(ValueError, match="dirty tracked worktree"):
        module.validate_provenance_record(
            dirty_checkout, expected_git_commit=commit
        )

    # 6. Dirty clean-checkout attestation fails.
    with pytest.raises(ValueError, match="dirty or unverified"):
        module.validate_provenance_record(
            artifact_only_prov,
            expected_git_commit=commit,
            clean_checkout_attestation={
                "git_commit": commit,
                "tracked_worktree_dirty": True,
            },
            require_clean_checkout_attestation=True,
        )

    # 7. Missing attestation fails when required.
    with pytest.raises(ValueError, match="requires a clean_checkout_attestation"):
        module.validate_provenance_record(
            artifact_only_prov,
            expected_git_commit=commit,
            require_clean_checkout_attestation=True,
        )

    # 8. Missing required artifact component fails.
    missing_comp = json.loads(json.dumps(artifact_only_prov))
    del missing_comp["artifacts"]["presentation"]
    with pytest.raises(ValueError, match="missing required artifact"):
        module.validate_provenance_record(
            missing_comp,
            expected_git_commit=commit,
            required_artifacts=("affinity", "presentation"),
        )

    # 9. Artifact commit mismatch fails.
    bad_art = json.loads(json.dumps(artifact_only_prov))
    bad_art["artifacts"]["affinity"]["git_commit"] = "other-commit"
    with pytest.raises(ValueError, match="does not match pinned commit"):
        module.validate_provenance_record(bad_art, expected_git_commit=commit)

    # 10. Unsuccessful or missing workflow completion fails.
    for exit_code in (None, 1):
        with pytest.raises(ValueError, match="did not complete cleanly"):
            module.validate_provenance_record(
                artifact_only_prov,
                expected_git_commit=commit,
                require_completed_workflow=True,
                workflow_exit_code=exit_code,
            )

    # 11. Non-zero training/holdout overlap fails.
    overlap_prov = json.loads(json.dumps(artifact_only_prov))
    overlap_prov["release_holdout"]["overlap_rows"]["affinity_overlap_rows"] = 3
    with pytest.raises(ValueError, match="non-zero holdout overlap"):
        module.validate_provenance_record(
            overlap_prov, expected_git_commit=commit
        )
