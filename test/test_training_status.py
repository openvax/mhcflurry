"""Release progress, telemetry and offline status reports."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from mhcflurry import training_status as status
from mhcflurry.cli.main import main


def test_resumed_progress_and_offline_report(tmp_path, monkeypatch, capsys):
    remote = tmp_path / "remote"
    monkeypatch.setenv("MHCFLURRY_STATUS_DIR", str(remote))
    monkeypatch.setenv("MHCFLURRY_STATUS_HELD_OUT", "10")
    status.update_status(remote, stage="processing", backend="ssh", now=10)
    status.update_status(remote, stage="processing", variant="with_flanks", now=40)
    items = [
        dict(
            work_item_name=f"model-{i}",
            hyperparameters={
                "minibatch_size": 512,
                "learning_rate": 0.0005,
                "unrelated": "omit",
            },
        )
        for i in range(12)
    ]
    monkeypatch.setattr(status.time, "time", lambda: 100)
    saved = status.model_progress(items, items[7:])
    assert status.training_status(remote)["progress"]["eta_seconds"] is None
    monkeypatch.setattr(status.time, "time", lambda: 160)
    status.model_started("model-9", {"minibatch_size": 64})
    status.model_started("model-10", items[10]["hyperparameters"])
    saved("model-9")
    local = tmp_path / "copy"
    (local / "status").mkdir(parents=True)
    shutil.copy(remote / "status/current.json", local / "status")
    main(["training-status", "--run-dir", str(local), "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report == status.training_status(remote)
    assert report["stage_elapsed_seconds"] == 150
    assert report["variant_elapsed_seconds"] == 120
    assert report["progress"]["models_per_hour"] == 60
    assert report["progress"]["eta_seconds"] == 240
    assert list(report["progress"]["active"]) == ["model-10"]
    assert report["progress"]["active"]["model-10"] == dict(
        held_out_samples=10, learning_rate=0.0005, minibatch_size=512
    )
    main(["training-status", "--run-dir", str(local)])
    text = capsys.readouterr().out
    assert all(
        word in text for word in ("ssh", "processing", "with_flanks", "8/12", "67%", "0:04:00")
    )
    assert status.training_status(local, now=300)["stale"]
    status.update_status(remote, gpus=[], now=2000)
    assert status.training_status(remote)["progress"]["stalled"]
    status.update_status(remote, stage="processing", variant="no_flank", now=2005)
    assert status.training_status(remote)["progress"] is None
    assert status.training_status(remote)["stage_started_at"] == 10


def test_gpu_readings_are_sampled_on_worker_only(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("MHCFLURRY_GPU_TELEMETRY", raising=False)
    assert status.gpu_snapshot() == []
    tool = tmp_path / "nvidia-smi"
    tool.write_text("#!/bin/sh\necho '0, 99, 17408, 135.5'\necho '1, 71, 2048, [N/A]'\n")
    tool.chmod(0o755)
    status.update_status(tmp_path, stage="affinity", gpus=status.gpu_snapshot())
    tool.unlink()
    data = status.training_status(tmp_path)
    assert data["gpus"][1]["power_watts"] is None
    assert "GPU0  99%  17408 MiB  135.5 W" in status.format_training_status(data)


def test_failure_and_late_heartbeat(tmp_path, monkeypatch):
    monkeypatch.setenv("MHCFLURRY_GPU_TELEMETRY", "0")
    with pytest.raises(subprocess.CalledProcessError):
        with status.monitored_stage(tmp_path, "eval"):
            raise subprocess.CalledProcessError(9, ["evaluate"])
    before = status.training_status(tmp_path)
    status.update_status(tmp_path, gpus=[])
    assert status.training_status(tmp_path) == before
    assert before["state"] == "failed" and "9" in before["error"]
    assert len((tmp_path / "status/events.jsonl").read_text().splitlines()) >= 1


def test_heartbeat_and_model_saves_preserve_each_other(tmp_path):
    status.update_status(tmp_path, stage="affinity", completed=0, total=30, now=1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for count in range(1, 31):
            future = pool.submit(status.update_status, tmp_path, gpus=[], now=count + 1)
            status.update_status(tmp_path, completed=count, now=count + 1)
            future.result()
            snapshot = status.training_status(tmp_path)
            assert snapshot["progress"]["completed"] == count
    assert len(snapshot["progress"]["samples"]) == 21
    assert snapshot["progress"]["eta_seconds"] == 0
    events = (tmp_path / "status/events.jsonl").read_text().splitlines()
    assert [json.loads(row)["completed"] for row in events] == list(range(31))


def test_shell_writer_and_cli_errors(tmp_path):
    writer = [sys.executable, str(Path(status.__file__)), str(tmp_path)]
    with pytest.raises(SystemExit, match="2"):
        main(["training-status", "--run-dir", str(tmp_path)])
    subprocess.run([*writer, "--stage", "presentation"], check=True)
    subprocess.run([*writer, "--exit-code", "3"], check=True)
    assert status.training_status(tmp_path)["error"] == "presentation exited with status 3"
    (tmp_path / "status/current.json").write_text("{")
    with pytest.raises(SystemExit, match="2"):
        main(["training-status", "--run-dir", str(tmp_path)])


def test_full_workflow_reports_failed_preparation(tmp_path, monkeypatch):
    """Stop at the first download and verify the shell trap preserves its exit code."""
    import os

    repo = Path(__file__).resolve().parents[1]
    download = tmp_path / "mhcflurry-downloads"
    download.write_text("#!/bin/sh\nexit 17\n")
    download.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("REPO", str(repo))
    monkeypatch.setenv("MHCFLURRY_OUT", str(tmp_path))
    monkeypatch.setenv("MHCFLURRY_STATUS_BACKEND", "brev-existing")
    monkeypatch.setenv("MHCFLURRY_GPU_TELEMETRY", "0")
    result = subprocess.run(
        ["bash", str(repo / "scripts/training/pan_allele_release_full.sh")],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 17, result.stderr
    report = status.training_status(tmp_path)
    assert report["backend"] == "brev-existing"
    assert report["error"] == "preparation exited with status 17"
