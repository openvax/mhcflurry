"""Regression tests for cluster submission work directory allocation (#635)."""

import os
import pickle
import time as time_module
from types import SimpleNamespace

from mhcflurry.cluster_parallelism import cluster_results

# Fixed wall-clock second shared by every submission in these tests.
FROZEN_TIME = 1764490000.0


def _freeze_clock(monkeypatch):
    fake_time = SimpleNamespace(
        time=lambda: FROZEN_TIME,
        sleep=time_module.sleep,
    )
    monkeypatch.setattr("mhcflurry.cluster_parallelism.time", fake_time)


def _install_synchronous_fake_worker(monkeypatch, launches):
    def fake_check_call(cmd, shell=False):
        launches.append(cmd)
        # Extract the item work dir from "... < /path/to/item/run.0.sh".
        script_path = cmd.split("<", 1)[1].strip().strip("'\"")
        item_workdir = os.path.dirname(script_path)
        with open(os.path.join(item_workdir, "result"), "wb") as fd:
            pickle.dump("ok", fd)
        os.mkdir(os.path.join(item_workdir, "COMPLETE"))

    monkeypatch.setattr("subprocess.check_call", fake_check_call)


def _submission_work_dirs(launches):
    work_dirs = []
    for cmd in launches:
        script_path = cmd.split("<", 1)[1].strip().strip("'\"")
        item_workdir = os.path.dirname(script_path)
        work_dirs.append(os.path.dirname(item_workdir))
    return work_dirs


def _run_submission(results_workdir):
    gen = cluster_results(
        work_function=abs,
        work_items=[{"x": 1}],
        results_workdir=str(results_workdir),
        submit_command="echo submit",
    )
    assert list(gen) == ["ok"]


def test_simultaneous_submissions_do_not_collide(tmp_path, monkeypatch):
    # Two submissions started in the same wall-clock second against the
    # same results root must both run, in distinct directories, instead
    # of the second failing with FileExistsError (#635).
    _freeze_clock(monkeypatch)
    launches = []
    _install_synchronous_fake_worker(monkeypatch, launches)

    results_workdir = tmp_path / "cluster_runs"
    _run_submission(results_workdir)
    _run_submission(results_workdir)

    work_dirs = _submission_work_dirs(launches)
    assert len(work_dirs) == 2
    assert work_dirs[0] != work_dirs[1]
    for work_dir in work_dirs:
        assert os.path.isdir(work_dir)
        assert os.path.dirname(work_dir) == str(results_workdir)
        assert os.path.basename(work_dir).startswith(
            "%d-" % int(FROZEN_TIME))


def test_submission_ignores_preexisting_timestamp_directory(
        tmp_path, monkeypatch):
    # A directory left by an earlier submission using the legacy
    # seconds-only name must not block a new submission in that second.
    _freeze_clock(monkeypatch)
    launches = []
    _install_synchronous_fake_worker(monkeypatch, launches)

    results_workdir = tmp_path / "cluster_runs"
    legacy_dir = results_workdir / str(int(FROZEN_TIME))
    legacy_dir.mkdir(parents=True)

    _run_submission(results_workdir)

    work_dirs = _submission_work_dirs(launches)
    assert len(work_dirs) == 1
    assert work_dirs[0] != str(legacy_dir)
    assert os.path.isdir(work_dirs[0])


def test_submission_creates_missing_nested_results_root(
        tmp_path, monkeypatch):
    _freeze_clock(monkeypatch)
    launches = []
    _install_synchronous_fake_worker(monkeypatch, launches)

    results_workdir = tmp_path / "nested" / "cluster_runs"
    _run_submission(results_workdir)

    work_dirs = _submission_work_dirs(launches)
    assert len(work_dirs) == 1
    assert os.path.dirname(work_dirs[0]) == str(results_workdir)
    assert os.path.isdir(work_dirs[0])
