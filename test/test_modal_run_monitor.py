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

"""Unit tests for #442 and #446 Modal monitor and timeout-resume guards."""

import hashlib
import importlib.util
import json
import pathlib
import types

import pytest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "training" / "modal_run_monitor.py"


def load_module():
    spec = importlib.util.spec_from_file_location(
        "modal_run_monitor_under_test", SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_read_status_json_recovers_from_transient_malformed_nul_bytes():
    """#446: malformed-then-valid JSON (including leading NULs) recovers cleanly."""
    mod = load_module()
    # Leading 4 NUL bytes caused json.loads(bytes) to guess utf-32-be and crash.
    bad_bytes = b"\x00\x00\x00\x00truncated"
    good_bytes = json.dumps({"state": "running", "stage": "calibration"}).encode("utf-8")
    responses = iter([bad_bytes, b'{"state": "run', good_bytes])

    result = mod.read_status_json_strict_utf8(
        lambda: next(responses), max_attempts=3
    )
    assert result.ok is True
    assert result.kind == "ok"
    assert result.attempts == 3
    assert result.data == {"state": "running", "stage": "calibration"}


def test_read_status_json_retains_malformed_bytes_and_digest_on_persistent_corruption(
        tmp_path):
    """#446: persistent corruption retains original bytes, sha256, and error."""
    mod = load_module()
    corrupt = b"\x00\x00\x00\x00\xff\xfe"

    result = mod.read_status_json_strict_utf8(
        lambda: corrupt,
        max_attempts=3,
        diagnostic_dir=tmp_path,
    )
    assert result.ok is False
    assert result.kind == "unreadable"
    assert result.attempts == 3
    assert result.error_type == "UnicodeDecodeError"
    assert result.malformed_bytes == corrupt
    expected_sha = hashlib.sha256(corrupt).hexdigest()
    assert result.malformed_sha256 == expected_sha
    assert (tmp_path / ("malformed_status_%s.bin" % expected_sha[:12])).read_bytes() == corrupt
    meta = json.loads(
        (tmp_path / ("malformed_status_%s.json" % expected_sha[:12])).read_text()
    )
    assert meta["sha256"] == expected_sha
    assert meta["error_type"] == "UnicodeDecodeError"


def test_read_status_json_handles_missing_status():
    mod = load_module()

    def _missing():
        raise FileNotFoundError("run_status.json not yet written")

    result = mod.read_status_json_strict_utf8(_missing, max_attempts=3)
    assert result.ok is False
    assert result.kind == "missing"
    assert result.attempts == 1


def test_monitor_completion_and_failure_notifications_survive_earlier_warning(tmp_path):
    """#446: warning alert must never suppress later completion or real failure."""
    mod = load_module()
    ledger_path = tmp_path / "notifications.json"
    ledger = mod.MonitorNotificationLedger(ledger_path)

    bad = mod.StatusReadResult(
        ok=False,
        kind="unreadable",
        attempts=3,
        error_type="UnicodeDecodeError",
        error_message="invalid start byte",
        malformed_sha256="abc123",
    )

    # Poll 1 & 2: transient warnings, never launch training.
    d1 = mod.evaluate_status_poll(bad, consecutive_unreadable=0, ledger=ledger)
    assert d1.action == "continue"
    assert d1.should_notify is True
    assert d1.allow_resume is False
    assert d1.consecutive_unreadable == 1

    d2 = mod.evaluate_status_poll(
        bad, consecutive_unreadable=d1.consecutive_unreadable, ledger=ledger
    )
    assert d2.action == "continue"
    assert d2.should_notify is False  # same transient warning deduplicated
    assert d2.allow_resume is False
    assert d2.consecutive_unreadable == 2

    # Poll 3: 3 consecutive unreadable polls escalate needs_attention, still no resume.
    d3 = mod.evaluate_status_poll(
        bad, consecutive_unreadable=d2.consecutive_unreadable, ledger=ledger
    )
    assert d3.action == "needs_attention"
    assert d3.should_notify is True
    assert d3.allow_resume is False

    # Later valid completion MUST still emit a notification (not suppressed by earlier alert!).
    ok_done = mod.StatusReadResult(
        ok=True, kind="ok", data={"state": "completed", "exit_code": 0}, attempts=1
    )
    d4 = mod.evaluate_status_poll(
        ok_done, consecutive_unreadable=d3.consecutive_unreadable, ledger=ledger
    )
    assert d4.action == "completed"
    assert d4.should_notify is True
    assert d4.consecutive_unreadable == 0

    # Reload persisted ledger: duplicate completion notification IS deduplicated.
    reloaded = mod.MonitorNotificationLedger(ledger_path)
    d5 = mod.evaluate_status_poll(ok_done, consecutive_unreadable=0, ledger=reloaded)
    assert d5.action == "completed"
    assert d5.should_notify is False

    # Real training failure is a distinct event and still notifies.
    failed = mod.StatusReadResult(
        ok=True,
        kind="ok",
        data={"state": "failed", "exit_code": 1, "error_kind": "oom"},
        attempts=1,
    )
    d6 = mod.evaluate_status_poll(failed, consecutive_unreadable=0, ledger=reloaded)
    assert d6.action == "training_failed"
    assert d6.should_notify is True
    assert d6.allow_resume is False


def test_monitor_deadline_escalation_on_unreadable_status():
    mod = load_module()
    ledger = mod.MonitorNotificationLedger()
    bad = mod.StatusReadResult(
        ok=False, kind="missing", attempts=1, error_type="FileNotFoundError"
    )
    decision = mod.evaluate_status_poll(
        bad,
        consecutive_unreadable=0,
        ledger=ledger,
        deadline_exceeded=True,
    )
    assert decision.action == "needs_attention"
    assert decision.state == "deadline_exceeded"
    assert decision.should_notify is True
    assert decision.allow_resume is False


def test_stop_modal_app_accepts_already_stopped_after_timeout(tmp_path):
    """#442: modal app stop exit 1 on already-stopped app succeeds when verified."""
    mod = load_module()
    submissions = []

    def fake_run(cmd):
        assert cmd == ["modal", "app", "stop", "ap-timeout-1", "--yes"]
        return types.SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="App is already stopped: ap-timeout-1\n",
        )

    record = mod.coordinate_timeout_resume(
        "ap-timeout-1",
        state_path=tmp_path / "resume_state.json",
        inspect_app_fn=lambda _id: {"state": "stopped"},
        list_containers_fn=lambda _id: [],
        submit_resume_fn=lambda: submissions.append("window2") or {"app_id": "ap-win2"},
        run_cmd_fn=fake_run,
    )
    assert record["already_stopped"] is True
    assert record["stop_returncode"] == 1
    assert "already stopped" in record["stop_stderr"]
    assert record["receipt"] == {"app_id": "ap-win2"}
    assert submissions == ["window2"]

    # Duplicate submission guard blocks a second continuation when max_resumes=1.
    with pytest.raises(mod.ResumeGuardError, match="Resume limit reached"):
        mod.coordinate_timeout_resume(
            "ap-win2",
            state_path=tmp_path / "resume_state.json",
            inspect_app_fn=lambda _id: {"state": "stopped"},
            list_containers_fn=lambda _id: [],
            submit_resume_fn=lambda: submissions.append("window3") or {},
            run_cmd_fn=fake_run,
        )
    assert submissions == ["window2"]


def test_stop_modal_app_handles_live_app_and_rejects_genuine_stop_error():
    """#442: live app stop works; genuine stop error retains stderr and fails."""
    mod = load_module()

    # Live app stops cleanly (rc=0, 0 containers).
    ok = mod.stop_modal_app_idempotent(
        "ap-live",
        inspect_app_fn=lambda _id: {"state": "stopped"},
        list_containers_fn=lambda _id: [],
        run_cmd_fn=lambda _cmd: types.SimpleNamespace(
            returncode=0, stdout="Stopped\n", stderr=""
        ),
    )
    assert ok.already_stopped is False
    assert ok.active_container_count == 0

    # Genuine stop error (rc=1 while app is still running) raises with stderr preserved.
    with pytest.raises(mod.ModalStopError, match="permission denied") as exc:
        mod.stop_modal_app_idempotent(
            "ap-stuck",
            inspect_app_fn=lambda _id: {"state": "ephemeral"},
            list_containers_fn=lambda _id: [],
            run_cmd_fn=lambda _cmd: types.SimpleNamespace(
                returncode=1, stdout="", stderr="RPC error: permission denied\n"
            ),
        )
    assert exc.value.returncode == 1
    assert "permission denied" in exc.value.stderr
    assert exc.value.app_state == "ephemeral"


def test_resume_blocks_overlapping_containers_and_uncertain_submission(tmp_path):
    """#442: overlapping containers and uncertain submissions block launch."""
    mod = load_module()
    submissions = []

    # Active container during stop check raises ModalStopError.
    with pytest.raises(mod.ModalStopError, match="active container"):
        mod.coordinate_timeout_resume(
            "ap-overlap",
            state_path=tmp_path / "state1.json",
            inspect_app_fn=lambda _id: {"state": "stopped"},
            list_containers_fn=lambda _id: ["ta-123"],
            submit_resume_fn=lambda: submissions.append("should-not-run") or {},
            run_cmd_fn=lambda _cmd: types.SimpleNamespace(
                returncode=0, stdout="", stderr=""
            ),
        )
    assert submissions == []

    # Container appearing on the pre-submit recheck raises ResumeGuardError.
    container_calls = iter([[], ["ta-late"]])
    with pytest.raises(mod.ResumeGuardError, match="pre-submit recheck"):
        mod.coordinate_timeout_resume(
            "ap-recheck",
            state_path=tmp_path / "state2.json",
            inspect_app_fn=lambda _id: {"state": "stopped"},
            list_containers_fn=lambda _id: next(container_calls),
            submit_resume_fn=lambda: submissions.append("should-not-run") or {},
            run_cmd_fn=lambda _cmd: types.SimpleNamespace(
                returncode=0, stdout="", stderr=""
            ),
        )
    assert submissions == []

    # Interrupted submission leaves uncertain_submission marker blocking retry.
    state_path = tmp_path / "state3.json"

    def _boom():
        raise ConnectionError("network drop mid-submit")

    with pytest.raises(ConnectionError):
        mod.coordinate_timeout_resume(
            "ap-drop",
            state_path=state_path,
            inspect_app_fn=lambda _id: {"state": "stopped"},
            list_containers_fn=lambda _id: [],
            submit_resume_fn=_boom,
            run_cmd_fn=lambda _cmd: types.SimpleNamespace(
                returncode=0, stdout="", stderr=""
            ),
        )

    with pytest.raises(mod.ResumeGuardError, match="uncertain state"):
        mod.coordinate_timeout_resume(
            "ap-drop",
            state_path=state_path,
            inspect_app_fn=lambda _id: {"state": "stopped"},
            list_containers_fn=lambda _id: [],
            submit_resume_fn=lambda: submissions.append("retry") or {},
            run_cmd_fn=lambda _cmd: types.SimpleNamespace(
                returncode=0, stdout="", stderr=""
            ),
        )
    assert submissions == []
