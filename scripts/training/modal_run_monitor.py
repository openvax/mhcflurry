#!/usr/bin/env python3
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

"""Resilient Modal run completion monitor and timeout-resume safeguards.

Consolidates the operational lessons from long-running remote training runs
(openvax/mhcflurry#442 and openvax/mhcflurry#446):

- Decode remote status JSON strictly as UTF-8 and retry transient malformed
  reads (retaining malformed bytes, SHA-256 digest, and exception details)
  instead of treating a transient read glitch as a fatal training error.
- Deduplicate operator notifications by ``(event_kind, state, error_kind)`` so
  an earlier warning never suppresses a later completion or real training
  failure notification.
- Never launch or resume training on an unreadable or missing status read.
- Treat ``modal app stop`` exiting non-zero on an already-stopped app as valid
  only after independently verifying that the app state is stopped and zero
  active containers remain, while always retaining captured stderr and
  preserving one-resume and uncertain-submission guards.
"""

import dataclasses
import datetime
import hashlib
import json
import pathlib
import subprocess
import time
from typing import Any, Callable, Mapping, Sequence


_STOPPED_APP_STATES = frozenset({"stopped", "terminated", "completed"})


class ModalStopError(RuntimeError):
    """Raised when stopping a Modal app fails or leaves active containers."""

    def __init__(
            self,
            message: str,
            *,
            returncode: int | None = None,
            stdout: str = "",
            stderr: str = "",
            app_state: str | None = None,
            active_containers: Sequence[Any] = ()):
        super().__init__(message)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.app_state = app_state
        self.active_containers = list(active_containers)


class ResumeGuardError(RuntimeError):
    """Raised when a continuation launch is blocked by safety guards."""


@dataclasses.dataclass(frozen=True)
class StatusReadResult:
    """Result of reading and strictly UTF-8-decoding a remote status JSON."""

    ok: bool
    kind: str  # "ok", "missing", "unreadable"
    data: dict[str, Any] | None = None
    attempts: int = 0
    error_type: str | None = None
    error_message: str | None = None
    malformed_bytes: bytes | None = None
    malformed_sha256: str | None = None


@dataclasses.dataclass(frozen=True)
class PollDecision:
    """Action produced by :func:`evaluate_status_poll`."""

    action: str  # "continue", "completed", "training_failed", "needs_attention"
    event_kind: str | None
    state: str
    error_kind: str | None
    consecutive_unreadable: int
    should_notify: bool
    allow_resume: bool
    message: str


@dataclasses.dataclass(frozen=True)
class StopVerification:
    """Verified outcome of :func:`stop_modal_app_idempotent`."""

    app_id: str
    already_stopped: bool
    app_state: str
    active_container_count: int
    returncode: int
    stdout: str
    stderr: str


def _atomic_write_json(path: pathlib.Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(path)


def _utc_now_iso(now_fn: Callable[[], float] | None = None) -> str:
    ts = now_fn() if now_fn is not None else time.time()
    return datetime.datetime.fromtimestamp(
        ts, tz=datetime.timezone.utc
    ).isoformat()


def read_status_json_strict_utf8(
        read_bytes_fn: Callable[[], bytes],
        *,
        max_attempts: int = 3,
        retry_delay_seconds: float = 0.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        diagnostic_dir: pathlib.Path | None = None) -> StatusReadResult:
    """Read and parse status JSON strictly as UTF-8 with bounded retries.

    Passing raw bytes directly to ``json.loads`` allows Python's BOM/encoding
    detector to misinterpret leading NUL bytes as UTF-32-BE and crash with
    ``UnicodeDecodeError``. Decoding explicitly as UTF-8 avoids that ambiguity
    and retries transient volume-read corruption up to ``max_attempts`` times
    while retaining malformed bytes, SHA-256 digest, and exception details.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1; got %r" % (max_attempts,))

    last_error_type: str | None = None
    last_error_message: str | None = None
    last_raw: bytes | None = None
    last_sha256: str | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            raw = read_bytes_fn()
        except FileNotFoundError as exc:
            return StatusReadResult(
                ok=False,
                kind="missing",
                attempts=attempt,
                error_type=type(exc).__name__,
                error_message=str(exc),
            )

        if not isinstance(raw, (bytes, bytearray)):
            raw = str(raw).encode("utf-8")
        else:
            raw = bytes(raw)

        try:
            text = raw.decode("utf-8")
            parsed = json.loads(text)
            if not isinstance(parsed, dict):
                raise ValueError(
                    "Status JSON top-level value must be an object; got %s"
                    % type(parsed).__name__
                )
            return StatusReadResult(
                ok=True,
                kind="ok",
                data=parsed,
                attempts=attempt,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            last_error_type = type(exc).__name__
            last_error_message = str(exc)
            last_raw = raw
            last_sha256 = hashlib.sha256(raw).hexdigest()
            if attempt < max_attempts and retry_delay_seconds > 0:
                sleep_fn(retry_delay_seconds)

    if diagnostic_dir is not None and last_raw is not None:
        diagnostic_dir = pathlib.Path(diagnostic_dir)
        diagnostic_dir.mkdir(parents=True, exist_ok=True)
        digest_prefix = (last_sha256 or "unknown")[:12]
        (diagnostic_dir / ("malformed_status_%s.bin" % digest_prefix)).write_bytes(
            last_raw
        )
        _atomic_write_json(
            diagnostic_dir / ("malformed_status_%s.json" % digest_prefix),
            {
                "attempts": max_attempts,
                "byte_length": len(last_raw),
                "sha256": last_sha256,
                "error_type": last_error_type,
                "error_message": last_error_message,
            },
        )

    return StatusReadResult(
        ok=False,
        kind="unreadable",
        attempts=max_attempts,
        error_type=last_error_type,
        error_message=last_error_message,
        malformed_bytes=last_raw,
        malformed_sha256=last_sha256,
    )


class MonitorNotificationLedger:
    """Per-event deduplication ledger for completion monitor notifications.

    Deduplicates strictly by ``(event_kind, state, error_kind)`` so an earlier
    warning or unreadable-status alert never suppresses a later completion or
    genuine training-failure notification.
    """

    def __init__(self, path: pathlib.Path | None = None):
        self.path = pathlib.Path(path) if path is not None else None
        self._records: dict[str, dict[str, Any]] = {}
        if self.path is not None and self.path.is_file():
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("events"), dict):
                self._records = dict(loaded["events"])

    @staticmethod
    def make_key(
            event_kind: str,
            state: str,
            error_kind: str | None = None) -> str:
        return "%s|%s|%s" % (event_kind, state, error_kind or "")

    def has_sent(
            self,
            event_kind: str,
            state: str,
            error_kind: str | None = None) -> bool:
        return self.make_key(event_kind, state, error_kind) in self._records

    def record_sent(
            self,
            event_kind: str,
            state: str,
            error_kind: str | None = None,
            *,
            details: Mapping[str, Any] | None = None,
            now_fn: Callable[[], float] | None = None) -> bool:
        """Record an event notification; return True if newly emitted."""
        key = self.make_key(event_kind, state, error_kind)
        if key in self._records:
            return False
        self._records[key] = {
            "event_kind": event_kind,
            "state": state,
            "error_kind": error_kind,
            "recorded_at": _utc_now_iso(now_fn),
            "details": dict(details or {}),
        }
        if self.path is not None:
            _atomic_write_json(
                self.path,
                {"schema_version": 1, "events": self._records},
            )
        return True

    @property
    def events(self) -> dict[str, dict[str, Any]]:
        return dict(self._records)


def evaluate_status_poll(
        read_result: StatusReadResult,
        *,
        consecutive_unreadable: int,
        ledger: MonitorNotificationLedger,
        max_consecutive_unreadable: int = 3,
        deadline_exceeded: bool = False,
        now_fn: Callable[[], float] | None = None) -> PollDecision:
    """Classify one status poll without conflating read glitches with training failure.

    Guarantees:
    - Never sets ``allow_resume=True`` on an unreadable or missing status read.
    - Escalates ``needs_attention`` after ``max_consecutive_unreadable``
      consecutive failed reads or once ``deadline_exceeded`` is True.
    - Allows a later ``completed`` or ``training_failed`` notification even if
      an earlier transient warning/attention alert was recorded.
    """
    if not read_result.ok:
        new_count = consecutive_unreadable + 1
        error_kind = (
            "missing_status"
            if read_result.kind == "missing"
            else (read_result.error_type or "unreadable_status")
        )
        if deadline_exceeded:
            should_notify = ledger.record_sent(
                "needs_attention",
                "deadline_exceeded",
                error_kind,
                details={
                    "consecutive_unreadable": new_count,
                    "error_message": read_result.error_message,
                    "malformed_sha256": read_result.malformed_sha256,
                },
                now_fn=now_fn,
            )
            return PollDecision(
                action="needs_attention",
                event_kind="needs_attention",
                state="deadline_exceeded",
                error_kind=error_kind,
                consecutive_unreadable=new_count,
                should_notify=should_notify,
                allow_resume=False,
                message=(
                    "Monitor deadline exceeded while status remained %s (%s)."
                    % (read_result.kind, error_kind)
                ),
            )
        if new_count >= max_consecutive_unreadable:
            should_notify = ledger.record_sent(
                "needs_attention",
                "persistent_status_error",
                error_kind,
                details={
                    "consecutive_unreadable": new_count,
                    "error_message": read_result.error_message,
                    "malformed_sha256": read_result.malformed_sha256,
                },
                now_fn=now_fn,
            )
            return PollDecision(
                action="needs_attention",
                event_kind="needs_attention",
                state="persistent_status_error",
                error_kind=error_kind,
                consecutive_unreadable=new_count,
                should_notify=should_notify,
                allow_resume=False,
                message=(
                    "Status %s for %d consecutive polls (%s); escalating "
                    "without launching training."
                    % (read_result.kind, new_count, error_kind)
                ),
            )
        should_notify = ledger.record_sent(
            "warning",
            "transient_status_error",
            error_kind,
            details={
                "consecutive_unreadable": new_count,
                "error_message": read_result.error_message,
                "malformed_sha256": read_result.malformed_sha256,
            },
            now_fn=now_fn,
        )
        return PollDecision(
            action="continue",
            event_kind="warning",
            state="transient_status_error",
            error_kind=error_kind,
            consecutive_unreadable=new_count,
            should_notify=should_notify,
            allow_resume=False,
            message=(
                "Transient %s status read (%d/%d, %s); continuing to poll."
                % (
                    read_result.kind,
                    new_count,
                    max_consecutive_unreadable,
                    error_kind,
                )
            ),
        )

    data = read_result.data or {}
    state = str(data.get("state", "running")).strip().lower()
    exit_code = data.get("exit_code")

    if state in {"completed", "succeeded", "success"} and exit_code in (None, 0):
        should_notify = ledger.record_sent(
            "completed",
            "completed",
            None,
            details={"exit_code": exit_code},
            now_fn=now_fn,
        )
        return PollDecision(
            action="completed",
            event_kind="completed",
            state="completed",
            error_kind=None,
            consecutive_unreadable=0,
            should_notify=should_notify,
            allow_resume=False,
            message="Training workflow completed successfully.",
        )

    if state in {"failed", "error"} or (exit_code is not None and exit_code != 0):
        error_kind = str(data.get("error_kind") or "workflow_failed")
        should_notify = ledger.record_sent(
            "training_failed",
            state,
            error_kind,
            details={"exit_code": exit_code},
            now_fn=now_fn,
        )
        return PollDecision(
            action="training_failed",
            event_kind="training_failed",
            state=state,
            error_kind=error_kind,
            consecutive_unreadable=0,
            should_notify=should_notify,
            allow_resume=False,
            message="Training workflow reported failure (state=%s, exit_code=%r)."
            % (state, exit_code),
        )

    if state == "timeout":
        return PollDecision(
            action="continue",
            event_kind=None,
            state="timeout",
            error_kind=None,
            consecutive_unreadable=0,
            should_notify=False,
            allow_resume=True,
            message="Training window timed out cleanly; eligible for guarded resume.",
        )

    if deadline_exceeded:
        should_notify = ledger.record_sent(
            "needs_attention",
            "deadline_exceeded",
            state,
            details={"state": state},
            now_fn=now_fn,
        )
        return PollDecision(
            action="needs_attention",
            event_kind="needs_attention",
            state="deadline_exceeded",
            error_kind=state,
            consecutive_unreadable=0,
            should_notify=should_notify,
            allow_resume=False,
            message="Monitor deadline exceeded while workflow state is %s." % state,
        )

    return PollDecision(
        action="continue",
        event_kind=None,
        state=state,
        error_kind=None,
        consecutive_unreadable=0,
        should_notify=False,
        allow_resume=False,
        message="Workflow active (state=%s)." % state,
    )


def _default_run_cmd(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        check=False,
        capture_output=True,
        text=True,
    )


def stop_modal_app_idempotent(
        app_id: str,
        *,
        inspect_app_fn: Callable[[str], Mapping[str, Any]],
        list_containers_fn: Callable[[str], Sequence[Any]],
        run_cmd_fn: Callable[[Sequence[str]], Any] = _default_run_cmd) -> StopVerification:
    """Stop a Modal app idempotently and verify zero active containers.

    Addresses openvax/mhcflurry#442: Modal client >=1.5 exits 1 with
    ``App is already stopped`` when stopping an app that already terminated at
    its 24-hour function timeout. Rather than aborting unconditionally or
    silently ignoring stop failures, this helper:

    1. Runs ``modal app stop <app_id> --yes`` while capturing both stdout and
       stderr (never discarding stderr).
    2. Independently verifies app state via ``inspect_app_fn(app_id)`` and
       active containers via ``list_containers_fn(app_id)``.
    3. Accepts a non-zero exit code ONLY when the independent check confirms
       the app is stopped AND zero active containers remain.
    """
    proc = run_cmd_fn(["modal", "app", "stop", app_id, "--yes"])
    returncode = int(getattr(proc, "returncode", 1))
    stdout = str(getattr(proc, "stdout", "") or "")
    stderr = str(getattr(proc, "stderr", "") or "")

    app_info = inspect_app_fn(app_id) or {}
    app_state = str(app_info.get("state", "")).strip().lower()
    containers = list(list_containers_fn(app_id) or ())

    if containers:
        raise ModalStopError(
            "Modal app %s still has %d active container(s) after stop "
            "(state=%r, rc=%d, stderr=%r)"
            % (app_id, len(containers), app_state, returncode, stderr.strip()),
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
            app_state=app_state,
            active_containers=containers,
        )

    if returncode == 0:
        return StopVerification(
            app_id=app_id,
            already_stopped=False,
            app_state=app_state or "stopped",
            active_container_count=0,
            returncode=0,
            stdout=stdout,
            stderr=stderr,
        )

    if app_state in _STOPPED_APP_STATES:
        return StopVerification(
            app_id=app_id,
            already_stopped=True,
            app_state=app_state,
            active_container_count=0,
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
        )

    raise ModalStopError(
        "Failed to stop Modal app %s (rc=%d, verified_state=%r, stderr=%r)"
        % (app_id, returncode, app_state, stderr.strip()),
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        app_state=app_state,
        active_containers=containers,
    )


def coordinate_timeout_resume(
        app_id: str,
        *,
        state_path: pathlib.Path,
        inspect_app_fn: Callable[[str], Mapping[str, Any]],
        list_containers_fn: Callable[[str], Sequence[Any]],
        submit_resume_fn: Callable[[], Mapping[str, Any]],
        run_cmd_fn: Callable[[Sequence[str]], Any] = _default_run_cmd,
        max_resumes: int = 1,
        now_fn: Callable[[], float] | None = None) -> dict[str, Any]:
    """Perform a single guarded timeout continuation for a Modal training run.

    Preserves all safety invariants from openvax/mhcflurry#442:
    - Refuses duplicate submission if ``max_resumes`` is already reached or an
      ``uncertain_submission`` marker exists from an interrupted submit call.
    - Stops the previous app idempotently (accepting an independently verified
      already-stopped app with zero containers).
    - Rechecks ``list_containers_fn(app_id)`` immediately before submission so
      overlapping containers cannot corrupt shared volume checkpoints.
    - Writes an atomic ``uncertain_submission`` marker before invoking
      ``submit_resume_fn`` and transitions it to a committed receipt on success.
    """
    state_path = pathlib.Path(state_path)
    state: dict[str, Any] = {
        "schema_version": 1,
        "resumes": [],
        "uncertain_submission": None,
    }
    if state_path.is_file():
        loaded = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            state.update(loaded)

    if state.get("uncertain_submission"):
        raise ResumeGuardError(
            "Previous continuation submission is in an uncertain state; "
            "inspect remote apps before retrying: %s"
            % (state["uncertain_submission"],)
        )

    prior_resumes = list(state.get("resumes") or [])
    if len(prior_resumes) >= max_resumes:
        raise ResumeGuardError(
            "Resume limit reached (%d/%d); refusing duplicate continuation."
            % (len(prior_resumes), max_resumes)
        )

    stop_info = stop_modal_app_idempotent(
        app_id,
        inspect_app_fn=inspect_app_fn,
        list_containers_fn=list_containers_fn,
        run_cmd_fn=run_cmd_fn,
    )

    # Recheck container absence right before submission (overlapping-container guard).
    recheck_containers = list(list_containers_fn(app_id) or ())
    if recheck_containers:
        raise ResumeGuardError(
            "Refusing to launch continuation: %d active container(s) detected "
            "for %s on pre-submit recheck." % (len(recheck_containers), app_id)
        )

    state["uncertain_submission"] = {
        "previous_app_id": app_id,
        "started_at": _utc_now_iso(now_fn),
    }
    _atomic_write_json(state_path, state)

    receipt = dict(submit_resume_fn() or {})
    record = {
        "previous_app_id": app_id,
        "already_stopped": stop_info.already_stopped,
        "stop_returncode": stop_info.returncode,
        "stop_stderr": stop_info.stderr,
        "submitted_at": _utc_now_iso(now_fn),
        "receipt": receipt,
    }
    prior_resumes.append(record)
    state["resumes"] = prior_resumes
    state["uncertain_submission"] = None
    _atomic_write_json(state_path, state)
    return record
