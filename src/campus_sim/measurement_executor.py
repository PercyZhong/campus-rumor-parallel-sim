"""Durable execution of structured role requests. Callers own simulation effects."""

import copy
import json
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path

from .llm_roles import digest, safe_failure
from .models import _json_object_prefix

EXECUTOR_VERSION = "measurement-executor-v1"
PROFILE_FIELDS = ("provider", "model", "base_url", "temperature", "enable_thinking")
TRANSIENT_CODES = frozenset({"model_request_timeout", "model_handshake_timeout",
                             "model_connection_failed", "model_connection_refused",
                             "model_name_resolution_failed"})


class MeasurementStoreError(Exception):
    """A checkpoint failure must stop execution, never masquerade as model failure."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _now():
    return datetime.now(UTC).isoformat()


def _tag(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise ValueError("measurement identity tags must be nonempty strings up to 128 characters")
    return value


def client_profile(client):
    return {key: getattr(client, key) for key in PROFILE_FIELDS}


def task_identity(*, role, prompt_version, implementation_version, system, source, profile,
                  max_tokens, measurement_id="default", model_revision="unversioned"):
    if role not in {"rater", "surveyor", "reviewer", "individual_planner",
                    "individual_update", "intervention_teacher", "realism_rater",
                    "benchmark_agent", "pairwise_rater", "svo_campaign", "style_normalizer"}:
        raise ValueError("unknown measurement role")
    if type(max_tokens) is not int or not 256 <= max_tokens <= 16384:
        raise ValueError("max_tokens must be between 256 and 16384")
    return {"executor_version": EXECUTOR_VERSION, "role": role, "prompt_version": prompt_version,
            "implementation_version": implementation_version, "system": system,
            "source": source, "model": {key: profile[key] for key in PROFILE_FIELDS},
            "max_tokens": max_tokens, "measurement_id": _tag(measurement_id),
            "model_revision": _tag(model_revision)}


def _descriptor(identity, task):
    return {"identity": identity, "packet": task["packet"], "request": task["request"]}


def _root(run_dir, identity):
    return Path(run_dir) / "measurement-tasks" / identity["role"]


def _read(path, descriptor):
    if not path.exists():
        return None
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
        checksum = body.pop("sha256")
        if (checksum != digest(body) or body.get("schema_version") != 1
                or body.get("descriptor") != descriptor or not isinstance(body.get("attempts"), list)
                or not body["attempts"] or body.get("state") not in {
                    "running", "response_received", "completed", "needs_review", "failed"}
                or any(not isinstance(attempt, dict) or not isinstance(attempt.get("audit"), dict)
                       for attempt in body["attempts"])):
            raise ValueError("checkpoint mismatch")
        return body
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise MeasurementStoreError("checkpoint_corrupt_or_unreadable") from error


def _write(path, body):
    temporary = path.with_name("." + uuid.uuid4().hex + ".tmp")
    try:
        payload = {**body, "sha256": digest(body)}
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except (OSError, ValueError, TypeError) as error:
        raise MeasurementStoreError("checkpoint_write_failed") from error
    finally:
        with suppress(OSError):
            temporary.unlink(missing_ok=True)


@contextmanager
def _lock(root):
    """A separate SQLite lock is released by the OS on process exit, with no stale PID file."""
    connection = None
    try:
        root.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(root / "execution-lock.sqlite3", timeout=0)
        connection.execute("BEGIN EXCLUSIVE")
    except (OSError, sqlite3.Error) as error:
        if connection is not None:
            connection.close()
        raise MeasurementStoreError("checkpoint_locked_or_unavailable") from error
    try:
        yield
    finally:
        connection.rollback()
        connection.close()


def _draft(record):
    content = record.get("response")
    if not isinstance(content, str):
        raise TypeError("role response must contain text")
    value = _json_object_prefix(content)
    if not isinstance(value, dict):
        raise TypeError("role response must be a JSON object")
    return value


def _cached_value(body, task, validate, reusable):
    if body is None or body.get("state") != "completed":
        return None
    try:
        attempt = body["attempts"][-1]
        value = validate(task["packet"], _draft(attempt["audit"]))
        if not reusable(value) or digest(value) != digest(attempt["result"]):
            raise ValueError("cached measurement failed revalidation")
        return value
    except (ValueError, TypeError, KeyError, IndexError) as error:
        raise MeasurementStoreError("checkpoint_validation_failed") from error


def preview_measurements(run_dir, tasks, identity, validate, reusable, *, max_retries=2):
    """Read-only cache planning: no client construction, writes or model calls."""
    _retry_settings(max_retries, 1)
    hits = pending = 0
    for task in tasks:
        descriptor = _descriptor(identity, task)
        body = _read(_root(run_dir, identity) / f"{digest(descriptor)}.json", descriptor)
        if _cached_value(body, task, validate, reusable) is not None:
            hits += 1
        elif body and body.get("state") == "response_received":
            pending += 1
    calls = len(tasks) - hits - pending
    return {"executor_version": EXECUTOR_VERSION, "cache_hits": hits,
            "responses_to_recheck": pending, "required_calls": calls,
            "recommended_max_calls": 2 * (max_retries + 1) * calls,
            "measurement_id": identity["measurement_id"], "model_revision": identity["model_revision"]}


def _retry_settings(max_retries, base_delay):
    if type(max_retries) is not int or not 0 <= max_retries <= 5:
        raise ValueError("max_retries must be between 0 and 5")
    if type(base_delay) not in (int, float) or not 0 <= base_delay <= 10:
        raise ValueError("retry_base_delay must be between 0 and 10 seconds")


def _transient(record):
    return record.get("failure_stage") == "request" and (
        record.get("error_code") in TRANSIENT_CODES
        or record.get("http_status") in {408, 429, 500, 502, 503, 504})


class MeasurementExecutor:
    def __init__(self, run_dir, identity, session, validate, reusable, *, max_retries=2,
                 retry_base_delay=1, sleeper=time.sleep):
        _retry_settings(max_retries, retry_base_delay)
        self.root = _root(run_dir, identity)
        self.identity, self.session = identity, session
        self.validate, self.reusable = validate, reusable
        self.max_retries, self.base_delay, self.sleeper = max_retries, retry_base_delay, sleeper
        self.stats = {"executor_version": EXECUTOR_VERSION, "measurement_id": identity["measurement_id"],
                      "model_revision": identity["model_revision"], "cache_hits": 0,
                      "recovered_responses": 0, "requested_tasks": 0, "retry_attempts": 0,
                      "interrupted_attempts": 0, "budget_exhausted": False, "store": str(self.root)}

    def run(self, tasks):
        if not tasks:
            return []
        with _lock(self.root):
            plan = preview_measurements(self.root.parents[1], tasks, self.identity,
                                        self.validate, self.reusable, max_retries=self.max_retries)
            if plan["required_calls"] > self.session.client.max_calls:
                raise ValueError(f"measurement requires at least {plan['required_calls']} uncached calls")
            results = []
            blocked = False
            for task in tasks:
                descriptor = _descriptor(self.identity, task)
                key = digest(descriptor)
                path = self.root / f"{key}.json"
                body = _read(path, descriptor)
                value = _cached_value(body, task, self.validate, self.reusable)
                if value is not None:
                    audit = copy.deepcopy(body["attempts"][-1]["audit"])
                    audit.update(from_cache=True, current_request_calls=0, task_key=key, usage_is_historical=True)
                    self.session.records.append(audit)
                    self.stats["cache_hits"] += 1
                    results.append({"status": "completed", "value": value})
                    continue
                if body and body.get("state") == "response_received":
                    outcome = self._recover(task, body, path, key)
                    results.append(outcome)
                    continue
                if blocked or self.session.client.calls >= self.session.client.max_calls:
                    self.stats["budget_exhausted"] |= self.session.client.calls >= self.session.client.max_calls
                    results.append({"status": "not_attempted", "value": None})
                    continue
                body = body or {"schema_version": 1, "descriptor": descriptor, "attempts": []}
                self.stats["interrupted_attempts"] += sum(
                    attempt.get("audit", {}).get("status") == "started" for attempt in body["attempts"])
                outcome, blocked = self._request(task, body, path, key)
                results.append(outcome)
            return results

    def _recover(self, task, body, path, key):
        audit = copy.deepcopy(body["attempts"][-1]["audit"])
        audit.update(from_checkpoint=True, current_request_calls=0, task_key=key, usage_is_historical=True)
        try:
            stage = "parse"
            draft = _draft(audit)
            stage = "validation"
            value = self.validate(task["packet"], draft)
            audit["status"] = "checked"
            body["attempts"][-1].update(audit=audit, result=value, finished_at=_now())
            body["state"] = "completed" if self.reusable(value) else "needs_review"
            outcome = {"status": body["state"], "value": value}
        except (ValueError, TypeError) as error:
            audit.update(status="failed", failure_stage=stage, **safe_failure(error))
            body["attempts"][-1].update(audit=audit, finished_at=_now())
            body["state"] = "failed"
            outcome = {"status": "failed", "value": None}
        _write(path, body)
        self.session.records.append(audit)
        self.stats["recovered_responses"] += 1
        return outcome

    def _request(self, task, body, path, key):
        self.stats["requested_tasks"] += 1
        for retry in range(self.max_retries + 1):
            if retry:
                self.stats["retry_attempts"] += 1
            before = self.session.client.calls
            attempt = {"started_at": _now(), "audit": {"status": "started", "input": task["request"]}}
            body["attempts"].append(attempt)
            body["state"] = "running"
            _write(path, body)

            def received(record, target=attempt):
                target["audit"] = copy.deepcopy(record)
                body["state"] = "response_received"
                _write(path, body)

            audit = None
            try:
                draft, audit = self.session.request(self.identity["system"], task["request"],
                                                    max_tokens=self.identity["max_tokens"], on_response=received)
                value = self.validate(task["packet"], draft)
                audit.update(status="checked", from_cache=False, task_key=key,
                             current_request_calls=self.session.client.calls - before, usage_is_historical=False)
                attempt.update(audit=copy.deepcopy(audit), result=value, finished_at=_now())
                body["state"] = "completed" if self.reusable(value) else "needs_review"
                _write(path, body)
                return {"status": body["state"], "value": value}, False
            except (ValueError, TypeError, RuntimeError, OSError) as error:
                audit = audit or (self.session.records[-1] if self.session.records else {})
                audit.setdefault("failure_stage", "validation")
                audit.update(status="failed", task_key=key, from_cache=False,
                             current_request_calls=self.session.client.calls - before, **safe_failure(error))
                attempt.update(audit=copy.deepcopy(audit), finished_at=_now())
                body["state"] = "failed"
                retry_allowed = (_transient(audit) and retry < self.max_retries
                                 and self.session.client.calls < self.session.client.max_calls)
                audit["will_retry"] = retry_allowed
                attempt["audit"]["will_retry"] = retry_allowed
                _write(path, body)
                if retry_allowed:
                    delay = min(10, self.base_delay * 2**retry)
                    self.sleeper(delay)
                    continue
                self.stats["budget_exhausted"] |= self.session.client.calls >= self.session.client.max_calls
                return {"status": "failed", "value": None}, audit["failure_stage"] == "request"
        raise AssertionError("unreachable retry state")
