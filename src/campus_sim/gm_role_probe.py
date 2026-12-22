"""Controlled GM/teacher/adviser interface probe; not an autonomous student experiment."""

import argparse
import copy
import hashlib
import json
import os
import sqlite3
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .domain import Config, policy_context
from .game_master import GameMaster, read_records, validate_events
from .llm_roles import digest, safe_failure, write_json
from .models import (
    ADVISER_PROMPT_VERSION,
    GM_CONTEXT_VERSION,
    TEACHER_PROMPT_VERSION,
    ModelClient,
    local_settings,
)
from .population import make_population
from .role_snapshots import DETAIL_FIELDS, read_snapshot_rows

VERSION = "gm-role-probe-v1"


def probe_config():
    settings = local_settings()
    return Config.parse({
        "end": 3, "n_students": 6, "n_staff": 1, "seed": 11, "access_barrier": 0,
        "driver": "llm", "model_provider": "local", "model_id": settings["model"],
        "model_base_url": settings["base_url"], "model_enable_thinking": settings["enable_thinking"],
        "max_model_calls": 24, "game_master": "llm", "gm_max_calls": 6,
        "gm_model_id": settings["model"], "gm_base_url": settings["base_url"],
        "gm_enable_thinking": settings["enable_thinking"],
        "policy_components": {"follow_up": {"enabled": True, "days_after_support": 1}},
    })


def preview():
    config = probe_config()
    requesters = [s["id"] for s in make_population(config)[0]
                  if policy_context(config, s, 1)["request_available_today"]][:2]
    if len(requesters) != 2:
        raise ValueError("probe prelude no longer has two eligible requests")
    return {"implementation_version": VERSION, "kind": "controlled_interface_probe",
            "student_driver": "scripted_legal_actions", "config": asdict(config),
            "requesters": requesters, "teachers": ["t000", "t001"], "adviser": "c000",
            "expected_logical_requests": {"game_master": 3, "teacher": 2, "adviser": 1},
            "script": {"day1": "two eligible requests; other students rest",
                       "day2": "the two queued students accept support; others rest",
                       "day3": "two teachers review observed absences; students rest; adviser reviews due follow-ups"},
            "interpretation": "interface_and_visibility_only_not_policy_effects"}


class _View:
    def __init__(self, connection):
        self.connection = connection

    def query(self, sql, parameters=(), *, max_rows=None):
        cursor = self.connection.execute(sql, parameters)
        return cursor.fetchall() if max_rows is None else cursor.fetchmany(max_rows)

    def iter_query(self, sql, parameters=()):
        return iter(self.connection.execute(sql, parameters))

    def execute(self, sql, parameters=()):
        return self.connection.execute(sql, parameters)


class _Store:
    def __init__(self, path):
        self.connection = sqlite3.connect(path)

    def read(self, function):
        return function(_View(self.connection))

    def transaction(self, function):
        with self.connection:
            return function(_View(self.connection))


def check_input(campus, payload):
    """Check the actual serialized client input before any HTTP request."""
    if "teacher_id" in payload:
        actor, day = payload["teacher_id"], payload["day"]
        if actor not in {"t000", "t001"}:
            raise ValueError("probe unknown teacher")
        class_id = "class-" + actor[1:]
        expected = {"day": day, "teacher_id": actor, "class_id": class_id,
                    "candidates": campus.store.read(lambda v: campus.teacher_candidates(v, day, class_id))}
    else:
        actor, day = payload["adviser_id"], payload["day"]
        if actor != "c000":
            raise ValueError("probe unknown adviser")
        context = campus.store.read(lambda v: campus._adviser_context(v, actor, day))
        expected = {"day": day, **{k: context[k] for k in (
            "adviser_id", "follow_up_candidates", "referral_candidates", "max_follow_ups")}}
    record = next(r for r in campus.store.read(read_records) if r["day"] == day)
    events = validate_events(campus.config, record["request"], json.loads(record["audit"]["response"]))
    notes = [{k: v for k, v in event.items() if k != "recipients"}
             for event in events if actor in event["recipients"]]
    expected["situation_observations"] = notes
    if payload != expected:
        raise ValueError("probe input eligibility, fact or visibility mismatch")
    delivered = campus.store.read(lambda v: [json.loads(row[0]) for row in v.iter_query(
        "SELECT detail FROM campus_events WHERE day=? AND actor=? AND action='gm_observation' ORDER BY ordinal",
        (day, actor))])
    if delivered != notes:
        raise ValueError("probe delivered observations mismatch")
    return {"actor": actor, "day": day, "observation_ids": [n["id"] for n in notes],
            "fact_ids": [fact for n in notes for fact in n["fact_ids"]],
            "visibility_checked": True, "facts_checked": True,
            "excluded_private_ids": [e["id"] for e in events if e["audience"]["scope"] == "private"],
            "excluded_other_class_ids": [e["id"] for e in events if e["audience"]["scope"] == "class"
                                         and actor not in e["recipients"]],
            "class_observation_received": any(n["audience"]["scope"] == "class" for n in notes)}


def _append(path, record):
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


class _AuditedClient(ModelClient):
    def __init__(self, config, path, *, gm=False, check=None):
        super().__init__("local", config.model_id, config.gm_max_calls if gm else config.max_model_calls,
                         0.1 if gm else config.model_temperature, base_url=config.model_base_url,
                         enable_thinking=config.model_enable_thinking, request_timeout=180)
        self.path, self.gm, self.check, self.records = path, gm, check, []

    def _request(self, system, user, max_tokens):
        payload = json.loads(user)
        checks = {} if self.gm else self.check(payload)
        role = "game_master" if self.gm else "teacher" if "teacher_id" in payload else "adviser"
        record = {"role": role, "input": payload, "system": system, "checks": checks,
                  "model": self.model, "base_url": self.base_url, "temperature": self.temperature,
                  "enable_thinking": self.enable_thinking, "requested_max_tokens": max_tokens,
                  "request_timeout": self.request_timeout, "status": "started"}
        record["request_id"] = digest(record)
        _append(self.path, record)
        before = self.calls
        try:
            content, usage = super()._request(system, user, max_tokens)
            record.update(status="received", response=content, usage=usage)
            return content, usage
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            record.update(status="failed", **safe_failure(error))
            raise
        finally:
            record["request_calls"] = self.calls - before
            _append(self.path, record)
            self.records.append(copy.deepcopy(record))


def _finish(campus, action_client, gm_client, decisions):
    snapshots = campus.store.read(lambda v: read_snapshot_rows(v, 3))
    by_actor_day = {(s["actor"], s["day"]): s for s in snapshots}
    for record in action_client.records:
        checked = record["checks"]
        observed = [event["detail"] for event in by_actor_day[checked["actor"], checked["day"]]["observations"]
                    if event["action"] == "gm_observation"]
        expected = [{key: note[key] for key in DETAIL_FIELDS if key in note}
                    for note in record["input"]["situation_observations"]]
        if observed != expected:
            raise ValueError("probe frozen snapshot differs from delivered role context")
    counts = Counter(r["role"] for r in action_client.records if r["status"] == "received")
    coverage = {
        "both_teachers_called": {d["actor"] for d in decisions if d["role"] == "teacher"} == {"t000", "t001"},
        "adviser_called": counts["adviser"] >= 1,
        "teacher_fact_references_observed": any(r["role"] == "teacher" and r["checks"]["fact_ids"]
                                                 for r in action_client.records),
        "adviser_fact_references_observed": any(r["role"] == "adviser" and r["checks"]["fact_ids"]
                                                 for r in action_client.records),
        "class_note_received_by_own_teacher": any(r["role"] == "teacher" and r["checks"]["class_observation_received"]
                                                  for r in action_client.records),
        "class_note_excluded_from_other_teacher": any(r["role"] == "teacher" and r["checks"]["excluded_other_class_ids"]
                                                       for r in action_client.records),
        "class_note_excluded_from_adviser": any(r["role"] == "adviser" and r["checks"]["excluded_other_class_ids"]
                                                 for r in action_client.records),
        "private_note_excluded_from_staff": any(r["checks"]["excluded_private_ids"] for r in action_client.records),
    }
    valid = all(not d["usage"].get("parse_fallback") and d["action_status"] == "completed" for d in decisions)
    return {"status": "needs_review" if not valid else "complete" if all(coverage.values()) else "needs_coverage",
            "request_counts": {"teacher": counts["teacher"], "adviser": counts["adviser"],
                               "game_master": len(gm_client.records)},
            "network_calls": action_client.calls + gm_client.calls,
            "coverage": coverage, "valid_role_decisions": valid, "decisions": decisions,
            "snapshot_visibility_checked": True,
            "input_checks": [r["checks"] for r in action_client.records],
            "gm_days": len(campus.store.read(read_records))}


def run_probe(output):
    from society0.kernel.interaction import InteractionScope, Moment, Ref

    from .mechanism import SCHEMA, Campus, campus_plugin

    plan = preview()
    config = Config.parse(plan["config"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)  # Never overwrite an earlier or interrupted probe.
    write_json(output / "probe-plan.json", plan)
    store = _Store(output / "probe.sqlite")
    decisions = []
    gm_client = _AuditedClient(config, output / "requests.jsonl", gm=True)
    action_client = None
    try:
        store.transaction(lambda v: [v.execute(sql) for sql in SCHEMA])
        store.transaction(campus_plugin(config).initialize)
        campus = Campus(store, config)
        campus.game_master = GameMaster(store, config, campus.event, client=gm_client,
                                        audit_path=output / "game-master-audit.jsonl")
        action_client = _AuditedClient(config, output / "requests.jsonl", check=lambda p: check_input(campus, p))

        def scope(actor, day):
            return InteractionScope(actor, Moment(day, "controlled_probe"))

        def require(result):
            if result.status != "completed":
                raise ValueError("probe legal prelude or role action was rejected")
            return result

        for day in range(1, 4):
            load = campus.prepare(day)
            campus.game_master_prepare(day)
            require(campus.staff_shift(scope("c000", day), Ref("campus", "staff", "c000")))
            for teacher in plan["teachers"]:
                context = campus.teacher_context(teacher, day)
                args = {}
                if context["candidates"]:
                    selected, approach, usage = action_client.teacher_decide(
                        day=day, teacher=teacher, class_id=context["class_id"], candidates=context["candidates"],
                        situations=context["situation_observations"])
                    usage = {**usage, "gm_observation_ids": [n["id"] for n in context["situation_observations"]],
                             "gm_context_version": GM_CONTEXT_VERSION}
                    args = {"student_id": selected, "approach": approach, "usage": usage,
                            "provider": "local", "model": config.model_id, "prompt_version": TEACHER_PROMPT_VERSION}
                result = require(campus.teacher_review(scope(teacher, day), Ref("campus", "teacher", teacher), args))
                if args:
                    decisions.append({"role": "teacher", "actor": teacher, "day": day, **args,
                                      "action_status": result.status})
            for student in campus.students():
                actor = student["id"]
                if student["class_committee"]:
                    require(campus.committee_check_in(scope(actor, day), Ref("campus", "student", actor)))
                action = ("request" if day == 1 else "accept_support") if day <= 2 and actor in plan["requesters"] else "rest"
                require(campus.act(scope(actor, day), Ref("campus", "student", actor), action))
            context = campus.adviser_context("c000", day)
            args = {"follow_up_ids": [], "referral_ids": []}
            if (context["follow_up_candidates"] and context["max_follow_ups"] > 0) or context["referral_candidates"]:
                follow, referrals, usage = action_client.adviser_decide(
                    day=day, adviser="c000", follow_up_candidates=context["follow_up_candidates"],
                    referral_candidates=context["referral_candidates"], max_follow_ups=context["max_follow_ups"],
                    situations=context["situation_observations"])
                usage = {**usage, "gm_observation_ids": [n["id"] for n in context["situation_observations"]],
                         "gm_context_version": GM_CONTEXT_VERSION}
                args.update(follow_up_ids=follow, referral_ids=referrals, usage=usage,
                            provider="local", model=config.model_id, prompt_version=ADVISER_PROMPT_VERSION)
            result = require(campus.adviser_review(scope("c000", day), Ref("campus", "staff", "c000"), args))
            if "usage" in args:
                decisions.append({"role": "adviser", "actor": "c000", "day": day, **args,
                                  "action_status": result.status})
            campus.settle(day, load)
        report = {**plan, **_finish(campus, action_client, gm_client, decisions)}
    except (OSError, ValueError, TypeError, RuntimeError, KeyboardInterrupt) as error:
        report = {**plan, "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                  **safe_failure(error), "decisions": decisions,
                  "network_calls": gm_client.calls + (action_client.calls if action_client else 0)}
        # GM intentionally wraps transport errors. Keep the safe underlying diagnostics visible.
        failed = [r for client in (gm_client, action_client) if client is not None
                  for r in client.records if r["status"] == "failed"]
        if failed:
            report["request_failure"] = {key: failed[-1][key] for key in (
                "role", "error_type", "error_code", "http_status", "error_parameter") if key in failed[-1]}
            report.update({key: report["request_failure"][key] for key in (
                "error_code", "http_status", "error_parameter") if key in report["request_failure"]})
    finally:
        store.connection.close()
    report["artifact_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in output.iterdir() if p.is_file()}
    write_json(output / "probe-report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.dry_run and args.output is None:
        parser.error("--output is required unless --dry-run")
    result = preview() if args.dry_run else run_probe(args.output)
    if args.dry_run:
        print(json.dumps(result, ensure_ascii=False))
        return 0
    print(json.dumps({key: result[key] for key in (
        "implementation_version", "status", "network_calls", "coverage", "request_counts", "error_type", "error_code", "http_status")
                      if key in result} | {"report": str(Path(args.output) / "probe-report.json")}, ensure_ascii=False))
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
