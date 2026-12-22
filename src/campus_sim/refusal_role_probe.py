"""Controlled refusal interface probe, separate from autonomous policy experiments."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from . import refusal_actions as refusal
from . import social_actions
from .domain import Config
from .gm_role_probe import _append, _Store, _View
from .llm_roles import safe_failure, write_json
from .models import ModelClient, local_settings

VERSION = "refusal-role-probe-v1"


class _ProbeView(_View):
    @property
    def live_revision(self):
        # An opaque read revision for this sequential SQLite probe, not a Society0 runner revision.
        return (VERSION, self.connection.total_changes)


class _ProbeStore(_Store):
    def read(self, function):
        return function(_ProbeView(self.connection))


def preview():
    settings = local_settings()
    config = Config.parse({"scenario": "school_refusal", "school_refusal_strategy": "teacher_peer_plan",
        "n_students": 5, "n_staff": 1, "end": 2, "seed": 11, "driver": "llm", "specialized_driver": "llm",
        "model_provider": "local", "model_id": settings["model"], "model_base_url": settings["base_url"],
        "model_enable_thinking": settings["enable_thinking"], "max_model_calls": 60, "game_master": "off"})
    return {"implementation_version": VERSION, "kind": "controlled_interface_probe",
        "config": asdict(config), "ordinary_action_driver": "scripted_legal_actions",
        "script": {"day1": "all five students rest; settlement records actual scheduled absences",
                   "day2": "real LLM teacher, invitation response if offered, and five avoidance decisions; "
                           "scripted attendance when available, otherwise rest"},
        "expected_logical_requests": {"teacher": 1, "peer_response": "0 or 1", "avoidance": 5, "maximum": 7},
        "interpretation": "interface_and_eligibility_only_not_natural_behavior_or_policy_effects",
        "coverage_rule": "teacher may defer; no forced invitation, replacement answer or repeated sampling"}


def _events(store):
    return store.read(lambda view: [{"ordinal": ordinal, "day": day, "actor": actor, "action": action,
        "status": status, "reason": reason, "detail": json.loads(detail)}
        for ordinal, day, actor, action, status, reason, detail in view.query(
            "SELECT ordinal,day,actor,action,status,reason,detail FROM campus_events ORDER BY ordinal")])


def run_probe(output):
    from society0.kernel.interaction import InteractionScope, Moment, Ref

    from .mechanism import SCHEMA, Campus, CampusInformation, campus_plugin

    plan = preview()
    config = Config.parse(plan["config"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "probe-plan.json", plan)
    store, client = None, None
    decisions, scripted = [], []
    report = {**plan, "status": "failed"}
    try:
        store = _ProbeStore(output / "probe.sqlite")
        store.transaction(lambda view: [view.execute(sql) for sql in SCHEMA])
        store.transaction(campus_plugin(config).initialize)
        campus = Campus(store, config)
        client = ModelClient("local", config.model_id, config.max_model_calls,
            config.model_temperature, base_url=config.model_base_url, enable_thinking=config.model_enable_thinking,
            request_timeout=180)

        def scope(actor, day, phase):
            return InteractionScope(actor, Moment(day, phase))

        def ordinary(day):
            for actor in [f"s{i:03d}" for i in range(5)]:
                choice = "attend" if day == 2 and not campus.student(actor)["school_refusal_avoid_today"] else "rest"
                result = campus.act(scope(actor, day, "controlled_ordinary"), Ref("campus", "student", actor), choice)
                scripted.append({"day": day, "actor": actor, "action": choice, "status": result.status})
                if result.status != "completed":
                    raise ValueError("controlled legal ordinary action was rejected")

        def stage(phase, actors):
            for actor in actors:
                current = scope(actor, 2, phase)
                kind = "teacher" if phase == refusal.TEACHER else "student"
                target = Ref("campus", kind, actor)
                # Exercise the production information boundary, then reserve the real stage ledger.
                data = json.loads(CampusInformation(campus).read(current, "/social_decisions/" + actor).data)
                packet = data["packet"]
                expected = store.read(lambda view, actor=actor: social_actions.context(view, config, 2, actor, phase))
                if packet != expected or data["saved"] is not None:
                    raise ValueError("probe input differs from production observation")
                if phase == refusal.TEACHER and ("self" in packet or packet["situation_observations"]):
                    raise ValueError("teacher probe contains private or unexpected GM context")
                reservation = social_actions.begin(campus, current, target, {"context_sha256": packet["sha256"]})
                if reservation["status"] == "not_applicable":
                    continue
                audit = {"stage": phase, "actor": actor, "day": 2, "input": packet, "system": refusal.SYSTEM,
                    "provider": "local", "model": client.model, "base_url": client.base_url,
                    "temperature": client.temperature, "enable_thinking": client.enable_thinking,
                    "request_timeout": client.request_timeout, "requested_max_tokens": 800, "status": "started"}
                _append(output / "requests.jsonl", audit)
                try:
                    raw, usage = client._request(refusal.SYSTEM, json.dumps(packet, ensure_ascii=False), 800)
                except (OSError, ValueError, TypeError, RuntimeError) as error:
                    _append(output / "requests.jsonl", {**audit, "status": "failed", **safe_failure(error)})
                    raise
                audit.update(status="received", response=raw, usage=usage)
                _append(output / "requests.jsonl", audit)
                result = social_actions.finish(campus, current, target, {"response": raw, "usage": usage})
                if result["status"] != "accepted":
                    raise ValueError("invalid probe model choice; audit retained without fallback")
                decisions.append({"stage": phase, "actor": actor, "day": 2,
                    "decision": social_actions.validate_response(packet, raw), "input_sha256": packet["sha256"]})

        load = campus.prepare(1)
        ordinary(1)
        campus.settle(1, load)
        prelude = [e for e in _events(store) if e["day"] == 1 and e["action"] == "course_absence"]
        if len(prelude) != 5 or {e["actor"] for e in prelude} != {f"s{i:03d}" for i in range(5)}:
            raise ValueError("prelude did not produce five actual absences")
        load = campus.prepare(2)
        refusal.prepare(campus, 2)
        stage(refusal.TEACHER, ["t000"])
        refusal.apply_teachers(campus, 2)
        stage(refusal.PEER, [f"s{i:03d}" for i in range(5)])
        refusal.apply_states(campus, 2)
        stage(refusal.AVOID, [f"s{i:03d}" for i in range(5)])
        refusal.apply_avoidance(campus, 2)
        ordinary(2)
        campus.settle(2, load)
        events = _events(store)
        refusal.verify_events(events, 5, 2, config.school_refusal_strategy)
        counts = Counter(item["stage"] for item in decisions)
        coverage = {"actual_day1_absences": len(prelude) == 5,
            "teacher_llm_called": counts[refusal.TEACHER] == 1,
            "teacher_policy_executed": any(e["action"] == "school_refusal_intervention" for e in events),
            "invitation_response_llm_called": counts[refusal.PEER] == 1,
            "all_avoidance_llm_called": counts[refusal.AVOID] == 5,
            "sources_and_execution_checked": True}
        report.update(status="complete" if all(coverage.values()) else "needs_coverage",
            coverage=coverage, request_counts=dict(counts),
            decision_counts={phase: dict(Counter(item["decision"]["choice"] for item in decisions if item["stage"] == phase))
                             for phase in refusal.TABLES})
    except (OSError, ValueError, TypeError, RuntimeError, KeyboardInterrupt) as error:
        report.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", **safe_failure(error))
    finally:
        if store is not None:
            try:
                for event in _events(store):
                    _append(output / "events.jsonl", event)
            finally:
                store.connection.close()
    report.update(network_calls=client.calls if client else 0, decisions=decisions, scripted_actions=scripted)
    report["artifact_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in output.iterdir() if path.is_file()}
    write_json(output / "probe-report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run:
        print(json.dumps(preview(), ensure_ascii=False))
        return 0
    if not args.output:
        parser.error("--output is required unless --dry-run")
    result = run_probe(args.output)
    print(json.dumps({key: result[key] for key in ("implementation_version", "kind", "status", "network_calls",
        "coverage", "request_counts", "decision_counts", "error_type", "error_code", "http_status") if key in result}
        | {"report": str(Path(args.output) / "probe-report.json")}, ensure_ascii=False))
    return 0 if result["status"] in {"complete", "needs_coverage"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
