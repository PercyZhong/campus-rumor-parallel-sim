"""Read-only daily replay from recorded initial states and exported events."""

import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

from .academic_integrity import summarize as summarize_integrity
from .discipline import summarize as summarize_discipline
from .intergroup_bias import summarize as summarize_intergroup
from .transfer_integration import summarize as summarize_transfer

STATE_FIELDS = (
    "stress", "mood", "connection", "belonging", "self_esteem", "safety",
    "academic_engagement", "self_efficacy", "help_seeking_belief", "social_avoidance",
    "family_pressure", "social_comparison", "positive_affect", "negative_affect",
    "school_anxiety", "low_mood", "evaluation_fear", "trust", "loneliness", "teacher_trust",
)
EXTRA_STATE_FIELDS = ("supported", "ever_requested", "ever_supported", "pending_day",
                      "missed_course_streak", "bullying_target", "elected_representative")
DETAIL_FIELDS = ("period", "action", "partner", "partner_id", "initiator_id", "inviter",
                 "teacher_id", "staff_id", "committee_id", "student_id", "aggressor_id",
                 "source_peer_id", "target_id", "class_id", "candidate", "winner",
                 "strategy", "approach", "wait_days", "incident_type", "intervention",
                 "participant_role", "team", "group_relation", "same_peer", "cross_peer",
                 "accept_same", "accept_cross", "index_incident",
                 "warning_remaining", "plan_day", "plan", "minutes", "phase")
CONTACT_FIELDS = {
    "peer": "partner", "peer_invitation": "partner", "peer_response": "inviter",
    "peer_callback": "inviter", "attend": "classmate", "accept_support": "staff_id",
    "staff_follow_up": "staff_id", "academic_check_in": "teacher_id",
    "peer_support_offer": "committee_id", "professional_referral_offer": "student_id",
    "referral_information": "staff_id", "social_choice": "partner",
    "bullying_incident": "aggressor_id", "bullying_teacher_response": "student_id",
    "romantic_interest": "partner_id", "rumor_exposure": "source_peer_id",
    "school_refusal_intervention": "student_id", "transfer_exchange": "partner",
    "intergroup_contact": "partner",
    "discipline_warning": "student_id", "discipline_repair_plan": "teacher_id",
    "discipline_plan_review": "student_id",
}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _state(record):
    return {key: record[key] for key in (*STATE_FIELDS, *EXTRA_STATE_FIELDS)
            if key in record and (record[key] is None or isinstance(record[key], bool)
                                  or _number(record[key]))}


def capture_initial_state(students, staff, teachers, edges):
    """Capture actual initialization inputs, without rerunning population generation."""
    return {
        "schema_version": 1, "day": 0, "source": "recorded_at_initialization",
        "actors": [{"id": row["id"], "role": "student", "class_id": row.get("class_id"),
                    "committee": row.get("class_committee", False),
                    **({"transfer_newcomer": True} if row.get("transfer_newcomer") else {}),
                    **({"intergroup_team": row["intergroup_team"]} if "intergroup_team" in row else {}),
                    "dorm_id": row.get("dorm_id"), "club_id": row.get("club_id")} for row in students]
                  + [{"id": row["id"], "role": "student_adviser"} for row in staff]
                  + [{"id": row["id"], "role": "teacher", "class_id": row.get("class_id")}
                     for row in teachers],
        "states": {row["id"]: _state(row) for row in students},
        "edges": [list(pair) for pair in sorted({tuple(sorted(edge)) for edge in edges
                                                if edge[0] != edge[1]})],
    }


def _roster(summary, initial, events):
    actors = {row["id"]: dict(row) for row in (initial or {}).get("actors", [])}
    for prefix, count, role in (("c", summary.get("n_staff", 0), "student_adviser"),
                                ("t", summary.get("teacher_count", 0), "teacher"),
                                ("s", summary.get("n_students", 0), "student")):
        for index in range(count):
            actor = f"{prefix}{index:03d}"
            actors.setdefault(actor, {"id": actor, "role": role})
    for group in summary.get("class_roster", []):
        for actor in [*group["students"], group["teacher_id"]]:
            if actor in actors:
                actors[actor]["class_id"] = group["class_id"]
                actors[actor]["committee"] = actor == group["committee_id"]
    # Older exports can contain actors absent from their summary counts.
    for event in events:
        actor = event.get("actor", "")
        if len(actor) > 1 and actor[0] in "cts" and actor[1:].isdigit():
            actors.setdefault(actor, {"id": actor, "role": {
                "c": "student_adviser", "t": "teacher", "s": "student"}[actor[0]]})
    return sorted(actors.values(), key=lambda row: ({"c": 0, "t": 1, "s": 2}[row["id"][0]],
                                                   int(row["id"][1:])))


def _contacts(event, actor_ids):
    action, status = event["action"], event["status"]
    if status in {"rejected", "none", "observed_only"} and action != "peer_response":
        return []
    if action == "transfer_exchange" and status != "completed":
        return []
    if action == "discipline_repair_plan" and status != "accepted":
        return []
    detail = event.get("detail") or {}
    participants = [event["actor"]]
    if action in CONTACT_FIELDS:
        participants.append(detail.get(CONTACT_FIELDS[action]))
    elif action in {"study_group", "club_copresence"}:
        participants = detail.get("participants", [])
    elif action == "rest":
        participants.extend(detail.get("roommates", []))
    members = sorted({actor for actor in participants if actor in actor_ids})
    return list(itertools.combinations(members, 2))


def _metrics(states, day_row, n, *, initial=False):
    result = {}
    for key in STATE_FIELDS:
        values = [row[key] for row in states.values() if _number(row.get(key))]
        if n and len(values) == n:
            result[f"mean_{key}"] = sum(values) / n
    for key in ("mean_stress", "mean_mood", "pending", "served_today",
                "missed_courses_today", "low_connection_7d"):
        if _number(day_row.get(key)):
            result[key] = day_row[key]
    for source, target in (("requested", "requested_rate"), ("supported", "supported_rate"),
                           ("low_connection_7d", "low_connection_7d_rate")):
        if n and _number(day_row.get(source)):
            result[target] = day_row[source] / n
    if _number(day_row.get("supported")):
        result["supported_count"] = day_row["supported"]
    if initial and n and len(states) == n:
        for source, target in (("ever_requested", "requested_rate"),
                               ("ever_supported", "supported_rate")):
            if all(source in row for row in states.values()):
                result[target] = sum(bool(row[source]) for row in states.values()) / n
        if "supported_rate" in result:
            result["supported_count"] = sum(row["ever_supported"] for row in states.values())
        result["pending"] = sum(row.get("pending_day") is not None for row in states.values())
    return result


def build_replay(summary, days, events, initial=None, *, allow_initial_only=False):
    """Use exact recorded days. Missing snapshots stay missing, with no interpolation."""
    end = summary.get("complete_steps")
    if type(end) is not int or end < (0 if allow_initial_only else 1):
        raise ValueError("replay requires a completed experiment")
    actors = _roster(summary, initial, events)
    actor_ids = {row["id"] for row in actors}
    n = summary.get("n_students", sum(row["role"] == "student" for row in actors))
    daily = {int(row["day"]): row for row in days if _number(row.get("day"))}
    recorded = defaultdict(list)
    for position, event in enumerate(events):
        if type(event.get("day")) is int and 1 <= event["day"] <= end:
            recorded[event["day"]].append((event.get("ordinal", position), position, event))
    initial_states = {actor: _state(row) for actor, row in (initial or {}).get("states", {}).items()
                      if actor in actor_ids}
    frames = [{"day": 0, "phase": "initial", "states": initial_states,
               "metrics": _metrics(initial_states, {}, n, initial=True),
               "events": [], "contacts": [], "state_count": len(initial_states)}]
    transfer_by_day = {}
    transfer_targets = set()
    if summary.get("scenario") == "transfer_integration":
        transfer = summary.get("transfer_integration") or summarize_transfer(events, end)
        transfer_by_day = {row["day"]: row for row in (transfer or {}).get("daily_trajectory", [])}
        transfer_targets = set((transfer or {}).get("targets", []))
        transfer_targets.update(row["id"] for row in actors if row.get("transfer_newcomer"))
        if transfer_targets:
            for actor in actors:
                if actor["id"] in transfer_targets:
                    actor["transfer_newcomer"] = True
            frames[0]["metrics"].update(transfer_stable_contact_rate=0, transfer_active_contact_rate=0)
            initial_belonging = [initial_states.get(actor, {}).get("belonging") for actor in transfer_targets]
            if all(_number(value) for value in initial_belonging):
                frames[0]["metrics"]["transfer_belonging"] = sum(initial_belonging) / len(initial_belonging)
    intergroup_by_day = {}
    intergroup_roster = {}
    if summary.get("scenario") == "intergroup_bias":
        observation = summary.get("intergroup_bias") or summarize_intergroup(events, end)
        intergroup_by_day = {row["day"]: row for row in (observation or {}).get("daily_trajectory", [])}
        intergroup_roster = {row["id"]: row["intergroup_team"] for row in actors if row.get("intergroup_team")}
        intergroup_roster.update((row["actor"], row["detail"]["team"]) for row in events
                                 if row["action"] == "intergroup_membership" and row["status"] == "completed")
        for actor in actors:
            if actor["id"] in intergroup_roster:
                actor["intergroup_team"] = intergroup_roster[actor["id"]]
    discipline_by_day = {}
    if summary.get("scenario") == "discipline":
        discipline = summary.get("discipline") or summarize_discipline(events, end)
        discipline_by_day = {row["day"]: row for row in (discipline or {}).get("daily_trajectory", [])}
        initials = [state["teacher_trust"] for state in initial_states.values() if "teacher_trust" in state]
        if initials:
            frames[0]["metrics"]["discipline_teacher_trust"] = sum(initials) / len(initials)
    integrity_by_day = {}
    if summary.get("scenario") == "academic_integrity":
        integrity = summary.get("academic_integrity") or summarize_integrity(events, end)
        integrity_by_day = {row["day"]: row for row in (integrity or {}).get("daily_trajectory", [])}
    warnings = []
    if not initial:
        warnings.append("此旧实验没有第 0 天初始快照；第 0 天状态和初始连线不可用。")
    for day in range(1, end + 1):
        states, actions, contacts = {}, [], {}
        for ordinal, _, event in sorted(recorded[day], key=lambda item: item[:2]):
            actor, action = event["actor"], event["action"]
            if action == "support_observation":
                continue
            if action == "student_state":
                if actor in states:
                    raise ValueError(f"duplicate end-of-day state: {day}/{actor}")
                states[actor] = _state(event.get("detail") or {})
                continue
            detail = {key: value for key, value in (event.get("detail") or {}).items()
                      if key in DETAIL_FIELDS and (value is None or isinstance(value, (str, bool))
                                                   or _number(value))}
            if action == "integrity_choice":
                detail.update(event["detail"]["factors"])
            subjects = {actor} & actor_ids
            subjects.update(value for value in detail.values()
                            if isinstance(value, str) and value in actor_ids)
            if action in {"relationship_formed", "relationship_estranged"}:
                if subjects & transfer_targets:
                    detail["transfer_contact"] = True
                partner = detail.get("partner")
                if (actor in intergroup_roster and partner in intergroup_roster
                        and intergroup_roster[actor] != intergroup_roster[partner]):
                    detail["cross_group_tie"] = True
            actions.append({"ordinal": ordinal, "actor": actor, "action": action,
                            "status": event["status"], "reason": event.get("reason"),
                            "detail": detail, "subjects": sorted(subjects)})
            for pair in _contacts(event, actor_ids):
                edge = contacts.setdefault(pair, {"a": pair[0], "b": pair[1],
                                                   "count": 0, "kinds": set()})
                edge["count"] += 1
                edge["kinds"].add(action)
        if len(states) != n:
            warnings.append(f"第 {day} 天仅有 {len(states)}/{n} 名学生的日末状态，缺失值不作填补。")
        metrics = _metrics(states, daily.get(day, {}), n)
        if transfer_day := transfer_by_day.get(day):
            metrics.update(transfer_stable_contact_rate=transfer_day["stable_contact_rate"],
                           transfer_active_contact_rate=transfer_day["active_contact_rate"],
                           transfer_belonging=transfer_day["mean_belonging"])
        if probe := intergroup_by_day.get(day):
            metrics.update(intergroup_cross_acceptance_rate=probe["cross_group_acceptance_rate"],
                           intergroup_same_acceptance_rate=probe["same_group_acceptance_rate"],
                           intergroup_exclusion_rate=probe["selective_exclusion_rate"],
                           intergroup_active_tie_rate=probe["cross_group_active_tie_rate"])
        if behavior := discipline_by_day.get(day):
            metrics.update(discipline_reoffense_rate=behavior["cumulative_reoffense_rate"],
                           discipline_attendance_rate=behavior["cumulative_attendance_rate"],
                           discipline_teacher_trust=behavior["mean_teacher_trust"])
        if assessment := integrity_by_day.get(day):
            metrics.update(integrity_assessment_cheating_rate=assessment["cheating_rate"],
                           integrity_post_cheating_rate=assessment["cumulative_post_cheating_rate"],
                           integrity_submission_rate=assessment["submission_rate"],
                           integrity_authorized_help_rate=assessment["authorized_help_rate"],
                           integrity_rule_clarity=assessment["mean_rule_clarity"])
        frames.append({"day": day, "phase": "end_of_day", "states": states,
                       "state_count": len(states), "metrics": metrics,
                       "events": actions, "contacts": [
                           {**edge, "kinds": sorted(edge["kinds"])} for edge in contacts.values()]})
    return {"schema_version": 1, "last_day": end, "actors": actors,
            "n_students": n, "scenario": summary.get("scenario"), "condition": summary.get("condition"),
            "initial_available": bool(initial), "initial_edges": (initial or {}).get("edges", []),
            "warnings": warnings, "frames": frames,
            "state_timing": "第 0 天为初始化；第 1–T 天为当天全部行动完成后的日末状态。"}


def read_replay(run, *, use_saved=True):
    run = Path(run)
    saved = run / "replay.json"
    if use_saved and saved.is_file():
        return json.loads(saved.read_text(encoding="utf-8"))
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    with (run / "events.jsonl").open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream if line.strip()]
    days = []
    path = run / "daily_metrics.csv"
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                parsed = {}
                for key, value in row.items():
                    try:
                        parsed[key] = float(value)
                    except (ValueError, TypeError):
                        parsed[key] = None
                days.append(parsed)
    initial_path = run / "initial_state.json"
    initial = (json.loads(initial_path.read_text(encoding="utf-8"))
               if initial_path.is_file() else None)
    return build_replay(summary, days, events, initial)
