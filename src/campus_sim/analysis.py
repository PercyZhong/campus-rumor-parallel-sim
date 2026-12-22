"""Export only authoritative facts through Society0's read-only Observation."""

import csv
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

from society0.kernel.observation import Observation

from . import (
    academic_integrity,
    discipline,
    intergroup_bias,
    transfer_integration,
    transfer_longitudinal,
)
from .domain import Config, campus_calendar
from .game_master import export_records as export_gm_records
from .game_master import read_records as read_gm_records
from .game_master import summarize_records as summarize_gm_records
from .intervention_protocol import save_protocol
from .network import diagnostics as network_diagnostics
from .replay import read_replay
from .role_snapshots import export_snapshot_rows, read_snapshot_rows
from .school_bullying import VALUE_KEYS
from .school_bullying import summarize_values as summarize_bullying_values
from .social_actions import verify_events as verify_social_events
from .social_competition import svo_group
from .support_process import build_support_process
from .support_reminder import AXIS as REMINDER_AXIS
from .support_reminder import REMINDER_DAY
from .support_reminder import measure as measure_reminders
from .svo_study import AXIS as SVO_AXIS
from .svo_study import DECISION_EVENT as STUDY_DECISION
from .svo_study import SCENARIO as SVO_SCENARIO
from .svo_study import summarize as summarize_svo_study

SCHEMA_VERSION = 1
ACTION_NAMES = ("attend", "rest", "peer", "request", "accept_support")


def interaction_records(events):
    """Project observed actions into one auditable interaction shape."""
    records = []
    for event in events:
        action, detail = event["action"], event["detail"]
        common = {"day": event["day"], "ordinal": event["ordinal"],
                  "source_action": action, "actor": event["actor"],
                  "status": event["status"]}
        if action == "peer" and event["status"] == "completed":
            records.append({**common, "kind": "peer_dialogue",
                            "participants": [event["actor"], detail["partner"]],
                            "venue": None, "response": "dialogue_recorded",
                            "outcome": "completed",
                            "partner_response": detail.get("partner_response", "not_recorded"),
                            "response_basis": detail.get("response_basis", "not_recorded")})
        elif action == "peer" and event["status"] == "rejected":
            records.append({**common, "kind": "peer_dialogue",
                            "participants": [event["actor"]], "venue": None,
                            "response": "unavailable", "outcome": event.get("reason")})
        elif action == "peer_invitation" and event["status"] == "completed":
            records.append({**common, "kind": "peer_invitation",
                            "participants": [event["actor"], detail["partner"]],
                            "venue": None, "response": detail.get("response"),
                            "outcome": "invited"})
        elif action == "peer_response":
            records.append({**common, "kind": "peer_response",
                            "participants": [detail.get("inviter"), event["actor"]],
                            "venue": None, "response": event["status"],
                            "outcome": "responded", "delayed": detail.get("delayed", False)})
        elif action == "peer_callback" and event["status"] == "completed":
            records.append({**common, "kind": "peer_callback",
                            "participants": [event["actor"], detail["inviter"]],
                            "venue": None, "response": "accepted",
                            "outcome": "callback", "source_day": detail["source_day"]})
        elif action == "attend" and event["status"] == "completed":
            context = detail.get("context") or {}
            records.append({**common, "kind": "class_attendance",
                            "participants": ([event["actor"], detail["classmate"]]
                                             if detail.get("classmate") else [event["actor"]]),
                            "venue": context.get("venue"),
                            "response": "not_recorded", "outcome": "attended"})
        elif action == "study_group" and event["status"] == "completed":
            records.append({**common, "kind": "study_group_copresence",
                            "participants": detail["participants"],
                            "venue": detail["context"].get("venue"),
                            "response": "not_recorded", "outcome": "copresent"})
        elif action == "club_copresence" and event["status"] == "completed":
            records.append({**common, "kind": "club_copresence",
                            "participants": detail["participants"],
                            "venue": detail["context"].get("venue"),
                            "response": "not_recorded", "outcome": "copresent"})
        elif (action == "rest" and event["status"] == "completed"
              and detail.get("trigger") == "shared_residence_presence_v1"):
            records.append({**common, "kind": "residence_presence",
                            "participants": [event["actor"], *detail["roommates"]],
                            "venue": detail["context"]["venue"],
                            "response": "not_recorded", "outcome": "copresent"})
        elif action == "accept_support" and event["status"] == "completed":
            records.append({**common, "kind": "service_contact",
                            "participants": [event["actor"],
                                             detail.get("staff_id") or "service:main"],
                            "venue": None, "response": "service_delivered",
                            "outcome": "completed"})
        elif action == "staff_follow_up" and event["status"] == "completed":
            records.append({**common, "kind": "service_follow_up",
                            "participants": [detail.get("staff_id") or "service:main",
                                             event["actor"]],
                            "venue": None, "response": "not_recorded",
                            "outcome": "completed"})
        elif action == "academic_check_in" and event["status"] == "completed":
            records.append({**common, "kind": "academic_check_in",
                            "participants": [detail["teacher_id"], event["actor"]],
                            "venue": None, "response": "not_recorded",
                            "outcome": "completed"})
        elif action == "peer_support_offer":
            records.append({**common, "kind": "peer_support_offer",
                            "participants": [detail["committee_id"], event["actor"]],
                            "venue": None, "response": event["status"],
                            "outcome": "offered"})
        elif action == "professional_referral_offer":
            records.append({**common, "kind": "professional_referral_information",
                            "participants": [event["actor"], detail["student_id"]],
                            "venue": None, "response": "not_recorded",
                            "outcome": "information_offered_only"})
    return records


def selected_actions(events):
    """Use LLM decisions when present, otherwise student action attempts."""
    decisions = [event for event in events if event["action"] == "model_decision"
                 and event["status"] == "completed"]
    decisions_by_actor = {event["actor"] for event in decisions}
    source = decisions + [event for event in events
                          if event["actor"] not in decisions_by_actor
                          and event["action"] in ACTION_NAMES
                          and event["status"] in {"completed", "rejected"}]
    return [(event["actor"], event["day"], event["ordinal"], action)
            for event in sorted(source, key=lambda item: item["ordinal"])
            if (action := event["detail"].get("action", event["action"])) in ACTION_NAMES]


def trajectory_metrics(events):
    """Count each student's selected-action path and completed peer relationships."""
    by_actor = {}
    for actor, day, ordinal, action in selected_actions(events):
        by_actor.setdefault(actor, []).append((day, ordinal, action))
    transitions = Counter()
    longest_streak = 0
    for items in by_actor.values():
        path = [item[2] for item in sorted(items)]
        for left, right in itertools.pairwise(path):
            transitions[left, right] += 1
        for _, group in itertools.groupby(path):
            longest_streak = max(longest_streak, sum(1 for _ in group))
    peer_pairs = Counter(tuple(sorted((event["actor"], event["detail"]["partner"])))
                         for event in events if event["action"] == "peer"
                         and event["status"] == "completed")
    repeat_contacts = sum(count - 1 for count in peer_pairs.values())
    return {"trajectory_action_transitions": sum(
                count for (left, right), count in transitions.items() if left != right),
            "trajectory_transition_matrix": {
                left: {right: transitions[left, right] for right in ACTION_NAMES}
                for left in ACTION_NAMES},
            "trajectory_longest_same_action_streak": longest_streak,
            "trajectory_observed_students": len(by_actor),
            "peer_relationships_unique": len(peer_pairs),
            "peer_repeat_contacts": repeat_contacts,
            "peer_repeat_contact_rate": (repeat_contacts / sum(peer_pairs.values())
                                         if peer_pairs else None)}


def trajectory_assessment(events, students, complete_step, window_days=7):
    """Build a compact, auditable trajectory assessment for review and plotting."""
    profiles = trajectory_profiles(events, students, complete_step, window_days)
    history = trajectory_profile_history(events, students, complete_step, window_days)
    selected = selected_actions(events)
    by_student = {student["id"]: [] for student in students}
    daily = defaultdict(Counter)
    outcome_events = [event for event in events if event["action"] in ACTION_NAMES
                      and event["status"] in {"completed", "rejected"}]
    outcomes = {(event["day"], event["actor"], event["detail"].get("period")):
                event for event in outcome_events}
    by_ordinal = {event["ordinal"]: event for event in events}
    for actor, day, ordinal, action in selected:
        source = by_ordinal[ordinal]
        period = source["detail"].get("period")
        outcome = (outcomes.get((day, actor, period))
                   if source["action"] == "model_decision" else source)
        by_student.setdefault(actor, []).append({"day": day, "ordinal": ordinal,
                                                  "action": action, "period": period,
                                                  "status": (outcome or source)["status"],
                                                  "reason": (outcome or source).get("reason")})
        daily[day][action] += 1
    for path in by_student.values():
        path.sort(key=lambda item: (item["day"], item["ordinal"]))
    action_names = list(ACTION_NAMES)
    daily_rows = [{"day": day, **{action: counts.get(action, 0) for action in action_names}}
                  for day, counts in sorted(daily.items())]
    profile_rows = profiles["by_student"]
    for student_id, row in profile_rows.items():
        row["action_path"] = by_student.get(student_id, [])
        row["action_days"] = len({item["day"] for item in row["action_path"]})
        row["action_counts"] = dict(Counter(item["action"] for item in row["action_path"]))
    return {"window_days": profiles["window_days"], "window_start": profiles["window_start"],
            "window_end": profiles["window_end"], "complete_step": complete_step,
            "action_names": action_names, "daily_action_counts": daily_rows,
            "trajectory_metrics": trajectory_metrics(events),
            "trajectory_type_counts": profiles["trajectory_type_counts"],
            "isolation_status_counts": profiles["isolation_status_counts"],
            "trajectory_history": history,
            "eligible_students": profiles["eligible_students"], "students": profile_rows}


def trajectory_profiles(events, students, complete_step, window_days=7):
    """Classify observed recent paths without inventing unrecorded contact."""
    start = max(1, complete_step - window_days + 1)
    window = [event for event in events if start <= event["day"] <= complete_step]
    social_kinds = {"peer_dialogue", "class_attendance", "study_group_copresence",
                    "residence_presence", "club_copresence"}
    contacts = defaultdict(set)
    for record in interaction_records(window):
        if record["kind"] not in social_kinds or record["status"] != "completed":
            continue
        if len(set(record["participants"])) < 2:
            continue
        for actor in record["participants"]:
            contacts[actor].add(record["day"])
    snapshots = defaultdict(set)
    scheduled = defaultdict(set)
    missed = defaultdict(set)
    invitations = defaultdict(set)
    invitation_opportunities = defaultdict(set)
    requests = defaultdict(set)
    for event in window:
        actor, day, action = event["actor"], event["day"], event["action"]
        if action == "student_state" and event["status"] == "completed":
            snapshots[actor].add(day)
        if action in {"attend", "course_absence"} and event["status"] == "completed":
            scheduled[actor].add(day)
        if action == "course_absence" and event["status"] == "completed":
            missed[actor].add(day)
        if action == "peer_invitation" and event["status"] == "completed":
            invitations[actor].add(day)
            invitation_opportunities[actor].add(day)
            partner = event["detail"].get("partner")
            if partner:
                invitation_opportunities[partner].add(day)
    for actor, day, _, action in selected_actions(window):
        if action == "request":
            requests[actor].add(day)
    complete_window = complete_step >= window_days
    by_student = {}
    types = Counter()
    isolation = Counter()
    for student in sorted(students, key=lambda row: row["id"]):
        actor = student["id"]
        observed_days = len(snapshots[actor])
        eligible = complete_window and observed_days == window_days
        opportunity_days = scheduled[actor] | invitation_opportunities[actor]
        contact_days = len(contacts[actor])
        if not eligible:
            kind = "insufficient_observation"
            isolation_status = "insufficient_observation"
        else:
            if contact_days == 0:
                isolation_status = ("no_contact_despite_opportunity" if opportunity_days
                                    else "no_observed_opportunity")
            else:
                isolation_status = "contact_observed"
            if len(missed[actor]) >= 3:
                kind = "persistent_absence"
            elif len(requests[actor]) >= 2:
                kind = "repeated_help_attempts"
            elif contact_days == 0:
                kind = "no_social_contact"
            else:
                kind = "mixed_or_connected"
        row = {"student_id": actor, "window_start": start, "window_end": complete_step,
               "observed_snapshot_days": observed_days,
               "scheduled_course_days": len(scheduled[actor]),
               "missed_course_days": len(missed[actor]),
               "peer_invitation_days": len(invitations[actor]),
               "social_opportunity_days": len(opportunity_days),
               "social_contact_days": contact_days,
               "request_attempt_days": len(requests[actor]),
               "trajectory_type": kind, "isolation_status": isolation_status}
        by_student[actor] = row
        types[kind] += 1
        isolation[isolation_status] += 1
    return {"window_days": window_days, "window_start": start,
            "window_end": complete_step, "eligible_students": sum(
                row["trajectory_type"] != "insufficient_observation"
                for row in by_student.values()),
            "trajectory_type_counts": dict(types),
            "isolation_status_counts": dict(isolation),
            "by_student": by_student}


def trajectory_profile_history(events, students, complete_step, window_days=7):
    """Classify each complete rolling window and expose type transitions."""
    if window_days < 1:
        raise ValueError("window_days must be positive")
    windows = []
    first_end = window_days
    for end in range(first_end, complete_step + 1):
        profiles = trajectory_profiles(events, students, end, window_days)
        if profiles["eligible_students"]:
            windows.append({"window_start": profiles["window_start"],
                            "window_end": end,
                            "trajectory_type_counts": profiles["trajectory_type_counts"],
                            "isolation_status_counts": profiles["isolation_status_counts"],
                            "by_student": profiles["by_student"]})
    transitions = []
    for previous, current in itertools.pairwise(windows):
        for student in sorted(current["by_student"]):
            before = previous["by_student"].get(student, {}).get("trajectory_type")
            after = current["by_student"][student]["trajectory_type"]
            if before and after != before:
                transitions.append({"student_id": student, "from": before, "to": after,
                                    "window_end": current["window_end"]})
    matrix = Counter((row["from"], row["to"]) for row in transitions)
    return {"window_days": window_days, "windows": windows,
            "transitions": transitions,
            "transition_counts": {f"{left}->{right}": count
                                   for (left, right), count in sorted(matrix.items())}}


def support_window_metrics(events, complete_step, width=3):
    """Describe selected actions around first completed request and support events."""
    paths = {}
    for actor, day, _, action in selected_actions(events):
        paths.setdefault(actor, []).append((day, action))
    anchors = {}
    for event in sorted(events, key=lambda item: item["ordinal"]):
        if event["status"] == "completed" and event["action"] in {
                "request", "accept_support"}:
            anchors.setdefault(event["action"], {}).setdefault(event["actor"], event["day"])
    result = {"window_days": width}
    for action, windows in (("request", ("before", "after")),
                            ("accept_support", ("after",))):
        anchor_days = anchors.get(action, {})
        prefix = "request" if action == "request" else "support"
        for window in windows:
            counts = {name: 0 for name in ACTION_NAMES}
            eligible = 0
            for actor, day in anchor_days.items():
                if window == "before" and day - width < 1:
                    continue
                if window == "after" and day + width > complete_step:
                    continue
                eligible += 1
                for selected_day, chosen in paths.get(actor, []):
                    if (day - width <= selected_day < day if window == "before"
                            else day < selected_day <= day + width):
                        counts[chosen] += 1
            result[f"{prefix}_{window}_eligible_students"] = eligible
            result[f"{prefix}_{window}_censored_students"] = len(anchor_days) - eligible
            result[f"{prefix}_{window}_action_counts"] = counts
    return result


def support_recovery_metrics(events, complete_step, width=3):
    """Pair end-of-day states around each student's first completed support."""
    snapshots = {}
    for event in events:
        if event["action"] != "student_state" or event["status"] != "completed":
            continue
        detail = event["detail"]
        if detail.get("phase") == "end_of_day_v1":
            key = event["day"], event["actor"]
            if key in snapshots:
                raise ValueError("duplicate end-of-day student state")
            if any(not isinstance(detail.get(name), (int, float))
                   or isinstance(detail[name], bool) or not 0 <= detail[name] <= 1
                   for name in ("stress", "mood", "connection")):
                raise ValueError("invalid end-of-day student state")
            snapshots[key] = detail
    anchors = {}
    support_transitions = defaultdict(list)
    for event in sorted(events, key=lambda item: item["ordinal"]):
        if event["status"] != "completed":
            continue
        if event["action"] == "accept_support":
            anchors.setdefault(event["actor"], event["day"])
            support_transitions[event["actor"]].append((event["day"], True))
        elif event["action"] == "support_recontact_available":
            support_transitions[event["actor"]].append((event["day"], False))
    censored = sum(day + width > complete_step for day in anchors.values())
    missing = 0
    observed = []
    for actor, day in anchors.items():
        if day + width > complete_step:
            continue
        first = snapshots.get((day, actor))
        last = snapshots.get((day + width, actor))
        if first is None or last is None:
            missing += 1
            continue
        # Eligibility can reopen during the observation window. The student still
        # belongs to the first-support cohort, even if the current flag is false.
        expected = next(active for transition_day, active in reversed(support_transitions[actor])
                        if transition_day <= day + width)
        if first.get("supported") is not True or last.get("supported") is not expected:
            raise ValueError("supported student state disagrees with support event")
        observed.append({name: last[name] - first[name]
                         for name in ("stress", "mood", "connection")})
    return {"window_days": width, "supported_students": len(anchors),
            "observed_students": len(observed), "censored_students": censored,
            "missing_snapshot_students": missing,
            "mean_change": {name: (sum(row[name] for row in observed) / len(observed)
                                  if observed else None)
                            for name in ("stress", "mood", "connection")}}


def course_exposure_metrics(events):
    """Describe recorded attendance contexts without inferring missing schedules."""
    attendance = [event for event in events if event["action"] == "attend"
                  and event["status"] == "completed"]
    by_actor = {}
    for event in attendance:
        actor = event["actor"]
        row = by_actor.setdefault(actor, {"attendance_days": set(),
                                          "recorded_contexts": 0,
                                          "courses": set(), "venues": set()})
        row["attendance_days"].add(event["day"])
        context = event["detail"].get("context")
        if not isinstance(context, dict) or not all(
                isinstance(context.get(key), str) and context[key]
                for key in ("course_id", "venue")):
            continue
        row["recorded_contexts"] += 1
        row["courses"].add(context["course_id"])
        row["venues"].add(context["venue"])
    observed = sum(row["recorded_contexts"] for row in by_actor.values())
    courses = set().union(*(row["courses"] for row in by_actor.values()))
    venues = set().union(*(row["venues"] for row in by_actor.values()))
    return {"attendance_events": len(attendance),
            "context_recorded_events": observed,
            "context_missing_events": len(attendance) - observed,
            "unique_courses": len(courses) if observed else None,
            "unique_venues": len(venues) if observed else None,
            "students_with_attendance": len(by_actor),
            "students_with_recorded_context": sum(
                row["recorded_contexts"] > 0 for row in by_actor.values()),
            "by_student": {actor: {
                "attendance_days": len(row["attendance_days"]),
                "recorded_contexts": row["recorded_contexts"],
                "unique_courses": len(row["courses"]) if row["recorded_contexts"] else None,
                "unique_venues": len(row["venues"]) if row["recorded_contexts"] else None}
                for actor, row in sorted(by_actor.items())}}


def campus_environment_metrics(events):
    """Count observed course bookings and rejected attempts by recorded reason."""
    completed = [event for event in events if event["action"] == "attend"
                 and event["status"] == "completed"]
    rejected = [event for event in events if event["action"] == "attend"
                and event["status"] == "rejected"]
    venues = Counter((event["detail"].get("context") or {}).get("venue")
                     for event in completed)
    venues.pop(None, None)
    occupancy = Counter()
    actor_slots = set()
    for event in completed:
        schedule = event["detail"].get("schedule")
        if not isinstance(schedule, dict):
            continue
        if not schedule.get("open"):
            raise ValueError("attendance recorded for a closed course")
        seat = (event["day"], schedule["course_id"], schedule["venue"], schedule["slot"])
        actor_slot = (event["day"], event["actor"], schedule["slot"])
        if actor_slot in actor_slots:
            raise ValueError("student has conflicting campus bookings")
        actor_slots.add(actor_slot)
        occupancy[seat] += 1
        if occupancy[seat] > schedule["capacity"]:
            raise ValueError("course occupancy exceeds recorded capacity")
    absences = [event for event in events if event["action"] == "course_absence"
                and event["status"] == "completed"]
    missed = Counter(event["actor"] for event in absences)
    return {"course_attendance_events": len(completed),
            "course_rejected_attempts": len(rejected),
            "course_rejection_reasons": dict(Counter(event.get("reason") for event in rejected)),
            "venue_usage": dict(sorted(venues.items())),
            "scheduled_course_sessions": len(occupancy),
            "missed_scheduled_courses": len(absences),
            "students_with_scheduled_absence": len(missed),
            "longest_missed_course_streak": max(
                (event["detail"].get("missed_course_streak", 0) for event in absences),
                default=0)}


def interaction_network_metrics(events):
    """Track observed student pairs by day and interaction source."""
    sources = ("peer", "class_contact", "study_group_copresence",
               "residence_copresence", "club_copresence")
    if any(event["action"] in {"intergroup_membership", "intergroup_contact"} for event in events):
        sources += ("intergroup_contact",)
    if any(event["action"] in {"transfer_arrival", "transfer_exchange"} for event in events):
        sources += ("transfer_exchange",)
    occurrences = []
    for event in events:
        if event["status"] != "completed":
            continue
        detail = event["detail"]
        if event["action"] == "peer" and detail.get("partner"):
            pairs = [(event["actor"], detail["partner"])]
            source = "peer"
        elif event["action"] in {"transfer_exchange", "intergroup_contact"}:
            pairs = [(event["actor"], detail["partner"])]
            source = event["action"]
        elif event["action"] == "attend" and detail.get("classmate"):
            pairs = [(event["actor"], detail["classmate"])]
            source = "class_contact"
        elif event["action"] == "study_group":
            pairs = list(itertools.combinations(detail["participants"], 2))
            source = "study_group_copresence"
        elif event["action"] == "club_copresence":
            pairs = list(itertools.combinations(detail["participants"], 2))
            source = "club_copresence"
        elif (event["action"] == "rest"
              and detail.get("trigger") == "shared_residence_presence_v1"):
            pairs = [(event["actor"], sid) for sid in detail["roommates"]]
            source = "residence_copresence"
        else:
            continue
        for left, right in pairs:
            if left == right:
                raise ValueError("interaction network contains self contact")
            occurrences.append((event["day"], event["ordinal"], source,
                                tuple(sorted((left, right)))))
    observed = set()
    by_source = {source: set() for source in sources}
    daily = {}
    for day, _, source, pair in sorted(occurrences):
        row = daily.setdefault(day, {"day": day, "contacts": 0,
                                     "new_edges": 0, "repeat_contacts": 0})
        row["contacts"] += 1
        if pair in observed:
            row["repeat_contacts"] += 1
        else:
            row["new_edges"] += 1
            observed.add(pair)
        by_source[source].add(pair)
    return {"interaction_network_unique_edges": len(observed),
            "interaction_network_edges_by_source": {
                source: len(by_source[source]) for source in sources},
            "interaction_network_contacts_by_source": {
                source: sum(item[2] == source for item in occurrences) for source in sources},
            "interaction_network_daily_change": list(daily.values())}


def _read(run_dir):
    with Observation(run_dir) as observation:
        status = observation.status()
        complete = status["complete"]["step"]
        if complete < 1:
            raise ValueError("no complete simulation step")
        def facts(view):
            days = [json.loads(body) for _, body in view.iter_query(
                "SELECT day,body FROM campus_days WHERE day<=? ORDER BY day", (complete,))]
            events = [{"ordinal": ordinal, "day": day, "actor": actor, "action": action,
                       "status": result, "reason": reason, "detail": json.loads(detail)}
                      for ordinal, day, actor, action, result, reason, detail in view.iter_query(
                          "SELECT ordinal,day,actor,action,status,reason,detail FROM campus_events WHERE day<=? ORDER BY ordinal", (complete,))]
            students = [json.loads(body) for body, in view.iter_query(
                "SELECT body FROM campus_students ORDER BY id")]
            staff = [json.loads(body) for body, in view.iter_query(
                "SELECT body FROM campus_staff ORDER BY id")]
            return days, events, students, staff
        days, events, students, staff = observation.reader.read(facts)
        if len(days) != complete:
            raise ValueError("complete step and daily facts disagree")
        return status, days, events, students, staff


def summarize(run_dir):
    run_dir = Path(run_dir)
    status, days, events, students, staff = _read(run_dir)
    manifest = json.loads((run_dir / "runner.json").read_text(encoding="utf-8"))
    n = len(students)
    captured_config = Config.parse(manifest["contract"]["configuration"]["plugins"]["campus"])
    class_size = captured_config.class_size
    initial_network = _read_initial_state(run_dir)
    classes = {student.get("class_id") for student in students if student.get("class_id")}
    if (len(classes) != (n + class_size - 1) // class_size
            or sum(student.get("class_committee", False) for student in students)
            != len(classes)):
        raise ValueError("class assignments require one committee member per class")
    class_roster = ([{"class_id": group, "teacher_id": "t" + group.removeprefix("class-"),
                     "committee_id": next(student["id"] for student in students
                                          if student["class_id"] == group
                                          and student["class_committee"]),
                     "students": [student["id"] for student in students
                                  if student["class_id"] == group]}
                    for group in sorted(classes)])
    waits = [e["detail"]["wait_days"] for e in events if e["action"] == "accept_support" and e["status"] == "completed"]
    pending = sum(s["pending_day"] is not None for s in students)
    groups = {}
    for group in ("lower", "higher"):
        members = [s for s in students if s["initial_group"] == group]
        groups[group] = {"n": len(members), "supported": sum(s["ever_supported"] for s in members),
                         "support_rate": sum(s["ever_supported"] for s in members) / len(members) if members else None}
    action_counts = {}
    for event in events:
        key = event["action"] + ":" + event["status"]
        action_counts[key] = action_counts.get(key, 0) + 1
    deliveries = [event for event in events if event["action"] == "outreach_information"
                  and event["status"] == "completed"]
    exposures = [event for event in events if event["action"] == "intervention_exposure"
                 and event["status"] == "completed"]
    decisions = [e for e in events if e["action"] == "model_decision" and e["status"] == "completed"]
    selection_counts = {name: sum(e["detail"].get("action") == name for e in decisions)
                        for name in ACTION_NAMES}
    selection_rates = {name: count / len(decisions) if decisions else None
                       for name, count in selection_counts.items()}
    peer_events = [e for e in events if e["action"] == "peer" and e["status"] == "completed"]
    peer_invitations = [e for e in events if e["action"] == "peer_invitation"
                        and e["status"] == "completed"]
    peer_responses = [e for e in events if e["action"] == "peer_response"]
    delayed_peer_responses = [e for e in peer_responses if e["detail"].get("delayed")]
    callbacks = [e for e in events if e["action"] == "peer_callback"
                 and e["status"] == "completed"]
    delayed_dialogues = sum(bool(e["detail"].get("delayed_response")) for e in peer_events)
    accepted_responses = sum(e["status"] == "accepted" for e in peer_responses)
    peer_llm = [e for e in peer_events if e["detail"].get("backend") == "llm"]
    peer_valid = [e for e in peer_llm if len(e["detail"].get("turns", [])) == 4]
    trajectories = trajectory_metrics(events)
    profiles = trajectory_profiles(events, students, status["complete"]["step"])
    support_windows = support_window_metrics(events, status["complete"]["step"])
    recovery = support_recovery_metrics(events, status["complete"]["step"])
    course_exposure = course_exposure_metrics(events)
    environment = campus_environment_metrics(events)
    network = interaction_network_metrics(events)
    relationships = Counter()
    relationship_types = Counter()
    relationship_strengths = []
    for event in peer_events:
        rel = event["detail"].get("relationship") or {}
        if rel:
            relationships["formed" if rel.get("contacts") == 1 else "repeated"] += 1
            relationship_types[rel.get("relationship_type", "unknown")] += 1
            relationship_strengths.append(rel.get("strength", 0))
    memory_actions = Counter()
    for student in students:
        memory_actions.update(student.get("long_term_memory", {}).get("action_counts", {}))
    peer_partners = {e["detail"].get("partner") for e in peer_events}
    classmate_events = [e for e in events if e["action"] == "attend"
                        and e["status"] == "completed" and e["detail"].get("classmate")]
    current_contacts = [e for e in classmate_events if e["detail"].get("contact_rule")
                        == "same_course_prior_attendance_v1"]
    invalid_contacts = [e for e in current_contacts if e["detail"]["classmate"] == e["actor"]]
    if invalid_contacts:
        raise ValueError("class attendance contains self contact")
    attendance = {(e["day"], e["actor"]): (e["ordinal"], e["detail"].get("context"))
                  for e in events if e["action"] == "attend" and e["status"] == "completed"}
    if any((partner := attendance.get((e["day"], e["detail"]["classmate"]))) is None
           or partner[0] >= e["ordinal"] or partner[1] != e["detail"]["context"]
           for e in current_contacts):
        raise ValueError("class contact lacks same-day shared attendance")
    study_groups = [e for e in events if e["action"] == "study_group"
                    and e["status"] == "completed"]
    for event in study_groups:
        detail = event["detail"]
        participants = detail["participants"]
        if (len(participants) != 3 or len(set(participants)) != 3
                or participants[-1] != event["actor"]
                or detail.get("trigger") != "third_same_course_arrival_v1"
                or any((attended := attendance.get((event["day"], sid))) is None
                       or attended[0] >= event["ordinal"]
                       or attended[1] != detail["context"] for sid in participants)):
            raise ValueError("study group lacks three prior same-course arrivals")
    residence_events = [e for e in events if e["action"] == "rest"
                        and e["status"] == "completed"
                        and e["detail"].get("trigger") == "shared_residence_presence_v1"]
    residence = defaultdict(list)
    for event in sorted(residence_events, key=lambda item: item["ordinal"]):
        detail = event["detail"]
        venue = detail["context"]["venue"]
        earlier = residence[event["day"], venue]
        if event["actor"] in earlier or detail["roommates"] != earlier:
            raise ValueError("residence copresence lacks prior same-venue arrival")
        earlier.append(event["actor"])
    club_events = [e for e in events if e["action"] == "club_copresence"
                   and e["status"] == "completed"]
    club_attendance = {}
    for event in events:
        if event["action"] == "attend" and event["status"] == "completed":
            context = event["detail"].get("club_context")
            if context:
                club_attendance[event["day"], event["actor"]] = (
                    event["ordinal"], context)
    for event in sorted(club_events, key=lambda item: item["ordinal"]):
        detail = event["detail"]
        context = detail["context"]
        participants = detail["participants"]
        if (len(participants) < 2 or participants[-1] != event["actor"]
                or detail.get("trigger") != "same_club_prior_attendance_v1"
                or any((arrival := club_attendance.get((event["day"], sid))) is None
                       or arrival[0] >= event["ordinal"] or arrival[1] != context
                       for sid in participants)):
            raise ValueError("club copresence lacks prior same-club arrival")
    recorded_model_calls = sum(
        e["action"] == "model_decision" or
        (e["action"] == "peer" and e["status"] == "completed"
         and e["detail"].get("backend") == "llm") for e in events)
    teacher_model_reviews = [e for e in events if e["action"] == "teacher_review"
                             and e["status"] == "completed"
                             and e["detail"].get("backend") == "llm"]
    adviser_model_reviews = [e for e in events if e["action"] == "adviser_review"
                             and e["detail"].get("backend") == "llm"]
    recorded_model_calls += sum(e["detail"]["usage"].get("request_calls", 1)
                                for e in teacher_model_reviews)
    recorded_model_calls += sum(e["detail"]["usage"].get("request_calls", 1)
                                for e in adviser_model_reviews)
    social_decisions = [e for e in events if e["action"] == "social_model_decision"]
    specialized_decisions = [e for e in events if e["action"] in {
        "social_model_decision", "peer_pressure_model_decision", "rumor_model_decision", "family_model_decision", "bullying_model_decision",
        "romantic_response_model_decision", "romantic_coping_model_decision",
        "refusal_teacher_model_decision", "refusal_peer_model_decision", "refusal_avoid_model_decision",
        STUDY_DECISION}]
    if captured_config.specialized_driver == "llm" and captured_config.svo_mode is None:
        verify_social_events(events, n, status["complete"]["step"],
                             manifest["contract"]["configuration"]["plugins"]["campus"]["scenario"],
                             manifest["contract"]["configuration"]["plugins"]["campus"].get(
                                 "school_refusal_strategy" if manifest["contract"]["configuration"]["plugins"]["campus"]["scenario"] == "school_refusal"
                                 else "bullying_teacher_strategy"), class_size=class_size)
    recorded_model_calls += sum(e["detail"]["usage"].get("request_calls", 1) for e in specialized_decisions)
    summary = {"schema_version": SCHEMA_VERSION, "run_id": status["run_id"],
               "status": "failed_diagnostic" if status["failed"] else "complete_steps_only",
               "complete_steps": status["complete"]["step"],
               "scenario_git": manifest["contract"]["release"]["scenario_git"],
               "society0_git": manifest["contract"]["release"]["society0_git"],
               "config_sha256": manifest["contract"]["configuration"]["config_sha256"],
               "condition": manifest["contract"]["configuration"]["plugins"]["campus"]["condition"],
               "seed": manifest["contract"]["configuration"]["plugins"]["campus"]["seed"],
               "n_students": n, "n_staff": len(staff),
               "network": network_diagnostics(captured_config, students, (initial_network or {}).get("edges"), events),
               "class_size": class_size, "class_count": len(classes),
               "class_roster": class_roster,
               "teacher_count": len(classes),
               "teacher_model_decision_count": len(teacher_model_reviews),
               "adviser_model_decision_count": len(adviser_model_reviews),
               "social_model_decision_count": len(social_decisions),
               "specialized_model_decision_count": len(specialized_decisions),
               "bullying_model_decision_count": sum(e["action"] == "bullying_model_decision" for e in specialized_decisions),
               "family_model_decision_count": sum(e["action"] == "family_model_decision" for e in specialized_decisions),
               "romantic_response_model_decision_count": sum(e["action"] == "romantic_response_model_decision" for e in specialized_decisions),
               "romantic_coping_model_decision_count": sum(e["action"] == "romantic_coping_model_decision" for e in specialized_decisions),
               "refusal_teacher_model_decision_count": sum(e["action"] == "refusal_teacher_model_decision" for e in specialized_decisions),
               "refusal_peer_model_decision_count": sum(e["action"] == "refusal_peer_model_decision" for e in specialized_decisions),
               "refusal_avoid_model_decision_count": sum(e["action"] == "refusal_avoid_model_decision" for e in specialized_decisions),
               "refusal_not_applicable_stage_slots": (
                   (2 * n + len(classes)) * status["complete"]["step"] - len(specialized_decisions)
                   if manifest["contract"]["configuration"]["plugins"]["campus"].get("specialized_driver") == "llm"
                   and manifest["contract"]["configuration"]["plugins"]["campus"].get("scenario") == "school_refusal" else None),
               "romantic_not_applicable_stage_slots": (
                   2 * n * status["complete"]["step"] - len(specialized_decisions)
                   if manifest["contract"]["configuration"]["plugins"]["campus"].get("specialized_driver") == "llm"
                   and manifest["contract"]["configuration"]["plugins"]["campus"].get("scenario") == "romantic_rejection" else None),
               "specialized_not_applicable_actor_days": (
                   (len(classes) if manifest["contract"]["configuration"]["plugins"]["campus"].get("scenario") == "school_bullying" else n) * status["complete"]["step"] - len(specialized_decisions)
                   if manifest["contract"]["configuration"]["plugins"]["campus"].get("specialized_driver") == "llm"
                   and manifest["contract"]["configuration"]["plugins"]["campus"].get("scenario") not in {"romantic_rejection", "school_refusal"} else None),
               "specialized_not_applicable_student_days": (
                   n * status["complete"]["step"] - len(specialized_decisions)
                   if manifest["contract"]["configuration"]["plugins"]["campus"].get("specialized_driver") == "llm"
                   and manifest["contract"]["configuration"]["plugins"]["campus"].get("scenario") not in {"school_bullying", "romantic_rejection", "school_refusal"} else None),
               "peer_pressure_model_decision_count": sum(e["action"] == "peer_pressure_model_decision" for e in specialized_decisions),
               "rumor_model_decision_count": sum(e["action"] == "rumor_model_decision" for e in specialized_decisions),
               "specialized_decision_prompt": manifest["contract"]["release"].get("specialized_decision_prompt"),
               "specialized_driver": manifest["contract"]["configuration"]["plugins"]["campus"].get("specialized_driver", "rule"),
               "social_decision_prompt": manifest["contract"]["release"].get("social_decision_prompt"),
               "committee_count": sum(student["class_committee"] for student in students),
               "academic_check_in_count": sum(e["action"] == "academic_check_in"
                                              for e in events),
               "peer_support_offer_count": sum(e["action"] == "peer_support_offer"
                                               for e in events),
               "peer_support_accepted_count": sum(e["action"] == "peer_support_offer"
                                                  and e["status"] == "accepted"
                                                  for e in events),
               "professional_referral_offer_count": sum(
                   e["action"] == "professional_referral_offer" for e in events),
               "requested_count": sum(s["ever_requested"] for s in students),
               "requested_denominator": n, "supported_count": sum(s["ever_supported"] for s in students),
               "supported_denominator": n, "completed_wait_count": len(waits),
               "completed_wait_mean_days": sum(waits) / len(waits) if waits else None,
               "pending_count": pending, "pending_wait_excluded": pending,
               "low_connection_7d_count": sum(s["low_streak"] >= 7 for s in students),
               "low_connection_denominator": n,
               "stress_distribution": {"min": min(s["stress"] for s in students),
                    "mean": sum(s["stress"] for s in students) / n,
                    "max": max(s["stress"] for s in students),
                    "bins_0_to_1_by_0_2": [sum(min(4, int(s["stress"] * 5)) == i for s in students)
                                           for i in range(5)]},
               "initial_groups": groups, "action_counts": action_counts,
               "intervention_delivery_count": len(deliveries),
               "intervention_reached_students": len({event["actor"] for event in deliveries}),
               "intervention_exposure_student_days": len(exposures),
               "intervention_information_student_days": sum(
                   event["detail"].get("information_active", False) for event in exposures),
               "intervention_access_student_days": sum(
                   event["detail"].get("access_active", False)
                   and event["detail"].get("effective_access_barrier") <
                   manifest["contract"]["configuration"]["plugins"]["campus"]["access_barrier"]
                   for event in exposures),
               "model_decision_count": len(decisions),
               "action_selection_counts": selection_counts,
               "action_selection_rates": selection_rates,
               "peer_dialogue_completed": len(peer_events),
               "peer_dialogue_llm_completed": len(peer_llm),
               "peer_dialogue_valid_count": len(peer_valid),
               "peer_dialogue_valid_rate": (len(peer_valid) / len(peer_llm)
                                             if peer_llm else None),
               "peer_invitation_count": len(peer_invitations),
               "peer_response_counts": dict(Counter(e["status"] for e in peer_responses)),
               "peer_delayed_response_count": len(delayed_peer_responses),
               "peer_callback_count": len(callbacks),
               "peer_delayed_dialogue_count": delayed_dialogues,
               "peer_acceptance_rate": (accepted_responses / len(peer_responses)
                                        if peer_responses else None),
               "peer_dialogue_completion_rate": (len(peer_events) / len(peer_invitations)
                                                  if peer_invitations else None),
               "relationship_contacts_formed": relationships["formed"],
               "relationship_repeat_contacts": relationships["repeated"],
               "relationship_type_counts": dict(relationship_types),
               "relationship_mean_strength": (sum(relationship_strengths) /
                                               len(relationship_strengths)
                                               if relationship_strengths else None),
               "scenario_trigger_events": sum(e["action"] == "scenario_trigger"
                                               for e in events),
               "long_term_state_means": {
                   key: (sum(s[key] for s in students) / n
                         if all(key in s for s in students) else None)
                   for key in ("academic_engagement", "self_efficacy", "belonging",
                               "help_seeking_belief", "social_avoidance")},
               "long_term_memory": {
                   "students_with_partner_traces": sum(bool(s.get("long_term_memory", {}).get(
                       "partners")) for s in students),
                   "retained_partner_traces": sum(len(s.get("long_term_memory", {}).get(
                       "partners", {})) for s in students),
                   "action_counts": dict(memory_actions),
                   "event_types": sorted({event_type for s in students for event_type in
                                           s.get("long_term_memory", {}).get("events", {})}),
                   "students_with_event_memory": sum(bool(s.get("long_term_memory", {}).get(
                       "events")) for s in students)},
               **trajectories,
               "trajectory_profiles": {key: value for key, value in profiles.items()
                                       if key != "by_student"},
               "support_window_metrics": support_windows,
               "support_recovery_metrics": recovery,
               "course_exposure_metrics": course_exposure,
               "campus_environment_metrics": environment,
               **network,
               "trajectory_unique_peer_partners": len(peer_partners - {None}),
               "class_attendance_interactions": len(classmate_events),
               "study_group_events": len(study_groups),
               "residence_presence_events": len(residence_events),
               "club_copresence_events": len(club_events),
               "served_total": sum(d["served_today"] for d in days),
               "network_calls": recorded_model_calls,
               "paid_model_calls": recorded_model_calls,
               "interpretation": "uncalibrated model-internal scenario result"}
    summary["driver"] = manifest["contract"]["configuration"].get("driver", "rule")
    summary["model_provider"] = manifest["contract"]["configuration"]["plugins"]["campus"].get("model_provider")
    summary["model_id"] = manifest["contract"]["configuration"]["plugins"]["campus"].get("model_id")
    summary["model_base_url"] = manifest["contract"]["configuration"]["plugins"]["campus"].get("model_base_url")
    summary["model_enable_thinking"] = manifest["contract"]["configuration"]["plugins"]["campus"].get("model_enable_thinking")
    campus_config = manifest["contract"]["configuration"]["plugins"]["campus"]
    summary["periods_per_day"] = campus_config.get("periods_per_day", 1)
    summary["scenario"] = campus_config.get("scenario", "support_access")
    if captured_config.svo_mode is not None:
        summary[SVO_AXIS] = captured_config.svo_mode
        summary[SVO_SCENARIO] = summarize_svo_study(events, summary["complete_steps"], captured_config)
    summary["competition_intervention"] = campus_config.get("competition_intervention", "none")
    summary["family_pressure_level"] = campus_config.get("family_pressure_level", 0.5)
    summary["romantic_rejection_probability"] = campus_config.get(
        "romantic_rejection_probability", 0.5)
    summary["school_refusal_strategy"] = campus_config.get("school_refusal_strategy", "none")
    summary["peer_pressure_level"] = campus_config.get("peer_pressure_level", 0.5)
    summary["rumor_spread_level"] = campus_config.get("rumor_spread_level", 0.5)
    if summary["scenario"] == "social_competition":
        choices = [e for e in events if e["action"] == "social_choice"]
        votes = [e for e in events if e["action"] == "election_vote"]
        results = [e for e in events if e["action"] == "election_result"]
        impacts = [e for e in events if e["action"] == "social_impact"]
        expected = n * summary["complete_steps"]
        if len(choices) != expected or len(votes) != n or len(results) != len(classes):
            raise ValueError("social scenario event count disagrees with run configuration")
        daily_social = []
        for day in days:
            day_number = day["day"]
            subset = [e for e in choices if e["day"] == day_number]
            if len(subset) != n or len({e["actor"] for e in subset}) != n:
                raise ValueError("social scenario requires one choice per student per day")
            counts = {name: sum(e["status"] == name for e in subset)
                      for name in ("cooperate", "compete", "undermine")}
            long_term = day.get("long_term_state_means", {})
            daily_social.append({
                "day": day_number, "choice_counts": counts,
                "cooperation_rate": counts["cooperate"] / n,
                "competition_rate": counts["compete"] / n,
                "malicious_competition_rate": counts["undermine"] / n,
                "mean_stress": day.get("mean_stress"),
                "mean_mood": day.get("mean_mood"),
                "mean_belonging": long_term.get("belonging"),
                "mean_self_efficacy": long_term.get("self_efficacy"),
                "mean_social_avoidance": long_term.get("social_avoidance"),
            })
        choice_counts = {name: sum(e["status"] == name for e in choices)
                         for name in ("cooperate", "compete", "undermine")}
        orientations = {s["id"]: svo_group(s["svo_prosociality"]) for s in students}
        by_orientation = {group: {name: sum(
            e["status"] == name and orientations[e["actor"]] == group for e in choices)
            for name in choice_counts} for group in
            ("prosocial", "individualistic", "competitive")}
        summary["social_competition"] = {
            "svo_prosociality_mean": sum(s["svo_prosociality"] for s in students) / n,
            "svo_prosociality_by_student": {s["id"]: s["svo_prosociality"] for s in students},
            "svo_orientation_counts": {group: sum(value == group for value in orientations.values())
                                       for group in by_orientation},
            "choice_counts_by_orientation": by_orientation,
            "choice_counts": choice_counts,
            "cooperation_rate": choice_counts["cooperate"] / expected,
            "competition_rate": choice_counts["compete"] / expected,
            "malicious_competition_rate": choice_counts["undermine"] / expected,
            "daily_trajectory": daily_social,
            "elections": [{"day": e["day"], **e["detail"]} for e in results],
            "vote_count": len(votes),
            "supportive_impact_count": sum(e["status"] == "supportive" for e in impacts),
            "harmful_impact_count": sum(e["status"] == "harmful" for e in impacts),
            "psychological_state_means": {key: sum(s[key] for s in students) / n
                                          for key in ("stress", "mood", "belonging",
                                                      "connection", "self_efficacy")},
            "interpretation": (
                "synthetic behavioral propensity and model-internal states; "
                "not a validated SVO or clinical measure"),
        }
    if summary["scenario"] == "school_bullying":
        targets = [student for student in students if student["bullying_target"]]
        incidents = [event for event in events if event["action"] == "bullying_incident"]
        responses = [event for event in events
                     if event["action"] == "bullying_teacher_response"]
        supports = [event for event in events if event["action"] == "bullying_support"]
        if not targets or len(responses) != len(incidents):
            raise ValueError("bullying scenario lacks targets or matched teacher responses")
        target_ids = {student["id"] for student in targets}
        if any(event["actor"] not in target_ids for event in incidents):
            raise ValueError("bullying incident targets an undesignated student")
        observed = {(event["day"], event["detail"]["class_id"], event["actor"])
                    for event in incidents}
        strategy = campus_config.get("bullying_teacher_strategy", "none")
        if any((event["day"], event["detail"]["class_id"],
                event["detail"]["student_id"]) not in observed
               or event["detail"]["strategy"] not in ({"none", strategy} if campus_config.get("specialized_driver") == "llm" else {strategy}) for event in responses):
            raise ValueError("teacher response is not tied to an observed incident")
        if len(supports) != sum(event["detail"]["strategy"] != "none" for event in responses):
            raise ValueError("bullying support count disagrees with intervention strategy")
        states = [event for event in events if event["action"] == "student_state"
                  and event["actor"] in target_ids]
        if len(states) != len(targets) * summary["complete_steps"]:
            raise ValueError("bullying target daily state count disagrees with run")
        trajectories = {student["id"]: [] for student in targets}
        state_fields = ("self_esteem", "safety", "belonging", "stress", "mood")
        if captured_config.bullying_value_study:
            state_fields += VALUE_KEYS
        for event in states:
            trajectories[event["actor"]].append({
                "day": event["day"],
                **{key: event["detail"][key] for key in state_fields},
            })
        for points in trajectories.values():
            points.sort(key=lambda point: point["day"])
            if [point["day"] for point in points] != [day["day"] for day in days]:
                raise ValueError("bullying target trajectory has missing days")
        summary["school_bullying"] = {
            "teacher_strategy": strategy,
            "target_ids": sorted(target_ids),
            "target_count": len(targets),
            "incident_count": len(incidents),
            "incident_type_counts": dict(Counter(
                event["detail"]["incident_type"] for event in incidents)),
            "teacher_response_count": len(responses),
            "intervention_count": len(supports),
            "target_metrics": {key: {
                "initial_mean": sum(student[f"initial_{key}"] for student in targets)
                / len(targets),
                "final_mean": sum(student[key] for student in targets) / len(targets),
                "mean_change": sum(student[key] - student[f"initial_{key}"]
                                   for student in targets) / len(targets),
            } for key in ("self_esteem", "safety", "belonging")},
            "daily_trajectory": [{"day": day["day"],
                                  "incident_count": sum(event["day"] == day["day"]
                                                        for event in incidents),
                                  **{key: day[f"target_mean_{key}"] for key in
                                     ("self_esteem", "safety", "belonging", "stress", "mood")}}
                                 for day in days],
            "target_trajectories": trajectories,
            "interpretation": "uncalibrated synthetic exposure and model-internal psychological needs",
        }
        if captured_config.bullying_value_study:
            summary["school_bullying"]["value_study"] = summarize_bullying_values(
                captured_config.seed, targets, incidents, trajectories)
    if summary["scenario"] == "family_economic_pressure":
        exposures = [event for event in events
                     if event["action"] == "family_pressure_exposure"]
        choices = [event for event in events if event["action"] == "family_social_choice"]
        states = [event for event in events if event["action"] == "student_state"]
        expected = n * summary["complete_steps"]
        for name, records in (("exposure", exposures), ("choice", choices),
                              ("state", states)):
            if len(records) != expected or any(
                    len({event["actor"] for event in records
                         if event["day"] == day["day"]}) != n for day in days):
                raise ValueError(f"family scenario has incomplete daily {name} records")
        if any(event["status"] not in {"connect", "withdraw", "status_compete"}
               for event in choices):
            raise ValueError("family scenario has an invalid social choice")
        choice_counts = {name: sum(event["status"] == name for event in choices)
                         for name in ("connect", "withdraw", "status_compete")}
        daily = []
        for day in days:
            subset = [event for event in choices if event["day"] == day["day"]]
            daily.append({"day": day["day"],
                          "choice_counts": {name: sum(event["status"] == name
                                                      for event in subset)
                                            for name in choice_counts},
                          **{key: day[f"family_mean_{key}"] for key in
                             ("family_pressure", "self_esteem", "social_comparison",
                              "belonging")},
                          "mean_stress": day["mean_stress"]})
        by_student = {student["id"]: [] for student in students}
        for event in states:
            by_student[event["actor"]].append({"day": event["day"],
                **{key: event["detail"][key] for key in
                   ("family_pressure", "self_esteem", "social_comparison",
                    "belonging", "stress")}})
        for points in by_student.values():
            points.sort(key=lambda point: point["day"])
        summary["family_economic_pressure"] = {
            "level": summary["family_pressure_level"],
            "choice_counts": choice_counts,
            "choice_rates": {key: value / expected for key, value in choice_counts.items()},
            "economic_vulnerability_mean": sum(
                student["economic_vulnerability"] for student in students) / n,
            "state_metrics": {
                key: {"initial_mean": (0.0 if key == "family_pressure" else
                                      sum(student[f"initial_{key}"] for student in students) / n),
                      "final_mean": sum(student[key] for student in students) / n,
                      "mean_change": (sum(student[key] for student in students) / n -
                                      (0.0 if key == "family_pressure" else
                                       sum(student[f"initial_{key}"]
                                           for student in students) / n))}
                for key in ("family_pressure", "self_esteem", "social_comparison")},
            "daily_trajectory": daily,
            "student_trajectories": by_student,
            "interpretation": ("synthetic financial strain and model-internal self-esteem "
                               "and comparison; not RSES or INCOM questionnaire scores"),
        }
    if summary["scenario"] == "romantic_rejection":
        eligible = {student["id"]: student for student in students
                    if student["romantic_partner_id"] is not None}
        interests = [event for event in events if event["action"] == "romantic_interest"]
        responses = [event for event in events if event["action"] == "romantic_response"]
        outcomes = [event for event in events if event["action"] == "romantic_outcome"]
        coping = [event for event in events if event["action"] == "romantic_coping"]
        if (len(interests) != len(eligible) or len(responses) != len(eligible)
                or len(outcomes) != len(eligible)
                or {event["actor"] for event in interests} != set(eligible)
                or {event["actor"] for event in outcomes} != set(eligible)):
            raise ValueError("romantic scene requires one matched opportunity per eligible student")
        for interest in interests:
            actor = interest["actor"]
            partner = eligible[actor]["romantic_partner_id"]
            day = interest["day"]
            matched_responses = [event for event in responses
                                 if event["day"] == day and event["actor"] == partner
                                 and event["detail"].get("initiator_id") == actor]
            matched_outcomes = [event for event in outcomes
                                if event["day"] == day and event["actor"] == actor
                                and event["detail"].get("partner_id") == partner]
            if (day != eligible[actor]["romantic_interest_day"]
                    or interest["detail"]["partner_id"] != partner
                    or len(matched_responses) != 1 or len(matched_outcomes) != 1
                    or matched_responses[0]["status"] != matched_outcomes[0]["status"]):
                raise ValueError("romantic interest, response, and outcome disagree")
        if (any(event["status"] not in {"accepted", "rejected"} for event in outcomes)
                or len(coping) != sum(event["status"] == "rejected" for event in outcomes)
                or any(event["status"] not in {"seek_support", "reflect", "withdraw"}
                       for event in coping)
                or any(sum(event["actor"] == outcome["actor"]
                           and event["day"] == outcome["day"]
                           for event in coping) != 1
                       for outcome in outcomes if outcome["status"] == "rejected")):
            raise ValueError("romantic coping must follow an observed rejection")
        states = [event for event in events if event["action"] == "student_state"]
        if len(states) != n * summary["complete_steps"]:
            raise ValueError("romantic scene has incomplete daily student states")
        by_student = {student["id"]: [] for student in students}
        for event in states:
            by_student[event["actor"]].append({"day": event["day"],
                **{key: event["detail"][key] for key in
                   ("self_esteem", "positive_affect", "negative_affect",
                    "rejection_sensitivity", "mood", "stress", "belonging")}})
        for points in by_student.values():
            points.sort(key=lambda point: point["day"])
            if [point["day"] for point in points] != [day["day"] for day in days]:
                raise ValueError("romantic scene has incomplete individual trajectory")
        daily = [{"day": day["day"],
                  "accepted_count": sum(event["day"] == day["day"]
                                        and event["status"] == "accepted" for event in outcomes),
                  "rejected_count": sum(event["day"] == day["day"]
                                        and event["status"] == "rejected" for event in outcomes),
                  **{key: day[f"romantic_mean_{key}"] for key in
                     ("self_esteem", "positive_affect", "negative_affect", "belonging")},
                  "mean_mood": day["mean_mood"], "mean_stress": day["mean_stress"]}
                 for day in days]
        state_metrics = {key: {
            "initial_mean": sum(student[f"initial_{key}"] for student in students) / n,
            "final_mean": sum(student[key] for student in students) / n,
            "mean_change": sum(student[key] - student[f"initial_{key}"]
                               for student in students) / n}
            for key in ("self_esteem", "positive_affect", "negative_affect", "mood")}
        rejected_ids = {event["actor"] for event in outcomes
                        if event["status"] == "rejected"}
        groups = {}
        for label, selected in (("higher", [student for student in students
                                            if student["rejection_sensitivity"] >= 0.5]),
                                ("lower", [student for student in students
                                           if student["rejection_sensitivity"] < 0.5])):
            groups[label] = {"count": len(selected),
                             "rejected_count": sum(student["id"] in rejected_ids
                                                   for student in selected),
                             "mean_self_esteem_change": (
                                 sum(student["self_esteem"] - student["initial_self_esteem"]
                                     for student in selected) / len(selected) if selected else None),
                             "mean_negative_affect_change": (
                                 sum(student["negative_affect"] -
                                     student["initial_negative_affect"]
                                     for student in selected) / len(selected) if selected else None)}
        summary["romantic_rejection"] = {
            "rejection_probability": summary["romantic_rejection_probability"],
            "response_source": "recipient_llm" if campus_config.get("specialized_driver") == "llm" else "seeded_rule",
            "rejection_probability_applied": campus_config.get("specialized_driver", "rule") == "rule",
            "eligible_count": len(eligible),
            "accepted_count": sum(event["status"] == "accepted" for event in outcomes),
            "rejected_count": len(rejected_ids),
            "rejection_rate": len(rejected_ids) / len(eligible) if eligible else None,
            "coping_counts": {name: sum(event["status"] == name for event in coping)
                              for name in ("seek_support", "reflect", "withdraw")},
            "rejection_sensitivity_mean": sum(student["rejection_sensitivity"]
                                              for student in students) / n,
            "sensitivity_groups": groups,
            "state_metrics": state_metrics,
            "daily_trajectory": daily,
            "student_trajectories": by_student,
            "interpretation": ("synthetic consent responses and model-internal affect; "
                               "not RS-Q or PANAS questionnaire scores"),
        }
    if summary["scenario"] == "school_refusal":
        opportunities = [event for event in events
                         if event["action"] == "school_refusal_avoidance"]
        absences = [event for event in events if event["action"] == "course_absence"]
        interventions = [event for event in events
                         if event["action"] == "school_refusal_intervention"]
        peer_offers = [event for event in events
                       if event["action"] == "school_refusal_peer_offer"]
        states = [event for event in events if event["action"] == "student_state"]
        opportunity_keys = {(event["day"], event["actor"]) for event in opportunities}
        expected_keys = {(day["day"], student["id"]) for day in days
                         for student in students
                         if campus_calendar(summary["seed"], day["day"], student["id"], class_size)
                         ["course"]["open"]}
        absence_keys = {(event["day"], event["actor"]) for event in absences}
        if (len(opportunities) != len(opportunity_keys)
                or opportunity_keys != expected_keys
                or not absence_keys <= opportunity_keys
                or len(absences) != len(absence_keys)
                or len(absences) != sum(day["missed_courses_today"] for day in days)
                or len(states) != n * summary["complete_steps"]
                or any(event["status"] not in {"avoided", "available"}
                       for event in opportunities)
                or any((event["day"], event["actor"]) not in absence_keys
                       for event in opportunities if event["status"] == "avoided")):
            raise ValueError("school refusal attendance events are inconsistent")
        if (summary["school_refusal_strategy"] == "none" and interventions
                or summary["school_refusal_strategy"] == "teacher_peer_plan"
                and len(peer_offers) != len(interventions)
                or summary["school_refusal_strategy"] != "teacher_peer_plan" and peer_offers):
            raise ValueError("school refusal intervention events are inconsistent")
        prior_absence_keys = {(event["day"] + 1, event["actor"]) for event in absences}
        if (len({(event["day"], event["actor"]) for event in interventions})
                != len(interventions)
                or any((event["day"], event["detail"]["student_id"])
                       not in prior_absence_keys for event in interventions)
                or any(event["detail"]["strategy"] != summary["school_refusal_strategy"]
                       for event in interventions)):
            raise ValueError("school refusal teacher response lacks an observed absence")
        by_student = {student["id"]: [] for student in students}
        for event in states:
            by_student[event["actor"]].append({"day": event["day"],
                **{key: event["detail"][key] for key in
                   ("school_anxiety", "low_mood", "social_avoidance", "stress",
                    "mood", "missed_course_streak", "school_refusal_avoid_today")}})
        for points in by_student.values():
            points.sort(key=lambda point: point["day"])
            if [point["day"] for point in points] != [day["day"] for day in days]:
                raise ValueError("school refusal has incomplete individual trajectory")
        daily = [{"day": day["day"],
                  "course_opportunities": sum(event["day"] == day["day"]
                                              for event in opportunities),
                  "avoidance_choices": sum(event["day"] == day["day"]
                                           and event["status"] == "avoided"
                                           for event in opportunities),
                  "observed_absences": sum(event["day"] == day["day"] for event in absences),
                  "interventions": sum(event["day"] == day["day"]
                                       for event in interventions),
                  "consecutive_absence_students": sum(
                      event["day"] == day["day"]
                      and event["detail"]["missed_course_streak"] >= 2
                      for event in absences),
                  **{key: day[f"school_refusal_mean_{key}"] for key in
                     ("school_anxiety", "low_mood", "social_avoidance", "stress", "mood")}}
                 for day in days]
        state_metrics = {key: {
            "initial_mean": sum(student[f"initial_{key}"] for student in students) / n,
            "final_mean": sum(student[key] for student in students) / n,
            "mean_change": sum(student[key] - student[f"initial_{key}"]
                               for student in students) / n}
            for key in ("school_anxiety", "low_mood", "social_avoidance", "stress", "mood")}
        avoided_count = sum(event["status"] == "avoided" for event in opportunities)
        summary["school_refusal"] = {
            "strategy": summary["school_refusal_strategy"],
            "choice_source": "role_llm" if campus_config.get("specialized_driver") == "llm" else "seeded_rule",
            "course_opportunities": len(opportunities),
            "avoidance_choices": avoided_count,
            "avoidance_rate": avoided_count / len(opportunities) if opportunities else None,
            "observed_absences": len(absences),
            "absence_rate": len(absences) / len(opportunities) if opportunities else None,
            "repeated_avoidance_students": sum(
                sum(event["actor"] == student["id"] and event["status"] == "avoided"
                    for event in opportunities) >= 2 for student in students),
            "intervention_count": len(interventions),
            "peer_offer_count": len(peer_offers),
            "peer_offer_accepted_count": sum(event["status"] == "accepted"
                                             for event in peer_offers),
            "state_metrics": state_metrics,
            "daily_trajectory": daily,
            "student_trajectories": by_student,
            "interpretation": ("synthetic attendance and model-internal school anxiety, "
                               "low mood, avoidance, and stress; not SRAS-R or DASS-21 scores"),
        }
    if summary["scenario"] == "peer_pressure":
        pressures = [event for event in events if event["action"] == "peer_pressure_exposure"]
        choices = [event for event in events if event["action"] == "peer_pressure_choice"]
        states = [event for event in events if event["action"] == "student_state"]
        expected = n * summary["complete_steps"]
        for label, records in (("exposure", pressures), ("choice", choices),
                               ("state", states)):
            if (len(records) != expected or any(
                    len({event["actor"] for event in records
                         if event["day"] == day["day"]}) != n for day in days)):
                raise ValueError(f"peer pressure scenario has incomplete daily {label}")
        signals = {(event["day"], event["actor"]): event["detail"]["pressure_signal"]
                   for event in pressures}
        allowed = {"conform_risky", "resist", "withdraw", "no_pressure"}
        if any(event["status"] not in allowed or
               event["detail"]["pressure_signal"] != signals[event["day"], event["actor"]]
               or (signals[event["day"], event["actor"]] == 0)
               != (event["status"] == "no_pressure") for event in choices):
            raise ValueError("peer pressure response disagrees with exposure")
        counts = {name: sum(event["status"] == name for event in choices)
                  for name in ("conform_risky", "resist", "withdraw", "no_pressure")}
        daily = [{"day": day["day"],
                  "choice_counts": {name: sum(event["day"] == day["day"]
                                              and event["status"] == name for event in choices)
                                    for name in counts},
                  "exposed_count": sum(event["day"] == day["day"]
                                       and event["detail"]["pressure_signal"] > 0
                                       for event in pressures),
                  **{key: day[f"peer_pressure_mean_{key}"] for key in
                     ("evaluation_fear", "self_esteem", "stress", "mood")}}
                 for day in days]
        by_student = {student["id"]: [] for student in students}
        for event in states:
            by_student[event["actor"]].append({"day": event["day"],
                **{key: event["detail"][key] for key in
                   ("evaluation_fear", "self_esteem", "stress", "mood",
                    "social_avoidance")}})
        for points in by_student.values():
            points.sort(key=lambda point: point["day"])
            if [point["day"] for point in points] != [day["day"] for day in days]:
                raise ValueError("peer pressure has incomplete individual trajectory")
        state_metrics = {key: {
            "initial_mean": sum(student[f"initial_{key}"] for student in students) / n,
            "final_mean": sum(student[key] for student in students) / n,
            "mean_change": sum(student[key] - student[f"initial_{key}"]
                               for student in students) / n}
            for key in ("evaluation_fear", "self_esteem", "stress", "mood")}
        exposed_count = sum(event["detail"]["pressure_signal"] > 0
                            for event in pressures)
        summary["peer_pressure"] = {
            "level": summary["peer_pressure_level"],
            "exposed_count": exposed_count,
            "choice_counts": counts,
            "choice_rates": {name: count / expected for name, count in counts.items()},
            "conformity_among_exposed": (
                counts["conform_risky"] / exposed_count if exposed_count else None),
            "state_metrics": state_metrics,
            "daily_trajectory": daily,
            "student_trajectories": by_student,
            "interpretation": ("synthetic peer-norm responses and model-internal "
                               "evaluation fear and self-esteem; not BFNE or RSES scores"),
        }
    if summary["scenario"] == "rumor_spread":
        exposures = [event for event in events if event["action"] == "rumor_exposure"]
        responses = [event for event in events if event["action"] == "rumor_response"]
        states = [event for event in events if event["action"] == "student_state"]
        expected = n * summary["complete_steps"]
        for label, records in (("exposure", exposures), ("response", responses),
                               ("state", states)):
            if (len(records) != expected or any(
                    len({event["actor"] for event in records
                         if event["day"] == day["day"]}) != n for day in days)):
                raise ValueError(f"rumor scenario has incomplete daily {label}")
        seen = {(event["day"], event["actor"]): event["status"] == "seen"
                for event in exposures}
        if any(event["status"] not in {"share", "correct", "ignore", "none"}
               or (event["status"] != "none") != seen[event["day"], event["actor"]]
               for event in responses):
            raise ValueError("rumor response disagrees with exposure")
        targets = {event["detail"]["target_id"] for event in exposures
                   if event["detail"]["target_id"] is not None}
        target_students = [student for student in students if student["id"] in targets]
        def state_metrics(rows):
            return {key: {
                "initial_mean": sum(student[f"initial_{key}"] for student in rows) / len(rows),
                "final_mean": sum(student[key] for student in rows) / len(rows),
                "mean_change": sum(student[key] - student[f"initial_{key}"]
                                   for student in rows) / len(rows)}
                for key in ("loneliness", "stress", "self_esteem", "trust", "belonging")}
        first_seen = {}
        for event in exposures:
            if event["status"] == "seen":
                first_seen.setdefault(event["actor"], event["day"])
        daily = [{"day": day["day"],
                  "exposed_count": sum(event["day"] == day["day"] and
                                       event["status"] == "seen" for event in exposures),
                  "new_reach": sum(first == day["day"] for first in first_seen.values()),
                  **{f"{name}_count": sum(event["day"] == day["day"] and
                                          event["status"] == name for event in responses)
                     for name in ("share", "correct", "ignore")},
                  **{key: day[f"rumor_mean_{key}"] for key in
                     ("loneliness", "stress", "self_esteem", "trust")},
                  **{f"target_{key}": (
                      sum(event["detail"][key] for event in states
                          if event["day"] == day["day"] and event["actor"] in targets)
                      / len(target_students))
                     for key in ("loneliness", "stress", "self_esteem", "trust")}}
                 for day in days]
        by_student = {student["id"]: [] for student in students}
        for event in states:
            by_student[event["actor"]].append({"day": event["day"],
                **{key: event["detail"][key] for key in
                   ("loneliness", "stress", "self_esteem", "trust", "belonging")}})
        for points in by_student.values():
            points.sort(key=lambda point: point["day"])
            if [point["day"] for point in points] != [day["day"] for day in days]:
                raise ValueError("rumor scenario has incomplete individual trajectory")
        counts = {name: sum(event["status"] == name for event in responses)
                  for name in ("share", "correct", "ignore")}
        response_total = sum(counts.values())
        transmissions = [event for event in exposures if event["status"] == "seen"
                         and event["detail"]["source_peer_id"] != event["actor"]]
        relationship_change = sum(
            effect["after"] - effect["before"] for event in transmissions
            if (effect := event["detail"].get("relationship_effect")) is not None)
        summary["rumor_spread"] = {
            "level": summary["rumor_spread_level"],
            "target_count": len(target_students),
            "target_ids": sorted(targets),
            "exposure_count": sum(event["status"] == "seen" for event in exposures),
            "unique_reach": len(first_seen),
            "unique_reach_rate": len(first_seen) / n,
            "transmission_count": len(transmissions),
            "relationship_strength_change": relationship_change,
            "transmission_examples": [{"day": event["day"],
                "source": event["detail"]["source_peer_id"],
                "receiver": event["actor"]} for event in transmissions[:40]],
            "response_counts": counts,
            "response_rates_among_exposed": {
                name: count / response_total if response_total else None
                for name, count in counts.items()},
            "state_metrics": state_metrics(students),
            "target_metrics": state_metrics(target_students) if target_students else None,
            "daily_trajectory": daily,
            "student_trajectories": by_student,
            "interpretation": ("anonymous synthetic rumor and model-internal loneliness "
                               "and perceived stress; not UCLA-8 or PSS-10 scores"),
        }
    summary["network"]["initial_network_source"] = "recorded_initialization" if initial_network else "unavailable"
    summary["requested_rate"] = summary["requested_count"] / n
    if all("initial_stress" in s and "mood" in s for s in students):
        changes = [s["stress"] - s["initial_stress"] for s in students]
        moods = [s["mood"] for s in students]
        summary["stress_change_distribution"] = {"min": min(changes),
            "mean": sum(changes) / n, "max": max(changes)}
        summary["mood_distribution"] = {"min": min(moods),
            "mean": sum(moods) / n, "max": max(moods)}
    follow_ups = [e for e in events if e["action"] == "staff_follow_up"
                  and e["status"] == "completed"]
    summary["follow_up_total"] = len(follow_ups)
    if len(follow_ups) != sum(d.get("follow_ups_today", 0) for d in days):
        raise ValueError("follow-up events and daily usage disagree")
    shifts = [e for e in events if e["action"] == "staff_shift"
              and e["status"] == "completed"]
    if shifts:
        summary["staff_shift_count"] = len(shifts)
        summary["available_slots_total"] = sum(d["available_slots"] for d in days)
        if any(d["served_today"] + d.get("follow_ups_today", 0) > d["available_slots"] for d in days):
            raise ValueError("staff usage exceeds staff slots")
    if captured_config.scenario == "transfer_integration":
        transfer = transfer_integration.summarize(events, summary["complete_steps"])
        if transfer is not None:
            summary["transfer_integration_strategy"] = captured_config.transfer_integration_strategy
            summary["transfer_integration"] = transfer
        if captured_config.transfer_longitudinal:
            summary["transfer_longitudinal"] = transfer_longitudinal.summarize(
                events, summary["complete_steps"], students, planned_end=captured_config.end)
    if captured_config.scenario == "intergroup_bias":
        bias = intergroup_bias.summarize(events, summary["complete_steps"])
        if bias is not None:
            summary["intergroup_bias_strategy"] = captured_config.intergroup_bias_strategy
            summary["intergroup_bias"] = bias
    if captured_config.scenario == "discipline":
        classroom = discipline.summarize(events, summary["complete_steps"])
        if classroom is not None:
            summary["discipline_strategy"] = captured_config.discipline_strategy
            summary["discipline"] = classroom
    if captured_config.scenario == "academic_integrity":
        integrity = academic_integrity.summarize(events, summary["complete_steps"])
        if integrity is not None:
            summary["academic_integrity_strategy"] = captured_config.academic_integrity_strategy
            summary["academic_integrity"] = integrity
    summary["support_process"] = build_support_process(summary, events, days)
    if captured_config.support_reminder is not None and summary["complete_steps"] >= REMINDER_DAY:
        by_day = defaultdict(list)
        for event in events:
            by_day[event["day"]].append(event)
        summary[REMINDER_AXIS] = captured_config.support_reminder
        summary["support_reminder_outcomes"] = measure_reminders(
            by_day, summary["complete_steps"], captured_config.support_reminder,
            captured_config.seed, captured_config.support_reminder_limit)
    summary["supported_rate"] = summary["supported_count"] / n
    summary["low_connection_7d_rate"] = summary["low_connection_7d_count"] / n
    if summary["served_total"] != len(waits) or summary["supported_count"] != len({
            e["actor"] for e in events if e["action"] == "accept_support" and e["status"] == "completed"}):
        raise ValueError("support events and student states disagree")
    if any(not 0 <= s["stress"] <= 1 for s in students):
        raise ValueError("stress outside model range")
    with Observation(run_dir) as observation:
        gm_records = observation.reader.read(lambda view: read_gm_records(view, summary["complete_steps"]))
    summary["game_master"] = summarize_gm_records(Config.parse(campus_config), gm_records, summary["complete_steps"])
    delivered = [event for event in events if event["action"] == "gm_observation"]
    expected = [(record["day"], actor, {k: v for k, v in event.items() if k != "recipients"})
                for record in gm_records for event in record["events"] for actor in event["recipients"]]
    if [(event["day"], event["actor"], event["detail"]) for event in delivered] != expected:
        raise ValueError("GM recipient event delivery differs from accepted situations")
    summary["network_calls_total"] = summary["network_calls"] + summary["game_master"]["network_calls"]
    return summary, days, events


def _read_initial_state(run_dir):
    with Observation(run_dir) as observation:
        def facts(view):
            if not view.query("SELECT 1 FROM sqlite_master WHERE type='table' "
                              "AND name='campus_initial_state'"):
                return None
            rows = view.query("SELECT body FROM campus_initial_state WHERE id='campus'")
            return json.loads(rows[0][0]) if rows else None
        return observation.reader.read(facts)


def export(run_dir):
    summary, days, events = summarize(run_dir)
    output = Path(run_dir)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (output / "daily_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(days[0]))
        writer.writeheader()
        writer.writerows(days)
    with (output / "events.jsonl").open("w", encoding="utf-8") as stream:
        for event in events:
            stream.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
    with (output / "interactions.jsonl").open("w", encoding="utf-8") as stream:
        for record in interaction_records(events):
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    _, _, _, students, _ = _read(run_dir)
    profiles = trajectory_profiles(events, students, summary["complete_steps"])
    with (output / "trajectory_profiles.jsonl").open("w", encoding="utf-8") as stream:
        for row in profiles["by_student"].values():
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    assessment = trajectory_assessment(events, students, summary["complete_steps"])
    (output / "trajectory-assessment.json").write_text(
        json.dumps(assessment, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    initial = _read_initial_state(output)
    if initial is not None:
        (output / "initial_state.json").write_text(
            json.dumps(initial, ensure_ascii=False) + "\n", encoding="utf-8")
    replay = read_replay(output, use_saved=False)
    (output / "replay.json").write_text(
        json.dumps(replay, ensure_ascii=False) + "\n", encoding="utf-8")
    with Observation(output) as observation:
        committed_day = observation.status()["complete"]["step"]
        if committed_day < summary["complete_steps"]:
            raise ValueError("role snapshot export exceeds completed simulation days")
        snapshots = observation.reader.read(
            lambda view: read_snapshot_rows(view, summary["complete_steps"]))
        gm_records = observation.reader.read(lambda view: read_gm_records(view, summary["complete_steps"]))
    export_snapshot_rows(output, snapshots, summary["complete_steps"])
    export_gm_records(output, gm_records)
    manifest = json.loads((output / "runner.json").read_text(encoding="utf-8"))
    save_protocol(output, manifest["contract"]["configuration"]["plugins"]["campus"])
    return summary


def trajectory_report(run_dir):
    """Write JSON and a dependency-free HTML trajectory review artifact."""
    output = Path(run_dir)
    status, _, events, students, _ = _read(output)
    complete_step = status["complete"]["step"]
    assessment = trajectory_assessment(events, students, complete_step)
    (output / "trajectory-assessment.json").write_text(
        json.dumps(assessment, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    payload = json.dumps(assessment, ensure_ascii=False).replace("</", "<\\/")
    html = """<!doctype html><meta charset="utf-8"><title>CampusSimulation trajectory report</title>
<style>body{font:15px system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#172337}section{background:#f6f8fb;border-radius:10px;padding:1rem;margin:1rem 0}table{border-collapse:collapse;width:100%}td,th{padding:.4rem;border-bottom:1px solid #dce2eb;text-align:left}canvas{width:100%;border:1px solid #dce2eb}</style>
<h1>行为轨迹评估</h1><p>该报告描述模拟行为，不是现实或临床孤立诊断。</p>
<section><h2>每日行动分布</h2><canvas id="daily" width="1000" height="300"></canvas></section>
<section><h2>轨迹类型</h2><pre id="types"></pre><h2>孤立状态</h2><pre id="isolation"></pre></section>
<section><h2>学生轨迹</h2><table><thead><tr><th>学生</th><th>类型</th><th>孤立状态</th><th>行动日</th><th>行动路径</th></tr></thead><tbody id="students"></tbody></table></section>
<script id="data" type="application/json">""" + payload + """</script>
<script>const report=JSON.parse(document.getElementById('data').textContent);const esc=s=>String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
types.textContent=JSON.stringify(report.trajectory_type_counts,null,2);isolation.textContent=JSON.stringify(report.isolation_status_counts,null,2);
for(const [id,row] of Object.entries(report.students)){students.insertAdjacentHTML('beforeend',`<tr><td>${esc(id)}</td><td>${esc(row.trajectory_type)}</td><td>${esc(row.isolation_status)}</td><td>${row.action_days}</td><td>${esc(row.action_path.map(x=>x.day+(x.period ? '/'+x.period : '')+':'+x.action+(x.status==='rejected' ? '['+x.status+(x.reason ? ':'+x.reason : '')+']' : '')).join(' → '))}</td></tr>`)}
const c=document.getElementById('daily').getContext('2d'), rows=report.daily_action_counts, names=report.action_names, max=Math.max(1,...rows.map(r=>names.reduce((n,a)=>n+r[a],0))); c.font='12px system-ui'; rows.forEach((r,i)=>{let x=35+i*(930/Math.max(1,rows.length)), y=270; for(const a of names){let h=r[a]/max*220;c.fillStyle={attend:'#4c78a8',rest:'#f2a541',peer:'#59a14f',request:'#e15759',accept_support:'#b279a2'}[a]||'#999';c.fillRect(x,y-h,18,h);y-=h} c.fillStyle='#172337';c.fillText(r.day,x,290)});</script>
"""
    (output / "trajectory-report.html").write_text(html, encoding="utf-8")
    return {"assessment": str(output / "trajectory-assessment.json"),
            "html": str(output / "trajectory-report.html"),
            "students": len(assessment["students"])}


def verify_resume(original, resumed):
    left, left_days, left_events = summarize(original)
    right, right_days, right_events = summarize(resumed)
    if left["complete_steps"] != right["complete_steps"]:
        raise ValueError("step counts differ")
    if left_days != right_days or left_events != right_events:
        raise ValueError("authoritative daily facts or events differ")
    ignored = {"run_id", "scenario_git"}
    if {k: v for k, v in left.items() if k not in ignored} != {k: v for k, v in right.items() if k not in ignored}:
        raise ValueError("aggregate results differ")
    return {"equivalent": True, "steps": left["complete_steps"]}
