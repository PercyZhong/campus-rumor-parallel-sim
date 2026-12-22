"""Seeded newcomer activities and outcome measures based on completed contacts."""

import json
from collections import Counter, defaultdict
from statistics import fmean

from .domain import clamp, mechanism_parameters, unit, update_long_term_memory
from .network import record_peer_contact
from .transfer_longitudinal import DAY_WELCOME_END

ACTIVITY_DAYS = (1, 3, 5)
EVALUATION_DAY = 14


def assign_newcomers(students, seed):
    candidates = defaultdict(list)
    for student in students:
        if not student["class_committee"]:
            candidates[student["class_id"]].append(student)
    for members in candidates.values():
        newcomer = min(members, key=lambda row: unit(seed, "transfer_newcomer", row["id"]))
        newcomer["transfer_newcomer"] = True


def _pairs(students, seed, strategy):
    classes = defaultdict(list)
    for student in students:
        classes[student["class_id"]].append(student)
    groups = sorted(classes)
    for index, group in enumerate(groups):
        peer_group = groups[(index + 1) % len(groups)] if strategy == "cross_class_project" else group
        newcomer = next((row for row in classes[group] if row.get("transfer_newcomer")), None)
        if newcomer:
            peer = min((row for row in classes[peer_group] if not row.get("transfer_newcomer")),
                       key=lambda row: unit(seed, "transfer_partner", newcomer["id"], row["id"]))
            yield newcomer, peer


def _exchange(campus, writer, day, newcomer, peer, detail):
    target, partner = newcomer["id"], peer["id"]
    pair = tuple(sorted((target, partner)))
    recent = writer.query("SELECT last_day FROM campus_relationships WHERE a=? AND b=?", pair)
    if recent and recent[0][0] == day:
        campus.event(writer, day, target, "transfer_exchange", "skipped",
                     "already_contacted_today", detail)
        return
    campus.event(writer, day, target, "transfer_exchange", "completed", detail=detail)
    relationship = record_peer_contact(campus.config, writer, day, target, partner,
                                       emit=campus.event, basis="newcomer_exchange")
    writer.execute("INSERT OR IGNORE INTO campus_edges VALUES(?,?)", pair)
    discount = 1 / relationship["contacts"]**0.5
    gain = mechanism_parameters(campus.config)["peer_connection_gain"] * discount
    for student, other in ((newcomer, partner), (peer, target)):
        student["connection"] = clamp(student["connection"] + gain * (1 - student["connection"]))
        student["belonging"] = clamp(student["belonging"] +
                                     0.025 * discount * (1 - student["belonging"]))
        update_long_term_memory(student, {"day": day, "action": "transfer_exchange", "partner": other})
        writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                       (json.dumps(student, sort_keys=True, separators=(",", ":"), allow_nan=False),
                        student["id"]))


def run_round(campus, day):
    """Offer the scheduled activities and record both participants' responses."""
    strategy = campus.config.transfer_integration_strategy
    activity_day = day
    if campus.config.transfer_longitudinal and day > DAY_WELCOME_END:
        activity_day = day - DAY_WELCOME_END
        strategy = "cross_class_project"
    if activity_day not in ACTIVITY_DAYS or (day != 1 and strategy == "orientation"):
        return {}

    def write(writer):
        if writer.query("SELECT 1 FROM campus_events WHERE day=? AND action IN "
                        "('transfer_arrival','transfer_invitation') LIMIT 1", (day,)):
            return {}
        students = [json.loads(body) for body, in writer.iter_query(
            "SELECT body FROM campus_students ORDER BY id")]
        period = "evening" if campus.config.periods_per_day == 3 else "day"
        if day == 1:
            for student in students:
                if student.get("transfer_newcomer"):
                    detail = {"class_id": student["class_id"], "period": period}
                    campus.event(writer, day, student["id"], "transfer_arrival", "completed", detail=detail)
                    campus.event(writer, day, student["id"], "transfer_orientation", "completed", detail=detail)
        if strategy == "orientation":
            return {}
        invites = 0
        for newcomer, peer in _pairs(students, campus.config.seed, strategy):
            target, partner = newcomer["id"], peer["id"]
            detail = {"strategy": strategy, "target_id": target, "partner": partner, "period": period}
            campus.event(writer, day, target, "transfer_invitation", "offered", detail=detail)
            invites += 1
            responses = []
            for role, student, other in (("newcomer", newcomer, partner), ("peer", peer, target)):
                probability = clamp(0.55 + 0.40 * student["willingness"]
                                    - 0.25 * student["social_avoidance"])
                accepted = unit(campus.config.seed, "transfer_response", day, target, role) < probability
                responses.append(accepted)
                campus.event(writer, day, student["id"], "transfer_response",
                             "accepted" if accepted else "declined",
                             detail={**detail, "partner": other, "participant_role": role})
            if all(responses):
                _exchange(campus, writer, day, newcomer, peer, detail)
        return {"transfer_invitations": invites}

    return campus.store.transaction(write)


def summarize(events, end):
    """Compute first and active contacts from relationship transitions in event order."""
    targets = sorted({row["actor"] for row in events if row["action"] == "transfer_arrival"
                      and row["day"] == 1 and row["status"] == "completed"})
    if not targets:
        return None
    first = {}
    active = {target: set() for target in targets}
    by_day = defaultdict(list)
    for position, event in enumerate(events):
        if 1 <= event["day"] <= end:
            by_day[event["day"]].append((event.get("ordinal", position), position, event))
    counts = Counter()
    trajectory = []
    for day in range(1, end + 1):
        belonging = {}
        for _, _, row in sorted(by_day[day]):
            action, status, actor, detail = row["action"], row["status"], row["actor"], row["detail"]
            if action in {"relationship_formed", "relationship_estranged"} and status == "completed":
                partner = detail["partner"]
                for receiver, peer in ((actor, partner), (partner, actor)):
                    if receiver in active:
                        if action == "relationship_formed":
                            first.setdefault(receiver, day)
                            active[receiver].add(peer)
                        else:
                            active[receiver].discard(peer)
            if actor in active and status == "completed":
                if action in {"attend", "course_absence"}:
                    counts[action] += 1
                elif action == "student_state" and "belonging" in detail:
                    belonging[actor] = detail["belonging"]
            if action.startswith("transfer_"):
                counts[action, status] += 1
        trajectory.append({"day": day, "stable_contact_rate": len(first) / len(targets),
                           "active_contact_rate": sum(bool(peers) for peers in active.values()) / len(targets),
                           "mean_belonging": fmean(belonging.values()) if len(belonging) == len(targets) else None})
    course_opportunities = counts["attend"] + counts["course_absence"]
    return {
        "targets": targets, "target_count": len(targets),
        "evaluation_day": EVALUATION_DAY,
        "stable_contact_rate_day14": (trajectory[EVALUATION_DAY - 1]["stable_contact_rate"]
                                      if end >= EVALUATION_DAY else None),
        "final_stable_contact_rate": trajectory[-1]["stable_contact_rate"] if trajectory else None,
        "final_active_contact_rate": trajectory[-1]["active_contact_rate"] if trajectory else None,
        "final_mean_belonging": trajectory[-1]["mean_belonging"] if trajectory else None,
        "first_stable_contact_day": {target: first.get(target) for target in targets},
        "mean_first_stable_contact_day": fmean(first.values()) if first else None,
        "first_contact_count": len(first),
        "course_attendances": counts["attend"],
        "course_opportunities": course_opportunities,
        "course_participation_rate": counts["attend"] / course_opportunities if course_opportunities else None,
        "invitations": counts["transfer_invitation", "offered"],
        "accepted_responses": counts["transfer_response", "accepted"],
        "declined_responses": counts["transfer_response", "declined"],
        "completed_exchanges": counts["transfer_exchange", "completed"],
        "same_day_duplicates": counts["transfer_exchange", "skipped"],
        "daily_trajectory": trajectory,
    }
