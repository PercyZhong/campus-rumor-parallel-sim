"""Intergroup contact experiment with matched probes and synthetic team labels."""

import json
from collections import Counter, defaultdict
from statistics import fmean

from .domain import clamp, mechanism_parameters, unit, update_long_term_memory
from .network import record_peer_contact

ACTIVITY_DAYS = (2, 4, 6, 8)
TEAMS = ("A", "B")


def assign_teams(students, seed):
    ordered = sorted(students, key=lambda row: unit(seed, "intergroup_team", row["id"]))
    for index, student in enumerate(ordered):
        student["intergroup_team"] = TEAMS[index % 2]
        student["intergroup_experience"] = {"same": 0.0, "cross": 0.0}


def _pair_design(students, seed):
    groups = {team: [row["id"] for row in students if row["intergroup_team"] == team]
              for team in TEAMS}
    size = 2 * (min(map(len, groups.values())) // 2)
    left, right = [sorted(groups[team], key=lambda sid: unit(seed, "intergroup_activity", sid))[:size]
                   for team in TEAMS]
    same = list(zip(left[::2], left[1::2])) + list(zip(right[::2], right[1::2]))
    cross = list(zip(left, right))
    reserved = defaultdict(set)
    for a, b in same + cross:
        reserved[a].add(b)
        reserved[b].add(a)
    return groups, same, cross, reserved


def _accept(student, seed, relation, draw):
    willingness = 0.38 + 0.45 * student["willingness"] - 0.25 * student["social_avoidance"]
    bias = 0.10 + 0.23 * unit(seed, "intergroup_initial_preference", student["id"])
    observed = student["intergroup_experience"][relation]
    experience = 0.30 * observed / (observed + 2)
    return draw < clamp(willingness + experience - (bias if relation == "cross" else 0))


def _activity(campus, writer, day, pair, students, detail):
    seed = campus.config.seed
    left, right = pair
    relation = detail["group_relation"]
    campus.event(writer, day, left, "intergroup_invitation", "offered",
                 detail={**detail, "partner": right})
    accepted = []
    for actor, partner in ((left, right), (right, left)):
        draw = unit(seed, "intergroup_activity_response", day, actor)
        accepts = _accept(students[actor], seed, relation, draw)
        accepted.append(accepts)
        campus.event(writer, day, actor, "intergroup_response", "accepted" if accepts else "declined",
                     detail={**detail, "partner": partner})
    if not all(accepted):
        return
    campus.event(writer, day, left, "intergroup_contact", "completed",
                 detail={**detail, "partner": right})
    task_complete = False
    if detail["strategy"] == "cross_group_cooperation":
        contributions = []
        for actor, partner in ((left, right), (right, left)):
            state = students[actor]
            draw = unit(seed, "intergroup_contribution", day, actor)
            contributes = draw < 0.45 + 0.40 * state["svo_prosociality"]
            contributions.append(contributes)
            campus.event(writer, day, actor, "intergroup_contribution",
                         "contributed" if contributes else "passed", detail={**detail, "partner": partner})
        task_complete = all(contributions)
        campus.event(writer, day, left, "intergroup_joint_task",
                     "completed" if task_complete else "incomplete", detail={**detail, "partner": right})
    _apply_contact(campus, writer, day, pair, students, relation, task_complete)


def _apply_contact(campus, writer, day, pair, students, relation, task_complete):
    left, right = pair
    edge = tuple(sorted(pair))
    row = writer.query("SELECT last_day FROM campus_relationships WHERE a=? AND b=?", edge)
    new_contact_today = not row or row[0][0] != day
    if new_contact_today:
        result = record_peer_contact(campus.config, writer, day, left, right,
                                     emit=campus.event, basis="intergroup_activity")
        writer.execute("INSERT OR IGNORE INTO campus_edges VALUES(?,?)", edge)
        discount = 1 / result["contacts"]**0.5
        gain = mechanism_parameters(campus.config)["peer_connection_gain"] * discount
    for actor, partner in ((left, right), (right, left)):
        state = students[actor]
        state["intergroup_experience"][relation] += 1.5 if task_complete else 1.0
        if new_contact_today:
            state["connection"] = clamp(state["connection"] + gain * (1 - state["connection"]))
            state["belonging"] = clamp(state["belonging"] + 0.025 * discount * (1 - state["belonging"]))
        update_long_term_memory(state, {"day": day, "action": "intergroup_contact", "partner": partner})
        writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                       (json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False), actor))


def run_round(campus, day):
    """Offer equal-capacity activities, then measure choices with other peers."""
    strategy = campus.config.intergroup_bias_strategy
    seed = campus.config.seed

    def write(writer):
        if writer.query("SELECT 1 FROM campus_events WHERE day=? AND action='intergroup_probe' LIMIT 1",
                        (day,)):
            return {}
        rows = [json.loads(body) for body, in writer.iter_query("SELECT body FROM campus_students ORDER BY id")]
        students = {row["id"]: row for row in rows}
        groups, same_pairs, cross_pairs, reserved = _pair_design(rows, seed)
        period = "evening" if campus.config.periods_per_day == 3 else "day"
        if day == 1:
            for actor, student in students.items():
                campus.event(writer, day, actor, "intergroup_membership", "completed",
                             detail={"team": student["intergroup_team"], "period": period})
        if day in ACTIVITY_DAYS:
            same = strategy == "same_group_contact"
            detail = {"strategy": strategy, "group_relation": "same" if same else "cross", "period": period}
            for pair in same_pairs if same else cross_pairs:
                _activity(campus, writer, day, pair, students, detail)
        for actor, student in students.items():
            team = student["intergroup_team"]
            other = "B" if team == "A" else "A"
            same_peer, cross_peer = [
                min((sid for sid in groups[group] if sid != actor and sid not in reserved[actor]),
                    key=lambda sid: unit(seed, "intergroup_probe_peer", day, actor, sid))
                for group in (team, other)]
            draw = unit(seed, "intergroup_probe_response", day, actor)
            campus.event(writer, day, actor, "intergroup_probe", "observed",
                         detail={"team": team, "same_peer": same_peer, "cross_peer": cross_peer,
                                 "accept_same": _accept(student, seed, "same", draw),
                                 "accept_cross": _accept(student, seed, "cross", draw),
                                 "period": period})
        return {"intergroup_probes": len(students)}

    return campus.store.transaction(write)


def summarize(events, end):
    roster = {row["actor"]: row["detail"]["team"] for row in events
              if row["action"] == "intergroup_membership" and row["status"] == "completed" and row["day"] == 1}
    if not roster or end < 1:
        return None
    team_sizes = Counter(roster.values())
    days = defaultdict(list)
    for position, row in enumerate(events):
        if 1 <= row["day"] <= end:
            days[row["day"]].append((row.get("ordinal", position), position, row))
    active = set()
    totals = Counter()
    trajectory = []
    for day in range(1, end + 1):
        probes = {}
        belonging = defaultdict(dict)
        counts = Counter()
        for _, _, row in sorted(days[day]):
            actor, action, status, detail = (row[key] for key in ("actor", "action", "status", "detail"))
            if action == "intergroup_probe" and status == "observed" and actor in roster:
                probes[actor] = detail
            if action == "student_state" and actor in roster and "belonging" in detail:
                belonging[roster[actor]][actor] = detail["belonging"]
            if action in {"relationship_formed", "relationship_estranged"} and status == "completed":
                partner = detail["partner"]
                if actor in roster and partner in roster and roster[actor] != roster[partner]:
                    pair = tuple(sorted((actor, partner)))
                    if action == "relationship_formed":
                        active.add(pair)
                    else:
                        active.discard(pair)
            if action.startswith("intergroup_"):
                counts[action, status] += 1
        n = len(probes)
        same_count = sum(row["accept_same"] for row in probes.values())
        cross_count = sum(row["accept_cross"] for row in probes.values())
        exclusion = sum(row["accept_same"] and not row["accept_cross"] for row in probes.values())
        stable_members = {member for pair in active for member in pair}
        means = {team: fmean(belonging[team].values())
                 if team_sizes[team] and len(belonging[team]) == team_sizes[team] else None
                 for team in TEAMS}
        trajectory.append({
            "day": day, "measured_students": n, "accepted_same": same_count, "accepted_cross": cross_count,
            "selectively_excluded": exclusion, "same_group_acceptance_rate": same_count / n if n else None,
            "cross_group_acceptance_rate": cross_count / n if n else None,
            "acceptance_gap": (same_count - cross_count) / n if n else None,
            "selective_exclusion_rate": exclusion / n if n else None,
            "cross_group_active_tie_count": len(active),
            "cross_group_active_tie_rate": len(stable_members) / len(roster),
            "mean_belonging_by_team": means,
            "scheduled_pairs": counts["intergroup_invitation", "offered"],
            "completed_contacts": counts["intergroup_contact", "completed"],
            "joint_tasks_completed": counts["intergroup_joint_task", "completed"],
        })
        totals.update(counts)
    first, last = trajectory[0], trajectory[-1]
    pair_count = totals["intergroup_invitation", "offered"]
    task_count = totals["intergroup_joint_task", "completed"] + totals["intergroup_joint_task", "incomplete"]
    result = {
        "team_sizes": dict(team_sizes), "daily_trajectory": trajectory,
        "acceptance_gap_change": (
            last["acceptance_gap"] - first["acceptance_gap"]
            if first["acceptance_gap"] is not None and last["acceptance_gap"] is not None else None),
        "final_acceptance_gap": last["acceptance_gap"],
        "final_cross_group_acceptance_rate": last["cross_group_acceptance_rate"],
        "final_selective_exclusion_rate": last["selective_exclusion_rate"],
        "final_cross_group_active_tie_rate": last["cross_group_active_tie_rate"],
        "final_mean_belonging_by_team": last["mean_belonging_by_team"],
        "scheduled_pairs": pair_count, "completed_contacts": totals["intergroup_contact", "completed"],
        "declined_responses": totals["intergroup_response", "declined"],
        "joint_tasks_attempted": task_count, "joint_tasks_completed": totals["intergroup_joint_task", "completed"],
    }
    result["contact_completion_rate"] = result["completed_contacts"] / pair_count if pair_count else None
    return result
