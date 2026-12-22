"""Longitudinal newcomer outcomes from completed campus events."""

from collections import defaultdict
from statistics import fmean

AXIS = "transfer_longitudinal"
WELCOME_CONDITIONS = ("orientation", "peer_mentor")
DAY_WELCOME_END = 14
DAY_PROJECT_END = 21
MIN_DAYS = 28
PRESSURE_INCREMENT = 0.08
EXPOSURE_GROUPS = ("direct", "via_peer", "unreached")
METRICS = {
    "newcomer_final_mean_belonging": "新生／转专业学生末日平均归属感",
    "newcomer_final_mean_stress": "新生／转专业学生末日平均压力",
    "non_newcomer_final_mean_belonging": "其他学生末日平均归属感",
    "non_newcomer_final_mean_stress": "其他学生末日平均压力",
    "cross_class_contacts": "累计完成跨班交流次数",
    "final_active_cross_class_ties": "末日活跃的跨班稳定联结数",
}


def phase(day):
    if day <= DAY_WELCOME_END:
        return "welcome"
    if day <= DAY_PROJECT_END:
        return "cross_class_project"
    return "academic_pressure"


def _averages(states, members):
    means = {"n_students": len(members)}
    for metric in ("stress", "belonging"):
        values = [states.get(actor, {}).get(metric) for actor in sorted(members)]
        means[f"mean_{metric}"] = (fmean(values) if values and all(
            type(value) in (int, float) and 0 <= value <= 1 for value in values) else None)
    return means


def _stages(trajectory, planned_end):
    stages = []
    for start, end in ((1, DAY_WELCOME_END), (DAY_WELCOME_END + 1, DAY_PROJECT_END),
                       (DAY_PROJECT_END + 1, planned_end)):
        observed = trajectory[start - 1:end]
        latest = observed[-1] if observed else {}
        stages.append({"key": phase(start), "start_day": start, "end_day": end,
                       "complete": len(trajectory) >= end,
                       "cross_class_contacts": sum(row["cross_class_contacts"] for row in observed) if observed else None,
                       **{key: latest.get(key) for key in (
                           "active_cross_class_ties", "mean_stress", "mean_belonging", "groups")}})
    return stages


def summarize(events, complete_steps, students, *, planned_end=None):
    """Freeze exposure groups at day 14 and track uninterrupted stable ties."""
    if planned_end is None:
        planned_end = max(MIN_DAYS, complete_steps)
    classes = {student["id"]: student["class_id"] for student in students}
    roster = set(classes)
    by_day = defaultdict(list)
    for index, event in enumerate(events):
        if (event["status"] == "completed" and event["actor"] in roster
                and 1 <= event["day"] <= complete_steps):
            by_day[event["day"]].append((event.get("ordinal", index), index, event))

    direct, via_peer, newcomers = set(), set(), set()
    active_cross_class, retained = set(), set()
    retained_at = {}
    trajectory = []
    groups = None
    states = {}
    for day in range(1, complete_steps + 1):
        states = {}
        cross_class_contacts = 0
        for _, _, event in sorted(by_day[day]):
            action, actor, details = event["action"], event["actor"], event["detail"]
            if action == "student_state":
                if actor in states:
                    raise ValueError(f"duplicate longitudinal student state for day {day}: {actor}")
                states[actor] = details
                continue
            if action == "transfer_arrival" and day == 1:
                newcomers.add(actor)
            if action not in {"peer", "transfer_exchange", "relationship_formed", "relationship_estranged"}:
                continue
            partner = details.get("partner")
            if partner == actor or partner not in roster:
                continue
            pair = tuple(sorted((actor, partner)))
            cross_class = classes[actor] != classes[partner]
            if action in {"peer", "transfer_exchange"}:
                cross_class_contacts += cross_class
                if day <= DAY_WELCOME_END:
                    if action == "transfer_exchange" and details.get("strategy") == "peer_mentor":
                        direct.update(pair)
                    elif direct.intersection(pair):
                        via_peer.update(set(pair) - direct)
            elif cross_class:
                if action == "relationship_formed":
                    active_cross_class.add(pair)
                else:
                    active_cross_class.discard(pair)
                    retained.discard(pair)
        if day == DAY_WELCOME_END:
            groups = {"direct": direct, "via_peer": via_peer - direct,
                      "unreached": roster - direct - via_peer}
            retained = active_cross_class.copy()
        if day >= DAY_WELCOME_END:
            retained_at[day] = len(retained)
        trajectory.append({"day": day, "stage": phase(day), "cross_class_contacts": cross_class_contacts,
                           "active_cross_class_ties": len(active_cross_class),
                           **_averages(states, roster),
                           "groups": {key: _averages(states, groups[key]) for key in EXPOSURE_GROUPS}
                           if groups is not None else None})

    baseline = retained_at.get(DAY_WELCOME_END)
    day21 = retained_at.get(DAY_PROJECT_END)
    final = retained_at.get(complete_steps)
    return {"complete_steps": complete_steps, "planned_end": planned_end,
            "classification_day": DAY_WELCOME_END, "academic_pressure_increment": PRESSURE_INCREMENT,
            "stages": _stages(trajectory, planned_end), "daily_trajectory": trajectory,
            "exposure_groups": [{"key": key, "student_ids": sorted(groups[key]),
                                 "n_students": len(groups[key])} for key in EXPOSURE_GROUPS]
            if groups is not None else None,
            "tie_retention": {"day14_ties": baseline, "day21_retained": day21, "final_retained": final,
                              "day21_rate": day21 / baseline if day21 is not None and baseline else None,
                              "final_rate": final / baseline if final is not None and baseline else None},
            "metrics": {
                **{f"{label}_final_{key}": value for label, members in (
                    ("newcomer", newcomers), ("non_newcomer", roster - newcomers))
                   for key, value in _averages(states, members).items() if key.startswith("mean_")},
                "cross_class_contacts": sum(row["cross_class_contacts"] for row in trajectory),
                "final_active_cross_class_ties": len(active_cross_class) if trajectory else None,
            }}
