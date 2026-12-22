"""Controlled classroom discipline vignette and event-derived follow-up metrics."""

import json
from collections import Counter, defaultdict
from statistics import fmean

from .domain import clamp, mechanism_parameters, unit

WARNING_OPPORTUNITIES = 3


def assign_index_cases(students, seed):
    classes = defaultdict(list)
    for student in students:
        classes[student["class_id"]].append(student)
    for members in classes.values():
        student = min(members, key=lambda row: unit(seed, "discipline_case", row["id"]))
        student["teacher_trust"] = 0.35 + 0.40 * unit(seed, "discipline_initial_trust", student["id"])
        student["discipline"] = {"repair_plan_day": None, "repair_habits": 0.0, "warning_remaining": 0}


def _teacher(student):
    return "t" + student["class_id"].removeprefix("class-")


def _incident(campus, writer, student, day, period):
    actor, teacher = student["id"], _teacher(student)
    strategy = campus.config.discipline_strategy
    state = student["discipline"]
    detail = {"teacher_id": teacher, "student_id": actor, "period": period, "strategy": strategy,
              "incident_type": "interrupt_turn", "index_incident": day == 1}
    campus.event(writer, day, actor, "discipline_incident", "observed", detail=detail)
    if strategy == "written_warning":
        state["warning_remaining"] = WARNING_OPPORTUNITIES
        loss = mechanism_parameters(campus.config)["discipline_warning_trust_loss"]
        student["teacher_trust"] = clamp(student["teacher_trust"] * (1 - loss))
        campus.event(writer, day, teacher, "discipline_warning", "issued",
                     detail={**detail, "warning_remaining": WARNING_OPPORTUNITIES})
    elif strategy == "restorative_plan":
        campus.event(writer, day, teacher, "discipline_meeting", "offered", detail=detail)
        probability = clamp(0.36 + 0.28 * student["willingness"] + 0.24 * student["teacher_trust"]
                            - 0.16 * student["social_avoidance"])
        accepted = unit(campus.config.seed, "discipline_plan_response", day, actor) < probability
        if accepted:
            state["repair_plan_day"] = day
            gain = mechanism_parameters(campus.config)["discipline_restorative_trust_gain"]
            trust = student["teacher_trust"]
            student["teacher_trust"] = clamp(trust + gain * (1 - trust))
        campus.event(writer, day, actor, "discipline_repair_plan",
                     "accepted" if accepted else "declined",
                     detail={**detail, "plan": "respect_turns_and_review"})
    else:
        campus.event(writer, day, teacher, "discipline_record", "recorded", detail=detail)


def _classroom_followup(campus, writer, student, day, period):
    actor, teacher = student["id"], _teacher(student)
    state = student["discipline"]
    trust = student["teacher_trust"]
    warning = state["warning_remaining"]
    probability = clamp(0.24 + 0.30 * student["stress"] + 0.12 * student["social_avoidance"]
                        - 0.19 * trust - 0.12 * state["repair_habits"] - 0.15 * bool(warning))
    repeats = unit(campus.config.seed, "discipline_conduct", day, actor) < probability
    detail = {"teacher_id": teacher, "student_id": actor, "period": period,
              "warning_remaining": warning, "incident_probability": probability}
    campus.event(writer, day, actor, "discipline_conduct",
                 "interrupted_turn" if repeats else "respected_turns", detail=detail)
    if warning:
        state["warning_remaining"] -= 1
    if not repeats:
        student["teacher_trust"] = clamp(trust + 0.012 * (1 - trust))
    if (plan_day := state["repair_plan_day"]) is not None:
        if not repeats:
            state["repair_habits"] = clamp(state["repair_habits"] + 0.5)
        campus.event(writer, day, teacher, "discipline_plan_review",
                     "not_met" if repeats else "completed", detail={**detail, "plan_day": plan_day})
        state["repair_plan_day"] = None
    if repeats:
        _incident(campus, writer, student, day, period)


def run_round(campus, day):
    """Use the scripted day-one incident and subsequent observed classroom attendance."""
    def write(writer):
        if writer.query("SELECT 1 FROM campus_events WHERE day=? AND action IN "
                        "('discipline_enrollment','discipline_conduct') LIMIT 1", (day,)):
            return {}
        period = "evening" if campus.config.periods_per_day == 3 else "day"
        students = [json.loads(body) for body, in writer.iter_query(
            "SELECT body FROM campus_students ORDER BY id")]
        present = {actor for actor, in writer.iter_query(
            "SELECT DISTINCT actor FROM campus_events WHERE day=? AND action='attend' AND status='completed'",
            (day,))}
        observed = 0
        for student in students:
            actor = student["id"]
            if "discipline" not in student or (day > 1 and actor not in present):
                continue
            if day == 1:
                campus.event(writer, day, actor, "discipline_enrollment", "completed",
                             detail={"teacher_id": _teacher(student), "teacher_trust": student["teacher_trust"],
                                     "period": period})
                _incident(campus, writer, student, day, period)
            else:
                _classroom_followup(campus, writer, student, day, period)
            observed += 1
            writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                           (json.dumps(student, sort_keys=True, separators=(",", ":"), allow_nan=False), actor))
        return {"discipline_observations": observed}

    return campus.store.transaction(write)


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(events, end):
    enrolled = {row["actor"]: row["detail"]["teacher_trust"] for row in events
                if row["day"] == 1 and row["action"] == "discipline_enrollment"
                and row["status"] == "completed"}
    if not enrolled or end < 1:
        return None
    days = defaultdict(list)
    for event in events:
        if 1 <= event["day"] <= end:
            days[event["day"]].append(event)
    trajectory = []
    followed, repeated = set(), set()
    totals = Counter()
    for day in range(1, end + 1):
        counts = Counter()
        states = {}
        present, absent = set(), set()
        for row in days[day]:
            action, actor, status, detail = (row[key] for key in ("action", "actor", "status", "detail"))
            if action.startswith("discipline_"):
                counts[action, status] += 1
            if actor not in enrolled:
                continue
            if action == "student_state" and status == "completed" and "teacher_trust" in detail:
                states[actor] = detail["teacher_trust"]
            if day == 1:
                continue
            if action == "attend" and status == "completed":
                present.add(actor)
            elif action == "course_absence" and status == "completed":
                absent.add(actor)
            elif action == "discipline_conduct" and status in {"respected_turns", "interrupted_turn"}:
                followed.add(actor)
                if status == "interrupted_turn":
                    repeated.add(actor)
        counts["followup_attendances"] = len(present)
        counts["followup_scheduled_classes"] = len(present | absent)
        totals.update(counts)
        trajectory.append({
            "day": day, "followed_students": len(followed), "repeated_students": len(repeated),
            "cumulative_reoffense_rate": _rate(len(repeated), len(followed)),
            "followup_incidents_today": counts["discipline_conduct", "interrupted_turn"],
            "followup_attendances_today": len(present),
            "cumulative_attendance_rate": _rate(totals["followup_attendances"],
                                                totals["followup_scheduled_classes"]),
            "mean_teacher_trust": fmean(states.values()) if len(states) == len(enrolled) else None,
        })
    repeats = totals["discipline_conduct", "interrupted_turn"]
    opportunities = repeats + totals["discipline_conduct", "respected_turns"]
    initial_trust = fmean(enrolled.values())
    final_trust = trajectory[-1]["mean_teacher_trust"]
    completed = totals["discipline_plan_review", "completed"]
    reviewed = completed + totals["discipline_plan_review", "not_met"]
    return {
        "index_students": sorted(enrolled), "index_incidents": len(enrolled),
        "followed_students": len(followed), "unobserved_students": len(enrolled) - len(followed),
        "repeated_students": len(repeated), "reoffense_rate": _rate(len(repeated), len(followed)),
        "followup_incidents": repeats, "conduct_opportunities": opportunities,
        "incidents_per_attended_class": _rate(repeats, opportunities),
        "observed_class_attendances": totals["followup_attendances"],
        "scheduled_classes": totals["followup_scheduled_classes"],
        "followup_attendance_rate": trajectory[-1]["cumulative_attendance_rate"],
        "initial_teacher_trust": initial_trust, "final_teacher_trust": final_trust,
        "teacher_trust_change": final_trust - initial_trust if final_trust is not None else None,
        "meetings_offered": totals["discipline_meeting", "offered"],
        "repair_plans_accepted": totals["discipline_repair_plan", "accepted"],
        "repair_plans_reviewed": reviewed, "repair_plans_completed": completed,
        "written_warnings": totals["discipline_warning", "issued"],
        "daily_trajectory": trajectory,
    }
