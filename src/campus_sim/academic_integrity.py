"""Seeded assessment choices and outcomes of academic integrity education."""

import json
from collections import Counter, defaultdict
from statistics import fmean

from .domain import clamp, mechanism_parameters, unit

ASSESSMENT_DAYS = (1, 5, 9, 13)
LESSON_DAY = 3
CHOICES = ("independent", "authorized_help", "unauthorized_help", "withdraw")
FACTORS = ("pressure", "readiness", "peer_tolerance", "rule_clarity", "integrity_commitment", "help_familiarity")
STRATA = ("pressure", "readiness", "peer_tolerance")


def initialize_student(student, seed):
    actor = student["id"]
    student["academic_integrity"] = {
        "rule_clarity": 0.25 + 0.50 * unit(seed, "integrity_initial_rules", actor),
        "integrity_commitment": 0.35 + 0.45 * unit(seed, "integrity_initial_commitment", actor),
        "help_familiarity": 0.15 + 0.45 * unit(seed, "integrity_initial_help", actor),
        "practice_preparation": 0.0,
    }


def factors_for(student, seed, day):
    state = student["academic_integrity"]
    difficulty = 0.38 + 0.5 * unit(seed, "integrity_assessment_difficulty", day)
    return {
        "difficulty": difficulty,
        "pressure": clamp(0.70 * student["stress"] + 0.30 * difficulty),
        "readiness": clamp(0.42 * student["academic_engagement"] + 0.48 * student["self_efficacy"]
                           + 0.16 - 0.25 * difficulty + state["practice_preparation"]),
        "peer_tolerance": unit(seed, "integrity_peer_signal", day, student["class_id"]),
        **{key: state[key] for key in ("rule_clarity", "integrity_commitment", "help_familiarity")},
    }


def choose_action(factors, seed, day, actor):
    """Return a finite choice and the scores that produced it."""
    pressure, readiness, peer, clarity, commitment, help_path = (factors[key] for key in FACTORS)
    scores = {
        "independent": 0.30 + 0.95 * readiness - 0.42 * pressure,
        "authorized_help": 0.02 + 0.50 * help_path + 0.40 * (1 - readiness) - 0.22 * pressure,
        "unauthorized_help": (0.12 + 0.65 * pressure + 0.58 * (1 - readiness) + 0.44 * peer
                              - 0.78 * clarity - 0.42 * commitment),
        "withdraw": -0.24 + 0.75 * pressure + 0.42 * (1 - readiness) - 0.40 * help_path,
    }
    # Match action-specific noise across policies for the same student and date.
    utilities = {choice: value + 0.7 * (unit(seed, "integrity_choice", day, actor, choice) - 0.5)
                 for choice, value in scores.items()}
    return max(utilities, key=utilities.__getitem__), utilities


def _teacher(student):
    return "t" + student["class_id"].removeprefix("class-")


def _lesson(campus, writer, day, student, detail):
    actor = student["id"]
    seed = campus.config.seed
    strategy = campus.config.academic_integrity_strategy
    state = student["academic_integrity"]
    probability = clamp(0.54 + 0.31 * student["academic_engagement"] - 0.18 * student["stress"])
    completed = unit(seed, "integrity_lesson_completion", day, actor) < probability
    campus.event(writer, day, actor, "integrity_lesson",
                 "completed" if completed else "declined", detail=detail)
    if not completed:
        return
    if strategy != "rules_only":
        effect = mechanism_parameters(campus.config)["integrity_education_effect_scale"]
        state["rule_clarity"] += 0.28 * effect * (1 - state["rule_clarity"])
        state["help_familiarity"] += 0.20 * effect * (1 - state["help_familiarity"])
    if strategy == "education_practice":
        practiced = unit(seed, "integrity_practice_completion", day, actor) < (
            0.46 + 0.37 * student["academic_engagement"])
        campus.event(writer, day, actor, "integrity_practice",
                     "completed" if practiced else "not_completed", detail=detail)
        if practiced:
            state["practice_preparation"] = 0.12
            state["help_familiarity"] += 0.30 * (1 - state["help_familiarity"])
    writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                   (json.dumps(student, sort_keys=True, separators=(",", ":"), allow_nan=False), actor))


def run_round(campus, day):
    if day not in ASSESSMENT_DAYS and day != LESSON_DAY:
        return {}

    def write(writer):
        if writer.query("SELECT 1 FROM campus_events WHERE day=? AND action IN "
                        "('integrity_choice','integrity_session') LIMIT 1", (day,)):
            return {}
        students = [json.loads(body) for body, in writer.iter_query(
            "SELECT body FROM campus_students ORDER BY id")]
        period = "evening" if campus.config.periods_per_day == 3 else "day"
        if day == LESSON_DAY:
            detail = {"strategy": campus.config.academic_integrity_strategy, "period": period, "minutes": 15}
            for teacher in sorted({_teacher(student) for student in students}):
                campus.event(writer, day, teacher, "integrity_session", "offered", detail=detail)
            for student in students:
                _lesson(campus, writer, day, student, {**detail, "teacher_id": _teacher(student)})
            return {"integrity_lesson_opportunities": len(students)}
        for student in students:
            actor = student["id"]
            factors = factors_for(student, campus.config.seed, day)
            choice, utilities = choose_action(factors, campus.config.seed, day, actor)
            campus.event(writer, day, actor, "integrity_choice", choice,
                         detail={"period": period, "phase": "pre_intervention" if day < LESSON_DAY else "post_intervention",
                                 "teacher_id": _teacher(student), "factors": factors, "choice_scores": utilities})
        return {"integrity_assessment_opportunities": len(students)}

    return campus.store.transaction(write)


def _rates(counts):
    offered = counts.total()
    submitted = offered - counts["withdraw"]
    cheats = counts["unauthorized_help"]
    return {"opportunities": offered, "submissions": submitted, "cheating": cheats,
            "choice_counts": {choice: counts[choice] for choice in CHOICES},
            "cheating_rate": cheats / offered if offered else None,
            "cheating_among_submissions_rate": cheats / submitted if submitted else None,
            "submission_rate": submitted / offered if offered else None,
            "authorized_help_rate": counts["authorized_help"] / offered if offered else None}


def summarize(events, end):
    """Keep all offered assessments in the principal denominator, including withdrawals."""
    records = defaultdict(list)
    totals = Counter()
    strata = {factor: {"lower": Counter(), "higher": Counter()} for factor in STRATA}
    for row in events:
        day, action, status = (row[key] for key in ("day", "action", "status"))
        if not 1 <= day <= end or not action.startswith("integrity_"):
            continue
        totals[action, status] += 1
        if action == "integrity_choice" and status in CHOICES:
            records[day].append(row)
            if day > LESSON_DAY:
                for factor in STRATA:
                    band = "higher" if row["detail"]["factors"][factor] >= 0.5 else "lower"
                    strata[factor][band][status] += 1
    if not records:
        return None
    cumulative = Counter()
    baseline = _rates(Counter(row["status"] for row in records[ASSESSMENT_DAYS[0]]))
    snapshots = []
    for day in range(1, end + 1):
        rows = records[day]
        counts = Counter(row["status"] for row in rows)
        if day > LESSON_DAY:
            cumulative.update(counts)
        snapshots.append({"day": day, **_rates(counts),
                          "cumulative_post_cheating_rate": _rates(cumulative)["cheating_rate"],
                          "mean_rule_clarity": (fmean(row["detail"]["factors"]["rule_clarity"] for row in rows)
                                                if rows else None)})
    post = _rates(cumulative)
    first, last = baseline["cheating_rate"], post["cheating_rate"]
    assessed = [row for row in snapshots if row["opportunities"]]
    finished = totals["integrity_lesson", "completed"]
    declined = totals["integrity_lesson", "declined"]
    return {
        "baseline": baseline, "post": post,
        "post_cheating_rate": last,
        "cheating_rate_change": last - first if first is not None and last is not None else None,
        "post_submission_rate": post["submission_rate"],
        "post_cheating_among_submissions_rate": post["cheating_among_submissions_rate"],
        "post_authorized_help_rate": post["authorized_help_rate"],
        "lesson_completed": finished, "lesson_opportunities": finished + declined,
        "practice_completed": totals["integrity_practice", "completed"],
        "practice_opportunities": totals["integrity_practice", "completed"] + totals["integrity_practice", "not_completed"],
        "baseline_rule_clarity": snapshots[0]["mean_rule_clarity"],
        "last_assessed_rule_clarity": assessed[-1]["mean_rule_clarity"],
        "last_assessed_day": assessed[-1]["day"],
        "post_choice_by_factor": {factor: {band: _rates(counts) for band, counts in bands.items()}
                                  for factor, bands in strata.items()},
        "daily_trajectory": snapshots,
    }
