"""Synthetic school avoidance feedback and nonclinical attendance support."""

from .domain import clamp, unit


def update_state(student, *, prior_absence, intervention, peer_accepted):
    """Update model states before the day's attendance choice."""
    anxiety = student["school_anxiety"]
    student["school_anxiety"] = clamp(
        anxiety + 0.03 * (1 - student["belonging"]) + 0.025 * prior_absence
        + 0.01 * min(student["missed_course_streak"], 4)
        - 0.025 - (0.09 if intervention else 0)
        - (0.035 if peer_accepted else 0))
    student["low_mood"] = clamp(
        student["low_mood"] + 0.045 * student["school_anxiety"]
        + 0.016 * prior_absence - 0.02 - (0.035 if intervention else 0))
    student["social_avoidance"] = clamp(
        student["social_avoidance"] + 0.015 * student["school_anxiety"]
        - (0.025 if intervention else 0) - (0.025 if peer_accepted else 0))
    if intervention:
        student["stress"] = clamp(student["stress"] - 0.025)
        student["mood"] = clamp(student["mood"] + 0.02)
    if peer_accepted:
        student["connection"] = clamp(student["connection"] + 0.04)
        student["belonging"] = clamp(student["belonging"] + 0.03)


def avoidance_probability(student):
    """A model propensity, not an SRAS-R score or diagnostic probability."""
    return clamp(0.08 + 0.5 * student["school_anxiety"]
                 + 0.2 * student["social_avoidance"]
                 + 0.12 * min(student["missed_course_streak"], 3)
                 - 0.2 * student["belonging"]
                 - 0.15 * student["academic_engagement"])


def avoids_class(seed, day, student):
    return unit(seed, "school_refusal_avoid", day, student["id"]) < avoidance_probability(
        student)


def accepts_peer_offer(seed, day, teacher_id, student_id):
    return unit(seed, "school_refusal_peer_offer", day, teacher_id, student_id) < 0.6
