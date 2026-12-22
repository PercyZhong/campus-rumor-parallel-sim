"""Synthetic peer norm pressure and bounded choices around optional study time."""

from .domain import clamp, unit

CHOICES = ("conform_risky", "resist", "withdraw", "no_pressure")


def pressure_signal(seed, day, student_id, level):
    """Use the same exogenous draw for each matched pressure-level comparison."""
    return round(level * (0.45 + 0.55 * unit(seed, "peer_pressure_signal", day,
                                             student_id)), 6)


def choose_response(seed, day, student, signal):
    if signal == 0:
        return "no_pressure"
    fear = student["evaluation_fear"]
    esteem = student["self_esteem"]
    conform = clamp(signal * (0.28 + 0.42 * fear + 0.18 * (1 - esteem)))
    withdraw = min(1 - conform, clamp(0.08 + 0.25 * fear - 0.12 * esteem))
    draw = unit(seed, "peer_pressure_choice", day, student["id"])
    if draw < conform:
        return "conform_risky"
    if draw < conform + withdraw:
        return "withdraw"
    return "resist"


def apply_response(student, choice, signal):
    """Effects are assumed model rules, not measured psychological responses."""
    changes = {
        "conform_risky": {"evaluation_fear": 0.012 * signal,
                          "self_esteem": -0.018 * signal,
                          "stress": 0.03 * signal, "mood": -0.012 * signal,
                          "academic_engagement": -0.02 * signal},
        "resist": {"evaluation_fear": -0.008 * signal,
                   "self_esteem": 0.012 * signal, "stress": 0.004 * signal},
        "withdraw": {"evaluation_fear": 0.01 * signal,
                     "self_esteem": -0.008 * signal,
                     "social_avoidance": 0.018 * signal,
                     "stress": 0.012 * signal},
        "no_pressure": {},
    }[choice]
    before = {key: student[key] for key in changes}
    for key, change in changes.items():
        student[key] = clamp(student[key] + change)
    return {"before": before, "after": {key: student[key] for key in changes}}
