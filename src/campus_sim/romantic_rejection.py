"""Synthetic interest, consent response, affect, and rejection coping."""

from .domain import clamp, unit

COPING_ACTIONS = ("seek_support", "reflect", "withdraw")


def response(seed, actor, partner, rejection_probability):
    """Match each pair's response draw across comparison conditions."""
    draw = unit(seed, "romantic_response", actor, partner)
    return "rejected" if draw < rejection_probability else "accepted"


def recover_affect(student):
    """Partially return model affect and esteem toward initial state each day."""
    for key, fraction in (("positive_affect", 0.08), ("negative_affect", 0.12),
                          ("self_esteem", 0.04)):
        student[key] = clamp(student[key] + fraction *
                             (student[f"initial_{key}"] - student[key]))


def apply_outcome(student, result):
    before = {key: student[key] for key in
              ("self_esteem", "positive_affect", "negative_affect", "mood", "stress")}
    if result == "rejected":
        impact = 0.04 + 0.08 * student["rejection_sensitivity"]
        changes = {"self_esteem": -0.5 * impact,
                   "positive_affect": -0.6 * impact,
                   "negative_affect": impact, "mood": -0.7 * impact,
                   "stress": 0.35 * impact}
    elif result == "accepted":
        changes = {"self_esteem": 0.012, "positive_affect": 0.025,
                   "negative_affect": -0.008, "mood": 0.02, "stress": -0.005}
    else:
        raise ValueError("unknown romantic response")
    for key, change in changes.items():
        student[key] = clamp(student[key] + change)
    return {"before": before, "after": {key: student[key] for key in before}}


def coping_decision(seed, day, student):
    sensitivity = student["rejection_sensitivity"]
    seek = clamp(0.3 + 0.25 * student["connection"] - 0.16 * sensitivity)
    withdraw = clamp(0.12 + 0.3 * sensitivity + 0.2 * student["negative_affect"]
                     - 0.08 * student["connection"])
    draw = unit(seed, "romantic_coping", day, student["id"])
    if draw < seek:
        return "seek_support"
    if draw < seek + min(withdraw, 1 - seek):
        return "withdraw"
    return "reflect"


def apply_coping(student, choice):
    """Seeking support is an intention; no unobserved support is credited."""
    changes = {
        "seek_support": {"help_seeking_belief": 0.01},
        "reflect": {"negative_affect": -0.016, "positive_affect": 0.008,
                    "self_esteem": 0.008, "stress": -0.006},
        "withdraw": {"negative_affect": 0.01, "positive_affect": -0.006,
                     "self_esteem": -0.008, "belonging": -0.012},
    }[choice]
    before = {key: student[key] for key in changes}
    for key, change in changes.items():
        student[key] = clamp(student[key] + change)
    return {"before": before, "after": {key: student[key] for key in changes}}
