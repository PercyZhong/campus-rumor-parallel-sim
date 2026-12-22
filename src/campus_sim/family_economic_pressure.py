"""Synthetic family financial strain and social choices, without survey scores."""

from .domain import clamp, unit

CHOICES = ("connect", "withdraw", "status_compete")


def apply_exposure(seed, day, student, level):
    """Update exposure before daily decisions using a policy-independent draw."""
    shock = unit(seed, "family_pressure_shock", day, student["id"])
    previous = student["family_pressure"]
    target = level * (0.65 * student["economic_vulnerability"] + 0.35 * shock)
    pressure = clamp(0.4 * previous + 0.6 * target)
    before = {key: student[key] for key in
              ("family_pressure", "stress", "self_esteem", "social_comparison")}
    student["family_pressure"] = pressure
    student["stress"] = clamp(student["stress"] + 0.025 * pressure)
    student["self_esteem"] = clamp(student["self_esteem"] - 0.015 * pressure)
    student["social_comparison"] = clamp(student["social_comparison"] +
                                         0.018 * pressure)
    return {"before": before, "after": {key: student[key] for key in before},
            "shock": round(shock, 6)}


def social_decision(seed, day, student):
    """Choose one daily behavior using state and a matched random draw."""
    pressure = student["family_pressure"]
    comparison = student["social_comparison"]
    stress = student["stress"]
    connect = clamp(0.55 + 0.15 * student["self_esteem"] - 0.28 * pressure
                    - 0.1 * comparison - 0.08 * stress)
    compete = min(1 - connect, clamp(0.12 + 0.12 * pressure +
                                     0.15 * comparison + 0.05 * stress))
    draw = unit(seed, "family_social_choice", day, student["id"])
    if draw < connect:
        return "connect"
    if draw < connect + compete:
        return "status_compete"
    return "withdraw"


def apply_social_decision(student, choice):
    """Apply bounded, explicitly assumed effects of the selected behavior."""
    changes = {
        "connect": {"self_esteem": 0.008, "social_comparison": -0.01,
                    "belonging": 0.014, "stress": -0.008},
        "withdraw": {"self_esteem": -0.008, "social_comparison": 0.006,
                     "belonging": -0.014, "stress": 0.012},
        "status_compete": {"self_esteem": -0.006, "social_comparison": 0.018,
                           "belonging": -0.004, "stress": 0.01},
    }[choice]
    before = {key: student[key] for key in changes}
    for key, change in changes.items():
        student[key] = clamp(student[key] + change)
    return {"before": before, "after": {key: student[key] for key in changes}}
