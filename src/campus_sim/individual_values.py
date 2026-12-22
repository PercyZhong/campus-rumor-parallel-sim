"""Psychological Need System for the individual-value bullying experiment."""

from statistics import fmean

from .domain import unit

NEEDS = {
    "safety": ("psychological_safety", "emotional_safety"),
    "social_belonging": ("group_acceptance", "support_system", "sense_of_superiority"),
    "self_esteem": ("self_worth", "sense_of_respect"),
    "meaning_and_growth": ("sense_of_meaning", "sense_of_control", "passion_and_motivation"),
    "psychological_health": ("emotional_stability", "emotional_wellbeing", "psychological_resilience"),
}
TRAITS = {
    "psychological_safety": "timid",
    "emotional_safety": "emotionally sensitive",
    "group_acceptance": "sociable",
    "support_system": "dependent",
    "sense_of_superiority": "competitive",
    "self_worth": "reputation-conscious",
    "sense_of_respect": "ego-driven",
    "sense_of_meaning": "spiritual",
    "sense_of_control": "possessive",
    "passion_and_motivation": "passionate",
    "emotional_stability": "emotionally stable",
    "emotional_wellbeing": "hedonistic",
    "psychological_resilience": "resilient",
}
DEGREES = ("slightly", "moderately", "quite", "extremely")
DIMENSIONS = tuple(dimension for group in NEEDS.values() for dimension in group)


def initialize(seed):
    degrees = {name: int(unit(seed, "individual-expected", name) * 4) for name in DIMENSIONS}
    return {
        "current": {name: round(unit(seed, "individual-current", name) * 10, 4)
                    for name in DIMENSIONS},
        "expected": {name: 7.5 + 0.5 * degree for name, degree in degrees.items()},
        "traits": {name: f"{DEGREES[degree]} {TRAITS[name]}" for name, degree in degrees.items()},
    }


def qualitative_state(current, expected, traits):
    """Express satisfaction and positive deficits in language for the planner."""
    state = {}
    for name, value in current.items():
        gap = max(0, expected[name] - value)
        level = ("very low" if value < 2 else "low" if value < 4 else
                 "moderate" if value < 6 else "high" if value < 8 else "very high")
        urgency = ("met" if gap == 0 else "slight shortfall" if gap <= 2 else
                   "clear shortfall" if gap <= 5 else "large shortfall")
        state[name] = {"satisfaction": level, "gap": urgency, "trait": traits[name]}
    return state


def bounded_update(current, changes):
    return {name: round(min(10, max(0, value + changes[name])), 4)
            for name, value in current.items()}


def category_means(values):
    return {name: fmean(values[dimension] for dimension in dimensions)
            for name, dimensions in NEEDS.items() if all(dimension in values for dimension in dimensions)}
