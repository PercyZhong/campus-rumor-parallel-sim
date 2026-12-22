"""Synthetic peer-harm exposure and bounded teacher responses."""

from statistics import fmean

from .domain import clamp, unit

STRATEGIES = ("none", "private_check_in", "classroom_norms", "safety_plan")
INCIDENT_TYPES = ("verbal_harassment", "social_exclusion")
VALUE_VERSION = "bullying-individual-values-v1"
VALUE_KEYS = ("self_worth", "sense_of_respect")
VALUE_INCIDENT_LOSS = {
    "verbal_harassment": {"self_worth": 0.075, "sense_of_respect": 0.050},
    "social_exclusion": {"self_worth": 0.040, "sense_of_respect": 0.080},
}


def initial_values(seed, actor):
    """Initialize the two internal dimensions on separate deterministic streams."""
    return {key: round(0.33 + 0.47 * unit(seed, VALUE_VERSION, key, actor), 6)
            for key in VALUE_KEYS}


def aggressor_for_class(group):
    """Pick a stable synthetic peer distinct from the designated target."""
    if len(group) < 2:
        return None
    return group[1]["id"] if len(group) >= 3 else group[0]["id"]


def incident_occurs(seed, day, target):
    multiplier = (target["bullying_prevention_multiplier"]
                  if day <= target["bullying_protection_until"] else 1.0)
    return unit(seed, "bullying_incident", day, target["id"]) < 0.58 * multiplier


def incident_type(seed, day, target_id):
    return INCIDENT_TYPES[int(unit(seed, "bullying_type", day, target_id) * 2)]


def _apply(state, deltas):
    before = {key: state[key] for key in deltas}
    for key, delta in deltas.items():
        state[key] = round(clamp(state[key] + delta), 6)
    return {"before": before, "after": {key: state[key] for key in deltas}}


def value_dimensions(state):
    return {key: state[key] for key in VALUE_KEYS}


def _value_deltas(state, kind):
    # A lower current value increases susceptibility, with bounded settlement.
    return {key: -loss * (1.35 - 0.7 * state[key])
            for key, loss in VALUE_INCIDENT_LOSS[kind].items()}


def apply_incident(state, kind=None):
    deltas = {"self_esteem": -0.055, "safety": -0.07,
              "belonging": -0.045, "stress": 0.04, "mood": -0.025}
    if "self_worth" in state:
        deltas.update(_value_deltas(state, kind))
    return _apply(state, deltas)


def summarize_values(seed, students, incidents, trajectories):
    """Verify the stored exposure and state chain before pairing with questionnaires."""
    targets = {}
    for student in students:
        actor = student["id"]
        initial = initial_values(seed, actor)
        current = initial.copy()
        exposures = [event for event in incidents if event["actor"] == actor]
        by_day = {event["day"]: event for event in exposures}
        if len(by_day) != len(exposures):
            raise ValueError("value study requires one recorded exposure per target and day")
        for point in trajectories[actor]:
            event = by_day.get(point["day"])
            if event is not None:
                detail = event["detail"]
                expected_effect = _apply(current, _value_deltas(current, detail["incident_type"]))
                effect = detail["psychological_effect"]
                if any(value_dimensions(effect[phase]) != expected
                       for phase, expected in expected_effect.items()):
                    raise ValueError("bullying exposure disagrees with the value update rule")
            if value_dimensions(point) != current:
                raise ValueError("settled value trajectory disagrees with observed exposure")
        if value_dimensions(student) != current:
            raise ValueError("final bullying values disagree with the last committed day")
        changes = {key: round((current[key] - initial[key]) * 10, 6) for key in VALUE_KEYS}
        targets[actor] = {"initial": initial, "final": current, "incident_days": sorted(by_day),
                          "delta_dimensions_0_10": changes,
                          "delta_value_0_10": round(fmean(changes.values()), 6),
                          "legacy_delta_self_esteem_0_10": round(
                              (student["self_esteem"] - student["initial_self_esteem"]) * 10, 6)}
    return {"protocol": VALUE_VERSION, "state_scale": [0, 1], "analysis_scale": [0, 10],
            "targets": targets}


def apply_teacher_response(state, strategy, day):
    """Apply a rule-defined hypothetical response, never a clinical treatment."""
    effects = {
        "private_check_in": {"self_esteem": 0.025, "safety": 0.018,
                             "belonging": 0.018, "stress": -0.008},
        "classroom_norms": {"self_esteem": 0.018, "safety": 0.03,
                            "belonging": 0.026, "stress": -0.012},
        "safety_plan": {"self_esteem": 0.035, "safety": 0.055,
                        "belonging": 0.025, "stress": -0.02},
    }
    if strategy == "none":
        return None
    change = _apply(state, effects[strategy])
    if strategy in {"classroom_norms", "safety_plan"}:
        state["bullying_protection_until"] = day + 3
        state["bullying_prevention_multiplier"] = (
            0.55 if strategy == "classroom_norms" else 0.25)
    return change
