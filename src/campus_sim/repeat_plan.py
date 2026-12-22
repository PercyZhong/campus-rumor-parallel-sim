"""Bounded repetition metadata kept outside simulation configuration and population seeds."""

import copy

MAX_REPETITIONS = 5
MAX_RUNS = 200


def repetition_count(plan):
    count = plan.get("repetitions", 1)
    if type(count) is not int or not 1 <= count <= MAX_REPETITIONS:
        raise ValueError("repetitions must be an integer between 1 and 5")
    return count


def reference_condition(plan):
    conditions = plan["conditions"]
    reference = plan.get("reference_condition")
    if reference is None:
        reference = next((value for value in ("off", "baseline", "none", "orientation", "same_group_contact", "record_only", "rules_only") if value in conditions), conditions[0])
    if reference not in conditions:
        raise ValueError("reference_condition must be one of the compared conditions")
    return reference


def validate_revision(value):
    if isinstance(value, str) and not value.strip():
        return None
    if value is not None and (not isinstance(value, str) or len(value) > 120 or not value.isprintable()):
        raise ValueError("model_revision must be printable text of at most 120 characters")
    return value.strip() if value else None


def expand_plan(plan, *, repetitions=1, reference=None, model_revision=None):
    """Expand once, keeping R=1 run names and every population seed unchanged."""
    count = repetition_count({"repetitions": repetitions})
    if any(item.get("repetition", 1) != 1 for item in plan["runs"]):
        raise ValueError("an already repeated plan cannot be expanded again")
    if len(plan["runs"]) * count > MAX_RUNS:
        raise ValueError("batch must contain at most 200 runs")
    result = copy.deepcopy(plan)
    result.update(repetitions=count, model_revision=validate_revision(model_revision))
    if reference:
        result["reference_condition"] = reference
    result["reference_condition"] = reference_condition(result)
    result["runs"] = []
    for item in plan["runs"]:
        for repetition in range(1, count + 1):
            entry = copy.deepcopy(item)
            if count > 1:
                entry.update(name=f"{entry['name']}-rep{repetition:02d}", repetition=repetition)
            result["runs"].append(entry)
    return result
