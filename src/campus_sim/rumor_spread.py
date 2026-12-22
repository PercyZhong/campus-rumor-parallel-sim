"""Anonymous synthetic rumor propagation through campus contact links."""

from .domain import clamp, unit

RESPONSES = ("share", "correct", "ignore")


def rumor_adjacency(student_classes, edges, *, campus_network):
    neighbors = {sid: set() for sid in student_classes}
    for left, right in edges:
        if left != right and (campus_network or student_classes[left] == student_classes[right]):
            neighbors[left].add(right)
            neighbors[right].add(left)
    return neighbors


def scan_rumor_signals(neighbors, eligible, sharers, correctors):
    """Look up each student's previous-day sources by scanning their neighbors."""
    exposures, corrections = {}, {}
    for sid in eligible:
        source = next((peer for peer in sorted(neighbors[sid]) if peer in sharers), None)
        if source is not None:
            exposures[sid] = source
    if correctors:
        for sid, peers in neighbors.items():
            sources = sorted(peer for peer in peers if peer in correctors)
            if sources:
                corrections[sid] = sources
    return exposures, corrections


def frontier_rumor_signals(neighbors, eligible, sharers, correctors):
    """Visit only the neighbors of previous-day sharers and correctors."""
    exposures, corrections = {}, {}
    for source in sorted(sharers):
        for sid in neighbors[source]:
            if sid in eligible:
                exposures.setdefault(sid, source)
    for source in sorted(correctors):
        for sid in neighbors[source]:
            corrections.setdefault(sid, []).append(source)
    return exposures, corrections


def rumor_response(seed, day, student, level):
    """Choose a bounded response to an observed anonymous signal."""
    draw = unit(seed, "rumor_response", day, student["id"])
    share = clamp(level * (0.35 + 0.35 * (1 - student["trust"])))
    correct = clamp(0.15 + 0.35 * student["trust"])
    if draw < share:
        return "share"
    if draw < share + correct:
        return "correct"
    return "ignore"


def rule_rumor_reply(seed, day, student, level, source, correction_sources):
    if source is None:
        return "none"
    if day == 1 and source == student["id"]:
        return "share"
    return rumor_response(seed, day, student, level * (0.5 if correction_sources else 1))


def apply_rumor_effect(student, *, exposed, target, response, reach):
    """Update model states; reach is the share of classmates exposed today."""
    before = {key: student[key] for key in
              ("trust", "loneliness", "self_esteem", "stress", "belonging")}
    if target and reach:
        student["loneliness"] = clamp(student["loneliness"] + 0.04 * reach)
        student["self_esteem"] = clamp(student["self_esteem"] - 0.045 * reach)
        student["stress"] = clamp(student["stress"] + 0.055 * reach)
        student["belonging"] = clamp(student["belonging"] - 0.035 * reach)
        student["trust"] = clamp(student["trust"] - 0.04 * reach)
    elif exposed:
        student["trust"] = clamp(student["trust"] - 0.012)
        if response == "correct":
            student["trust"] = clamp(student["trust"] + 0.016)
            student["loneliness"] = clamp(student["loneliness"] - 0.006)
        elif response == "share":
            student["stress"] = clamp(student["stress"] + 0.008)
    return {"before": before, "after": {key: student[key] for key in before}}
