"""Program-owned exposure signals shared by rule and LLM response paths."""

import json

from .network import settings as network_settings
from .peer_pressure import pressure_signal
from .rumor_spread import rumor_adjacency, scan_rumor_signals


def peer_offer(config, day, actor, members):
    index = members.index(actor)
    peer = members[(index + 1) % len(members)] if len(members) > 1 else None
    return {"peer_id": peer, "pressure_signal": pressure_signal(
        config.seed, day, actor, config.peer_pressure_level) if peer else 0.0,
        "context": "skip_optional_study_activity"}


def rumor_offers(view, config, day):
    students = {sid: json.loads(body) for sid, body in view.iter_query(
        "SELECT id,body FROM campus_students ORDER BY id")}
    student_classes = {sid: student["class_id"] for sid, student in students.items()}
    classes = {}
    for sid, class_id in student_classes.items():
        classes.setdefault(class_id, []).append(sid)
    campus_network = network_settings(config)["topology"] == "campus"
    targets = {sid: group[-1] for group in classes.values() if len(group) > 1 for sid in group}
    if day == 1:
        exposures = {group[0]: group[0] for group in classes.values()
                     if len(group) > 1 and config.rumor_spread_level > 0}
        corrections = {}
    else:
        neighbors = rumor_adjacency(student_classes, view.iter_query("SELECT a,b FROM campus_edges"),
                                    campus_network=campus_network)
        sharers = {sid for sid, student in students.items()
                   if student.get("rumor_shared_day") == day - 1}
        correctors = {sid for sid, student in students.items()
                      if campus_network and student.get("rumor_corrected_day") == day - 1}
        exposures, corrections = scan_rumor_signals(neighbors, targets, sharers, correctors)
    reach = {key: sum(sid in exposures for sid in group) / len(group)
             for key, group in classes.items()}
    return {sid: {"source_peer_id": exposures.get(sid), "target_id": targets.get(sid),
                  "class_reach": reach[student["class_id"]],
                  "correction_sources": corrections.get(sid, []),
                  "signal": "anonymous_synthetic_rumor"} for sid, student in students.items()}
