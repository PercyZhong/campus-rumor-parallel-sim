"""Seeded contact opportunities and auditable friendship transitions."""

from collections import Counter, defaultdict

from .domain import clamp, unit

DEFAULTS = {"topology": "ring", "dorm_size": 3, "club_count": 0,
            "cross_class_friends": 0, "formation_contacts": 2,
            "estrangement_days": 7, "daily_decay": 0.015, "support_recontact_days": 7}


def settings(config):
    needs_campus = config.scenario in {"transfer_integration", "intergroup_bias"}
    topology = "campus" if needs_campus else DEFAULTS["topology"]
    return {**DEFAULTS, "topology": topology, **config.network_config}


def validate_network(config):
    if type(config.class_size) is not int or not 1 <= config.class_size <= 100:
        raise ValueError("class_size must be an integer between 1 and 100")
    if not isinstance(config.network_config, dict):
        raise TypeError("network_config must be an object")
    if set(config.network_config) - DEFAULTS.keys():
        raise ValueError("unknown network setting")
    values = settings(config)
    if values["topology"] not in ("ring", "campus"):
        raise ValueError("network topology must be ring or campus")
    for key, lower, upper in (("dorm_size", 1, 12), ("club_count", 0, 30),
                              ("cross_class_friends", 0, 5), ("formation_contacts", 1, 20),
                              ("estrangement_days", 1, 90), ("support_recontact_days", 1, 90)):
        if type(values[key]) is not int or not lower <= values[key] <= upper:
            raise ValueError(f"invalid network {key}")
    if type(values["daily_decay"]) not in (int, float) or not 0 <= values["daily_decay"] <= 0.2:
        raise ValueError("invalid relationship daily_decay")


def memberships(config, actor):
    values = settings(config)
    number = int(actor[1:])
    club = (int(unit(config.seed, "club_membership", actor) * values["club_count"])
            if values["club_count"] else None)
    return {"dorm_id": f"dorm-{number // values['dorm_size']:03d}",
            "club_id": f"club-{club:02d}" if club is not None else None}


def contact_edges(config, students):
    """Campus edges are opportunities, not evidence of actual friendship."""
    values = settings(config)
    if values["topology"] == "ring":
        return [(row["id"], students[(index + 1) % len(students)]["id"])
                for index, row in enumerate(students)]
    edges = set()
    groups = defaultdict(list)
    for student in students:
        for key in ("class_id", "dorm_id", "club_id"):
            if student.get(key):
                groups[key, student[key]].append(student["id"])
    for members in groups.values():
        # Rings keep large classes/clubs sparse and give each member opportunities.
        if len(members) > 1:
            edges.update(tuple(sorted((actor, members[(index + 1) % len(members)])))
                         for index, actor in enumerate(members))
    for student in students:
        candidates = [other["id"] for other in students if other["class_id"] != student["class_id"]]
        candidates.sort(key=lambda actor: (unit(config.seed, "cross_friend", student["id"], actor), actor))
        edges.update(tuple(sorted((student["id"], actor)))
                     for actor in candidates[:values["cross_class_friends"]])
    return sorted(edges)


def relation(config, actor, partner):
    from .domain import relationship_type

    if settings(config)["topology"] == "ring":
        return relationship_type(actor, partner, config.class_size)
    left, right = memberships(config, actor), memberships(config, partner)
    if left["dorm_id"] == right["dorm_id"]:
        return "roommate"
    if left["club_id"] is not None and left["club_id"] == right["club_id"]:
        return "club_member"
    if int(actor[1:]) // config.class_size == int(partner[1:]) // config.class_size:
        return "study_partner"
    return "friend"


def choose_partner(config, day, actor, candidates, memory):
    """Weight existing opportunities by recorded responses, with an exploration floor."""
    weights = [max(0.25, 1 + memory.get(partner, {}).get("confidence", 0)) for partner in candidates]
    draw = unit(config.seed, "peer_partner", day, actor) * sum(weights)
    for partner, weight in zip(candidates, weights, strict=True):
        draw -= weight
        if draw < 0:
            return partner
    return candidates[-1]


def record_peer_contact(config, writer, day, actor, partner, *, emit, basis="accepted_peer_interaction"):
    """Record a completed contact and emit the relationship transition, if due."""
    left, right = sorted((actor, partner))
    rel = writer.query("SELECT strength,first_day,last_day,contacts,relationship_type FROM campus_relationships "
                       "WHERE a=? AND b=?", (left, right))
    relation_kind = relation(config, actor, partner)
    last_contact = rel[0][2] if rel else None
    if rel:
        strength, first_day, _, contacts, relation_kind = rel[0]
        first_day = day if first_day is None else first_day
        contacts += 1
        strength = clamp(strength + {"roommate": 0.10, "club_member": 0.09,
                                     "study_partner": 0.08, "friend": 0.12,
                                     "acquaintance": 0.06}.get(relation_kind, 0.06))
    else:
        strength, first_day, contacts = {"roommate": 0.66, "club_member": 0.62,
                                         "study_partner": 0.60, "friend": 0.70,
                                         "acquaintance": 0.54}.get(relation_kind, 0.54), day, 1
    writer.execute("INSERT INTO campus_relationships VALUES(?,?,?,?,?,?,?) "
                   "ON CONFLICT(a,b) DO UPDATE SET strength=?,last_day=?,contacts=?,relationship_type=?",
                   (left, right, strength, first_day, day, contacts, relation_kind,
                    strength, day, contacts, relation_kind))
    network = settings(config)
    threshold = network["formation_contacts"]
    if network["topology"] == "campus" and contacts >= threshold and (
            contacts == threshold or (last_contact is not None and day - last_contact >= network["estrangement_days"])):
        emit(writer, day, actor, "relationship_formed", "completed",
             detail={"partner": partner, "contacts": contacts, "basis": basis, "threshold": threshold})
    return {"first_day": first_day, "last_day": day, "contacts": contacts,
            "strength": strength, "relationship_type": relation_kind}


def diagnostics(config, students, edges, events):
    """Descriptive distributions, with denominators and event references."""
    recorded_network = edges is not None
    valid_edges = {tuple(sorted(edge)) for edge in edges or [] if edge[0] != edge[1]}
    roster = {student["id"]: student for student in students}
    degree = Counter(actor for edge in valid_edges for actor in edge)
    groups = defaultdict(Counter)
    template_members = Counter(
        f"{key}:{value}" for student in students
        for key, value in student.get("persona_provenance", {}).get("selected_templates", {}).items())
    memory_groups = defaultdict(Counter)
    history = defaultdict(lambda: {"rejections": 0, "support": False})
    transitions = []
    active = set()
    daily_active = {}
    for event in events:
        actor_history = history[event["actor"]]
        if event["action"] == "support_observation":
            available = event["detail"].get("available_actions") or []
            if "request" in available:
                group = "other"
                if actor_history["support"]:
                    group = "after_support"
                elif actor_history["rejections"] >= 2:
                    group = "after_repeated_rejection"
                memory_groups[group]["request_opportunities"] += 1
                memory_groups[group]["selected_request"] += event["detail"].get("selected_action") == "request"
        if event["action"] == "peer_response" and event["status"] in {"accepted", "rejected", "timeout"}:
            inviter = event["detail"].get("inviter")
            if inviter:
                if event["status"] == "accepted":
                    history[inviter]["rejections"] = 0
                else:
                    history[inviter]["rejections"] += 1
        if event["action"] == "accept_support" and event["status"] == "completed":
            actor_history["support"] = True
        if event["actor"] in roster and event["action"] in {"attend", "rest", "peer", "request", "accept_support"}:
            student = roster[event["actor"]]
            templates = student.get("persona_provenance", {}).get("selected_templates", {})
            for key, value in templates.items():
                groups[f"{key}:{value}"][f"{event['action']}:{event['status']}"] += 1
        if event["action"] in {"relationship_formed", "relationship_estranged", "relationship_decay", "rumor_correction_received"}:
            transitions.append({"event_id": f"event:{event['ordinal']}", "day": event["day"],
                                "actor": event["actor"], "action": event["action"], "detail": event["detail"]})
        if event["action"] in {"relationship_formed", "relationship_estranged"}:
            pair = tuple(sorted((event["actor"], event["detail"]["partner"])))
            if event["action"] == "relationship_formed":
                active.add(pair)
            else:
                active.discard(pair)
        daily_active[event["day"]] = len(active)
    return {"version": "campus-network-v1", "settings": settings(config), "class_size": config.class_size,
            "opportunity_edges": len(valid_edges) if recorded_network else None,
            "isolated_students": sum(degree[sid] == 0 for sid in roster) if recorded_network else None,
            "mean_degree": sum(degree.values()) / len(students) if recorded_network else None,
            "cross_class_edges": sum(roster[a]["class_id"] != roster[b]["class_id"] for a, b in valid_edges) if recorded_network else None,
            "persona_action_distributions": [{"template": key, "action_status_counts": dict(counts),
                "n_action_records": counts.total(), "n_students": template_members[key]}
                for key, counts in sorted(groups.items())],
            "memory_conditioned_requests": [{"history": key, **dict(counts),
                "request_choice_rate": counts["selected_request"] / counts["request_opportunities"]}
                for key, counts in sorted(memory_groups.items())],
            "transitions": transitions,
            "daily_active_relationships": [{"day": day, "count": count} for day, count in sorted(daily_active.items())],
            "formed_events": sum(row["action"] == "relationship_formed" for row in transitions),
            "estranged_events": sum(row["action"] == "relationship_estranged" for row in transitions),
            "interpretation": "模板分组为观察性描述；人口状态、经历及模型采样也可能造成组间差异。"}
