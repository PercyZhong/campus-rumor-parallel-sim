"""Synthetic identities, initial states and undirected ring social ties."""

from .academic_integrity import initialize_student
from .discipline import assign_index_cases
from .domain import CLASS_SIZE, unit
from .intergroup_bias import assign_teams
from .network import contact_edges, memberships
from .school_bullying import initial_values as initial_bullying_values
from .student_context import initial_persona
from .svo_study import initialize as initialize_svo_study
from .transfer_integration import assign_newcomers


def class_number(student_id, class_size=CLASS_SIZE):
    return int(student_id[1:]) // class_size


def class_id(student_id, class_size=CLASS_SIZE):
    return f"class-{class_number(student_id, class_size):03d}"


def committee_id(class_index, class_size=CLASS_SIZE):
    return f"s{class_index * class_size:03d}"


def make_teachers(config):
    return [{"id": f"t{index:03d}", "role": "teacher",
             "class_id": f"class-{index:03d}"}
            for index in range((config.n_students + config.class_size - 1) // config.class_size)]


def make_population(config):
    rows = []
    for number in range(config.n_students):
        sid = f"s{number:03d}"
        connection = round(0.2 + 0.55 * unit(config.seed, "connection", sid), 6)
        stress = round(0.25 + 0.4 * unit(config.seed, "stress", sid), 6)
        self_esteem = round(0.42 + 0.35 * unit(config.seed, "self_esteem", sid), 6)
        safety = round(0.5 + 0.3 * unit(config.seed, "safety", sid), 6)
        comparison_tendency = round(0.2 + 0.6 * unit(config.seed, "comparison", sid), 6)
        positive_affect = round(0.35 + 0.35 * unit(config.seed, "positive_affect", sid), 6)
        negative_affect = round(0.12 + 0.25 * unit(config.seed, "negative_affect", sid), 6)
        mood = round(0.3 + 0.4 * unit(config.seed, "mood", sid), 6)
        school_anxiety = round(0.22 + 0.48 * unit(config.seed, "school_anxiety", sid), 6)
        low_mood = round(0.16 + 0.3 * unit(config.seed, "low_mood", sid), 6)
        evaluation_fear = round(0.18 + 0.6 * unit(config.seed, "evaluation_fear", sid), 6)
        trust = round(0.35 + 0.45 * unit(config.seed, "rumor_trust", sid), 6)
        loneliness = round(0.15 + 0.4 * unit(config.seed, "rumor_loneliness", sid), 6)
        social_avoidance = round(0.1 + 0.7 * unit(config.seed, "avoidance", sid), 6)
        belonging = round(0.25 + 0.6 * unit(config.seed, "belonging", sid), 6)
        class_start = number // config.class_size * config.class_size
        class_end = min(class_start + config.class_size, config.n_students)
        target = (config.scenario == "school_bullying" and class_end - class_start >= 2
                  and number == class_end - 1)
        rows.append({"id": sid, "class_id": class_id(sid, config.class_size),
                     "class_committee": sid == committee_id(class_number(sid, config.class_size), config.class_size),
                     **initial_persona(config.seed, sid),
                     **memberships(config, sid),
                     "stress": stress,
                     "initial_stress": stress,
                     "mood": mood, "initial_mood": mood,
                     "school_anxiety": school_anxiety,
                     "initial_school_anxiety": school_anxiety,
                     "low_mood": low_mood, "initial_low_mood": low_mood,
                     "evaluation_fear": evaluation_fear,
                     "initial_evaluation_fear": evaluation_fear,
                     "trust": trust, "initial_trust": trust,
                     "loneliness": loneliness, "initial_loneliness": loneliness,
                     "rumor_shared_day": 0,
                     "school_refusal_avoid_today": False,
                     "school_refusal_avoidance_probability": 0.0,
                     "recovery": round(0.35 + 0.5 * unit(config.seed, "recovery", sid), 6),
                     "connection": connection,
                     "willingness": round(0.2 + 0.6 * unit(config.seed, "willingness", sid), 6),
                     "academic_engagement": round(0.35 + 0.5 * unit(config.seed, "engagement", sid), 6),
                     "self_efficacy": round(0.3 + 0.55 * unit(config.seed, "efficacy", sid), 6),
                     "belonging": belonging, "initial_belonging": belonging,
                     "self_esteem": self_esteem, "initial_self_esteem": self_esteem,
                     "rejection_sensitivity": round(
                         0.15 + 0.7 * unit(config.seed, "rejection_sensitivity", sid), 6),
                     "positive_affect": positive_affect,
                     "initial_positive_affect": positive_affect,
                     "negative_affect": negative_affect,
                     "initial_negative_affect": negative_affect,
                     "romantic_interest_day": 1 + int(unit(config.seed, "romantic_interest_day",
                                                          sid) * config.end),
                     "romantic_partner_id": (f"s{class_start + (number - class_start + 1) %
                                                   (class_end - class_start):03d}"
                                             if class_end - class_start >= 2 else None),
                     "comparison_tendency": comparison_tendency,
                     "social_comparison": comparison_tendency,
                     "initial_social_comparison": comparison_tendency,
                     "economic_vulnerability": round(
                         0.2 + 0.8 * unit(config.seed, "economic_vulnerability", sid), 6),
                     "family_pressure": 0.0,
                     "safety": safety, "initial_safety": safety,
                     "bullying_target": target, "bullying_protection_until": 0,
                     "bullying_prevention_multiplier": 1.0,
                     "help_seeking_belief": round(0.25 + 0.6 * unit(config.seed, "help_belief", sid), 6),
                     "social_avoidance": social_avoidance,
                     "initial_social_avoidance": social_avoidance,
                     "svo_prosociality": round(0.15 + 0.7 * unit(config.seed, "svo", sid), 6),
                     "supported": False, "pending_day": None, "wait_days": 0,
                     "supported_day": None, "follow_up_sent": False,
                     "low_streak": 0, "ever_requested": False, "ever_supported": False,
                     "missed_course_streak": 0,
                     "peer_attempt_day": None,
                     "service_attempt_day": None,
                     "recovery_streak": 0, "setback_streak": 0,
                     "support_failure_streak": 0, "social_contact_streak": 0,
                     "academic_success_streak": 0,
                     "outreach_seen": False, "recent_events": [], "social_memory": [],
                     "long_term_memory": {"action_counts": {}, "partners": {},
                                          "events": {}},
                     "initial_group": "lower" if connection < 0.475 else "higher"})
        if target and config.bullying_value_study:
            rows[-1].update(initial_bullying_values(config.seed, sid))
    if config.scenario == "transfer_integration":
        assign_newcomers(rows, config.seed)
    if config.scenario == "intergroup_bias":
        assign_teams(rows, config.seed)
    if config.scenario == "discipline":
        assign_index_cases(rows, config.seed)
    if config.scenario == "academic_integrity":
        for student in rows:
            initialize_student(student, config.seed)
    if config.svo_mode is not None:
        initialize_svo_study(rows, config.seed, config.svo_mode)
    edges = contact_edges(config, rows)
    return rows, edges


def make_staff(config):
    """Nonclinical student advisers own support slots and can suggest referrals."""
    return [{"id": f"c{i:03d}", "role": "student_adviser", "slots_per_day": 3}
            for i in range(config.n_staff)]
