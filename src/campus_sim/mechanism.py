"""Society0 owned campus facts and actor bound actions."""

import json

from society0.kernel.interaction import Action, ActionResult, DocumentChunk, Ref
from society0.kernel.plugins import Plugin

from . import bullying_actions, refusal_actions, romantic_actions, social_actions
from .domain import (
    academic_context,
    campus_academic_load,
    campus_calendar,
    clamp,
    decay_long_term_memory,
    intervention_effects,
    mechanism_parameters,
    memory_context,
    next_mood,
    next_stress,
    peer_response,
    period_available_actions,
    policy_components,
    policy_context,
    residence_context,
    scenario_context,
    unit,
    update_long_term_memory,
    update_long_term_state,
)
from .family_economic_pressure import apply_exposure, apply_social_decision, social_decision
from .game_master import SCHEMA as GM_SCHEMA
from .game_master import GameMaster, visible_observations
from .language import language_backend
from .models import _dialogue
from .network import choose_partner, record_peer_contact
from .network import relation as network_relation
from .network import settings as network_settings
from .peer_pressure import apply_response, choose_response
from .population import make_population, make_staff, make_teachers
from .replay import capture_initial_state
from .role_snapshots import SNAPSHOT_SCHEMA, save_role_snapshots
from .romantic_rejection import (
    apply_coping,
    apply_outcome,
    coping_decision,
    recover_affect,
    response,
)
from .rumor_spread import apply_rumor_effect, rumor_response
from .scene_offers import peer_offer, rumor_offers
from .school_bullying import (
    aggressor_for_class,
    apply_incident,
    apply_teacher_response,
    incident_occurs,
    incident_type,
    value_dimensions,
)
from .school_refusal import accepts_peer_offer, avoidance_probability, avoids_class, update_state
from .social_competition import (
    apply_partner_effect,
    apply_social_effect,
    election_candidate,
    social_choice,
)
from .student_context import (
    SELF_REPORT_SCHEMA,
    make_self_report,
    recorded_self_reports,
    self_report_text,
)
from .transfer_longitudinal import phase as transfer_phase

SCHEMA = (
    bullying_actions.SCHEMA,
    social_actions.SCHEMA,
    *romantic_actions.SCHEMA,
    *refusal_actions.SCHEMA,
    GM_SCHEMA,
    SNAPSHOT_SCHEMA,
    SELF_REPORT_SCHEMA,
    "CREATE TABLE campus_initial_state(id TEXT NOT NULL PRIMARY KEY, body TEXT NOT NULL)",
    "CREATE TABLE campus_students(id TEXT NOT NULL PRIMARY KEY, body TEXT NOT NULL)",
    "CREATE TABLE campus_staff(id TEXT NOT NULL PRIMARY KEY, body TEXT NOT NULL)",
    "CREATE TABLE campus_teachers(id TEXT NOT NULL PRIMARY KEY, body TEXT NOT NULL)",
    ("CREATE TABLE campus_teacher_reviews(day INTEGER NOT NULL,actor TEXT NOT NULL,"
     "PRIMARY KEY(day,actor))"),
    ("CREATE TABLE campus_committee_contacts(day INTEGER NOT NULL,actor TEXT NOT NULL,"
     "PRIMARY KEY(day,actor))"),
    ("CREATE TABLE campus_staff_shifts(day INTEGER NOT NULL,actor TEXT NOT NULL,"
     "slots INTEGER NOT NULL,PRIMARY KEY(day,actor))"),
    "CREATE TABLE campus_edges(a TEXT NOT NULL,b TEXT NOT NULL,PRIMARY KEY(a,b))",
    ("CREATE TABLE campus_venue_bookings(day INTEGER NOT NULL,actor TEXT NOT NULL,"
     "venue TEXT NOT NULL,slot TEXT NOT NULL,activity TEXT NOT NULL,"
     "PRIMARY KEY(day,actor,slot))"),
    ("CREATE TABLE campus_peer_invitations(day INTEGER NOT NULL,actor TEXT NOT NULL,"
     "partner TEXT NOT NULL,response TEXT NOT NULL,PRIMARY KEY(day,actor))"),
    ("CREATE TABLE campus_peer_response_queue(day INTEGER NOT NULL,actor TEXT NOT NULL,"
     "partner TEXT NOT NULL,response TEXT NOT NULL,PRIMARY KEY(day,actor))"),
    ("CREATE TABLE campus_relationships(a TEXT NOT NULL,b TEXT NOT NULL,strength REAL NOT NULL,"
     "first_day INTEGER,last_day INTEGER,contacts INTEGER NOT NULL,relationship_type TEXT NOT NULL,"
     "PRIMARY KEY(a,b))"),
    "CREATE TABLE campus_queue(actor TEXT NOT NULL PRIMARY KEY, requested_day INTEGER NOT NULL, ordinal INTEGER NOT NULL UNIQUE)",
    "CREATE TABLE campus_service_usage(day INTEGER PRIMARY KEY, used INTEGER NOT NULL)",
    "CREATE TABLE campus_follow_up_usage(day INTEGER PRIMARY KEY, used INTEGER NOT NULL)",
    "CREATE TABLE campus_events(ordinal INTEGER PRIMARY KEY,day INTEGER NOT NULL,actor TEXT NOT NULL,action TEXT NOT NULL,status TEXT NOT NULL,reason TEXT,detail TEXT NOT NULL)",
    "CREATE TABLE campus_days(day INTEGER PRIMARY KEY,body TEXT NOT NULL)",
    "CREATE TABLE campus_interactions(ordinal INTEGER PRIMARY KEY,day INTEGER NOT NULL,actor TEXT NOT NULL,partner TEXT,interaction TEXT NOT NULL,context TEXT NOT NULL)",
)


def dumps(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class Campus:
    def __init__(self, store, config, *, gm_audit_path=None):
        self.store, self.config = store, config
        self.current_period = None
        self.language = language_backend(config.language_backend)
        self.game_master = (GameMaster(store, config, self.event, audit_path=gm_audit_path)
                            if config.game_master == "llm" else None)

    def gm_observations(self, actor, day):
        return self.store.read(lambda view: visible_observations(
            view, self.config, actor, day, self.current_period))

    def game_master_prepare(self, day):
        return self.game_master.run(day) if self.game_master else {}

    def student(self, actor):
        def read(view):
            rows = view.query("SELECT body FROM campus_students WHERE id=?", (actor,), max_rows=1)
            return json.loads(rows[0][0]) if rows else None
        return self.store.read(read)

    def students(self):
        return self.store.read(lambda view: [json.loads(row[0]) for row in
            view.iter_query("SELECT body FROM campus_students ORDER BY id")])

    def afternoon_order(self, actor_ids):
        """Offer afternoon service to queued students in FIFO order first."""
        queued = self.store.read(lambda view: [row[0] for row in view.iter_query(
            "SELECT actor FROM campus_queue ORDER BY requested_day,ordinal")])
        return (*queued, *(actor for actor in actor_ids if actor not in queued))

    @staticmethod
    def remember(state, event):
        state.setdefault("recent_events", []).append(event)
        state["recent_events"] = state["recent_events"][-5:]
        enriched = dict(event)
        if enriched.get("action") == "course_absence":
            enriched["event_type"] = "academic_setback"
            enriched["impact"] = 0.22
        elif enriched.get("action") == "accept_support":
            enriched["event_type"] = "support_success"
            enriched["impact"] = 0.28
        update_long_term_memory(state, enriched)

    @staticmethod
    def remember_social(state, event):
        state.setdefault("social_memory", []).append(event)
        state["social_memory"] = state["social_memory"][-5:]

    def available_slots(self, view, day):
        rows = view.query("SELECT COALESCE(SUM(slots),0) FROM campus_staff_shifts WHERE day=?",
                          (day,))
        return min(policy_components(self.config)["service"]["capacity"], rows[0][0])

    @staticmethod
    def follow_up_slots_used(view, day):
        rows = view.query("SELECT used FROM campus_follow_up_usage WHERE day=?", (day,))
        return rows[0][0] if rows else 0

    @staticmethod
    def next_staff(view, day):
        """Select an on-shift staff member with an unused individual slot."""
        shifts = view.query(
            "SELECT actor,slots FROM campus_staff_shifts WHERE day=? ORDER BY actor", (day,))
        usage = {actor: 0 for actor, _ in shifts}
        for detail, in view.iter_query(
                "SELECT detail FROM campus_events WHERE day=? AND status='completed' "
                "AND action IN ('accept_support','staff_follow_up') ORDER BY ordinal", (day,)):
            staff_id = json.loads(detail).get("staff_id")
            if staff_id in usage:
                usage[staff_id] += 1
        return next((actor for actor, slots in shifts if usage[actor] < slots), None)

    def staff_shift(self, scope, target):
        day, actor = scope.moment.time, scope.actor
        if target.key != actor:
            return ActionResult("rejected", {"reason": "wrong_actor"})

        def write(writer):
            rows = writer.query("SELECT body FROM campus_staff WHERE id=?", (actor,), max_rows=1)
            if not rows:
                return {"status": "rejected", "reason": "unknown_staff"}
            existing = writer.query(
                "SELECT 1 FROM campus_staff_shifts WHERE day=? AND actor=?", (day, actor))
            if existing:
                return {"status": "rejected", "reason": "already_on_shift"}
            slots = json.loads(rows[0][0])["slots_per_day"]
            writer.execute("INSERT INTO campus_staff_shifts VALUES(?,?,?)", (day, actor, slots))
            self.event(writer, day, actor, "staff_shift", "completed", detail={"slots": slots})
            return {"status": "completed", "slots": slots}

        result = self.store.transaction(write)
        return ActionResult(result["status"], result)

    @staticmethod
    def referral_basis(wait, missed_course_streak):
        if wait >= 3 and missed_course_streak >= 2:
            return "long_wait_and_observed_absence"
        if wait >= 3:
            return "long_wait"
        if missed_course_streak >= 2:
            return "observed_absence"
        return None

    def _adviser_context(self, view, actor, day):
        shifts = view.query("SELECT actor,slots FROM campus_staff_shifts WHERE day=? "
                            "ORDER BY actor", (day,))
        own = next((slots for staff_id, slots in shifts if staff_id == actor), None)
        if own is None:
            return {"adviser_id": actor, "on_shift": False,
                    "referral_candidates": [], "follow_up_candidates": [],
                    "max_follow_ups": 0}
        accepted = []
        own_used = 0
        for student_id, action, detail in view.iter_query(
                "SELECT actor,action,detail FROM campus_events WHERE day=? AND status='completed' "
                "AND action IN ('accept_support','staff_follow_up') ORDER BY ordinal", (day,)):
            data = json.loads(detail)
            if data.get("staff_id") != actor:
                continue
            own_used += 1
            if action != "accept_support":
                continue
            accepted.append((student_id, data))
        referrals = []
        for student_id, detail in accepted:
            row = view.query("SELECT body FROM campus_students WHERE id=?", (student_id,),
                             max_rows=1)
            if not row:
                continue
            streak = json.loads(row[0][0])["missed_course_streak"]
            basis = self.referral_basis(detail["wait_days"], streak)
            if basis:
                referrals.append({"student_id": student_id, "basis": basis,
                                  "wait_days": detail["wait_days"],
                                  "observed_absence_streak": streak})
        due = []
        follow_up = policy_components(self.config)["follow_up"]
        if follow_up["enabled"]:
            for student_id, body in view.iter_query(
                    "SELECT id,body FROM campus_students ORDER BY id"):
                state = json.loads(body)
                supported_day = state["supported_day"]
                if (supported_day is not None and not state["follow_up_sent"]
                        and day - supported_day >= follow_up["days_after_support"]):
                    due.append({"student_id": student_id,
                                "days_since_support": day - supported_day,
                                "supported_day": supported_day})
        due.sort(key=lambda item: (item["supported_day"], item["student_id"]))
        service_used = view.query("SELECT used FROM campus_service_usage WHERE day=?", (day,))
        remaining = max(0, self.available_slots(view, day)
                        - (service_used[0][0] if service_used else 0)
                        - self.follow_up_slots_used(view, day))
        return {"adviser_id": actor, "on_shift": True,
                "referral_candidates": referrals,
                "follow_up_candidates": due[:5],
                "max_follow_ups": min(max(0, own - own_used), remaining)}

    def adviser_context(self, actor, day):
        data = self.store.read(lambda view: self._adviser_context(view, actor, day))
        if self.game_master:
            data["situation_observations"] = self.gm_observations(actor, day)
        return data

    def adviser_review(self, scope, target, args):
        day, actor = scope.moment.time, scope.actor
        if target.key != actor:
            return ActionResult("rejected", {"reason": "wrong_actor"})

        def write(writer):
            if writer.query("SELECT 1 FROM campus_events WHERE day=? AND actor=? "
                            "AND action='adviser_review'", (day, actor), max_rows=1):
                return {"status": "rejected", "reason": "already_reviewed_today"}
            context = self._adviser_context(writer, actor, day)
            if not context["on_shift"]:
                return {"status": "rejected", "reason": "not_on_shift"}
            follow_ids = args["follow_up_ids"]
            referral_ids = args["referral_ids"]
            if (len(follow_ids) > context["max_follow_ups"]
                    or len(follow_ids) != len(set(follow_ids))
                    or len(referral_ids) != len(set(referral_ids))
                    or not set(follow_ids) <= {
                        item["student_id"] for item in context["follow_up_candidates"]}
                    or not set(referral_ids) <= {
                        item["student_id"] for item in context["referral_candidates"]}):
                self.event(writer, day, actor, "adviser_review", "rejected",
                           "ineligible_adviser_selection",
                           {"follow_up_ids": follow_ids, "referral_ids": referral_ids,
                            "backend": "llm" if "provider" in args else "rule",
                            **({"provider": args["provider"], "model": args["model"],
                                "prompt_version": args["prompt_version"],
                                "usage": args["usage"]} if "provider" in args else {})})
                return {"status": "rejected", "reason": "ineligible_adviser_selection"}
            self.event(writer, day, actor, "adviser_review", "completed",
                       detail={"follow_up_ids": follow_ids, "referral_ids": referral_ids,
                               "backend": "llm" if "provider" in args else "rule",
                               **({"provider": args["provider"], "model": args["model"],
                                   "prompt_version": args["prompt_version"],
                                   "usage": args["usage"]} if "provider" in args else {})})
            by_referral = {item["student_id"]: item for item in context["referral_candidates"]}
            for student_id in referral_ids:
                info = {"student_id": student_id, "staff_id": actor,
                        "service": "professional_counseling",
                        "basis": by_referral[student_id]["basis"],
                        "outcome": "information_offered_only"}
                self.event(writer, day, actor, "professional_referral_offer", "offered",
                           detail=info)
                self.event(writer, day, student_id, "referral_information", "received",
                           detail=info)
            used = self.follow_up_slots_used(writer, day)
            served = writer.query("SELECT used FROM campus_service_usage WHERE day=?", (day,))
            served = served[0][0] if served else 0
            follow_up = policy_components(self.config)["follow_up"]
            for student_id in follow_ids:
                body = writer.query("SELECT body FROM campus_students WHERE id=?", (student_id,),
                                    max_rows=1)[0][0]
                state = json.loads(body)
                state["follow_up_sent"] = True
                state["stress"] = clamp(state["stress"] - 0.04)
                state["mood"] = clamp(state["mood"] + 0.03 * (1 - state["mood"]))
                self.remember(state, {"day": day, "action": "staff_follow_up",
                                      "status": "completed"})
                writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                               (dumps(state), student_id))
                used += 1
                self.event(writer, day, student_id, "staff_follow_up", "completed",
                           detail={"days_after_support": follow_up["days_after_support"],
                                   "service_slot": served + used, "staff_id": actor})
            if follow_ids:
                writer.execute("INSERT INTO campus_follow_up_usage VALUES(?,?) ON CONFLICT(day) "
                               "DO UPDATE SET used=?", (day, used, used))
            return {"status": "completed", "follow_ups": len(follow_ids),
                    "referrals": len(referral_ids)}

        result = self.store.transaction(write)
        return ActionResult(result["status"], result)

    @staticmethod
    def teacher_candidates(view, day, class_id):
        """Expose only observed attendance and its consecutive absence count."""
        candidates = []
        for body, in view.iter_query("SELECT body FROM campus_students ORDER BY id"):
            student = json.loads(body)
            if (student["class_id"] == class_id and student["missed_course_streak"] >= 2
                    and view.query("SELECT 1 FROM campus_events WHERE day=? AND actor=? "
                                   "AND action='course_absence'", (day - 1, student["id"]),
                                   max_rows=1)):
                candidates.append({"student_id": student["id"],
                                   "missed_course_streak": student["missed_course_streak"]})
        return sorted(candidates, key=lambda item: (-item["missed_course_streak"],
                                                     item["student_id"]))

    def teacher_context(self, actor, day):
        def read(view):
            rows = view.query("SELECT body FROM campus_teachers WHERE id=?", (actor,), max_rows=1)
            if not rows:
                raise LookupError(actor)
            class_id = json.loads(rows[0][0])["class_id"]
            return {"teacher_id": actor, "class_id": class_id,
                    "candidates": self.teacher_candidates(view, day, class_id)}
        data = self.store.read(read)
        if self.game_master:
            data["situation_observations"] = self.gm_observations(actor, day)
        return data

    def teacher_review(self, scope, target, args):
        """Review observable attendance; offer one academic check-in per class and day."""
        day, actor = scope.moment.time, scope.actor
        if target.key != actor:
            return ActionResult("rejected", {"reason": "wrong_actor"})

        def write(writer):
            rows = writer.query("SELECT body FROM campus_teachers WHERE id=?", (actor,), max_rows=1)
            if not rows:
                return {"status": "rejected", "reason": "unknown_teacher"}
            if writer.query("SELECT 1 FROM campus_teacher_reviews WHERE day=? AND actor=?",
                            (day, actor), max_rows=1):
                return {"status": "rejected", "reason": "already_reviewed_today"}
            class_id = json.loads(rows[0][0])["class_id"]
            candidates = self.teacher_candidates(writer, day, class_id)
            selected = (args["student_id"] if "student_id" in args else
                        candidates[0]["student_id"] if candidates else None)
            if selected is not None and selected not in {
                    candidate["student_id"] for candidate in candidates}:
                return {"status": "rejected", "reason": "ineligible_student"}
            approach = args.get("approach", "check_in" if selected else "none")
            if ((selected is None and approach != "none") or
                    (selected is not None and approach not in {"check_in", "study_plan"})):
                return {"status": "rejected", "reason": "invalid_teacher_approach"}
            writer.execute("INSERT INTO campus_teacher_reviews VALUES(?,?)", (day, actor))
            detail = {"class_id": class_id, "student_id": selected,
                      "basis": "observed_course_absence_streak", "approach": approach,
                      **({"backend": "llm", "provider": args["provider"],
                          "model": args["model"], "prompt_version": args["prompt_version"],
                          "usage": args["usage"]} if "provider" in args else
                         {"backend": "rule"})}
            self.event(writer, day, actor, "teacher_review", "completed", detail=detail)
            if selected:
                body = writer.query("SELECT body FROM campus_students WHERE id=?", (selected,),
                                    max_rows=1)[0][0]
                student = json.loads(body)
                student["academic_engagement"] = clamp(
                    student["academic_engagement"] +
                    (0.02 if approach == "study_plan" else 0.015))
                if approach == "study_plan":
                    student["self_efficacy"] = clamp(student["self_efficacy"] + 0.01)
                writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                               (dumps(student), selected))
                self.event(writer, day, selected, "academic_check_in", "completed",
                           detail={"teacher_id": actor, "class_id": class_id,
                                   "basis": detail["basis"], "approach": approach})
            return {"status": "completed", "student_id": detail["student_id"]}

        result = self.store.transaction(write)
        return ActionResult(result["status"], result)

    def committee_check_in(self, scope, target):
        """A student committee member offers peer contact using prior attendance only."""
        day, actor = scope.moment.time, scope.actor
        if target.key != actor:
            return ActionResult("rejected", {"reason": "wrong_actor"})

        def write(writer):
            rows = writer.query("SELECT body FROM campus_students WHERE id=?", (actor,), max_rows=1)
            if not rows or not (member := json.loads(rows[0][0]))["class_committee"]:
                return {"status": "rejected", "reason": "not_committee_member"}
            if writer.query("SELECT 1 FROM campus_committee_contacts WHERE day=? AND actor=?",
                            (day, actor), max_rows=1):
                return {"status": "rejected", "reason": "already_contacted_today"}
            candidates = []
            classmates = list(writer.iter_query("SELECT body FROM campus_students ORDER BY id"))
            for body, in classmates:
                student = json.loads(body)
                if (student["class_id"] == member["class_id"] and student["id"] != actor
                        and writer.query(
                            "SELECT 1 FROM campus_events WHERE day=? AND actor=? "
                            "AND action='course_absence'", (day - 1, student["id"]),
                            max_rows=1)):
                    candidates.append(student)
            candidates = [student for student in candidates if not writer.query(
                "SELECT 1 FROM campus_events WHERE day=? AND actor=? AND action='academic_check_in'",
                (day, student["id"]), max_rows=1)]
            student = candidates[0] if candidates else None
            writer.execute("INSERT INTO campus_committee_contacts VALUES(?,?)", (day, actor))
            detail = {"class_id": member["class_id"],
                      "student_id": student["id"] if student else None,
                      "basis": "observed_prior_course_absence",
                      **({"period": "morning"} if self.config.periods_per_day == 3 else {})}
            self.event(writer, day, actor, "committee_check_in", "completed", detail=detail)
            if student:
                accepted = unit(self.config.seed, "committee_accept", day, actor,
                                student["id"]) < 0.5
                if accepted:
                    student["connection"] = clamp(student["connection"] + 0.02)
                    writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                                   (dumps(student), student["id"]))
                self.event(writer, day, student["id"], "peer_support_offer",
                           "accepted" if accepted else "declined",
                           detail={"committee_id": actor, "class_id": member["class_id"],
                                   **({"period": "morning"}
                                      if self.config.periods_per_day == 3 else {})})
            return {"status": "completed", "student_id": detail["student_id"]}

        result = self.store.transaction(write)
        return ActionResult(result["status"], result)

    @staticmethod
    def event(writer, day, actor, action, status, reason=None, detail=None):
        writer.execute("INSERT INTO campus_events(day,actor,action,status,reason,detail) VALUES(?,?,?,?,?,?)",
                       (day, actor, action, status, reason, dumps(detail or {})))

    def prepare(self, day):
        from .support_reminder import EVENT, REMINDER_DAY, recipients

        load = campus_academic_load(self.config, day)
        def write(writer):
            if day == REMINDER_DAY and self.config.support_reminder not in (None, "none"):
                queue = dict(writer.iter_query("SELECT actor,requested_day FROM campus_queue"))
                for actor in recipients(queue, self.config.support_reminder, self.config.seed,
                                        self.config.support_reminder_limit):
                    state = json.loads(writer.query("SELECT body FROM campus_students WHERE id=?", (actor,))[0][0])
                    state[EVENT] = {"day": day, "requested_day": queue[actor]}
                    writer.execute("UPDATE campus_students SET body=? WHERE id=?", (dumps(state), actor))
                    self.event(writer, day, actor, EVENT, "completed", detail={
                        "requested_day": queue[actor], "strategy": self.config.support_reminder})
            components = policy_components(self.config)
            delivery = components["information_delivery"]
            if delivery["enabled"] and day == delivery["day"]:
                # Assignment uses only the fixed initial cohort, never current private state.
                for sid, body in list(writer.iter_query("SELECT id,body FROM campus_students ORDER BY id")):
                    state = json.loads(body)
                    target = delivery["target_group"]
                    if target != "all" and state["initial_group"] != target:
                        continue
                    state["outreach_seen"] = True
                    writer.execute("UPDATE campus_students SET body=? WHERE id=?", (dumps(state), sid))
                    self.event(writer, day, sid, "outreach_information", "completed",
                               detail={"target_group": target, "start_day": day,
                                       "duration_days": delivery["duration_days"]})
            for sid, body in writer.iter_query("SELECT id,body FROM campus_students ORDER BY id"):
                state = json.loads(body)
                network = network_settings(self.config)
                if (network["topology"] == "campus" and state["supported"]
                        and state.get("supported_day") is not None
                        and day - state["supported_day"] >= network["support_recontact_days"]):
                    state["supported"] = False
                    writer.execute("UPDATE campus_students SET body=? WHERE id=?", (dumps(state), sid))
                    self.event(writer, day, sid, "support_recontact_available", "completed",
                               detail={"previous_support_day": state["supported_day"],
                                       "cooldown_days": network["support_recontact_days"]})
                if self.config.scenario == "family_economic_pressure":
                    exposure = apply_exposure(self.config.seed, day, state,
                                              self.config.family_pressure_level)
                    writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                                   (dumps(state), sid))
                    self.event(writer, day, sid, "family_pressure_exposure", "completed",
                               detail={"period": "day_start", "level": self.config.family_pressure_level,
                                       "economic_vulnerability": state["economic_vulnerability"],
                                       **exposure})
                effects = intervention_effects(self.config, state, day)
                if effects["information_active"] or (effects["access_active"] and
                        components["access"]["barrier_multiplier"] < 1):
                    self.event(writer, day, sid, "intervention_exposure", "completed",
                               detail=effects)
                context = scenario_context(self.config.seed, day, state)
                for name in ("exam_period", "low_social_signal", "help_waiting",
                             "post_support_recovery"):
                    if context[name]:
                        self.event(writer, day, sid, "scenario_trigger", "completed",
                                   detail={"name": name, "context": context})
            for actor, partner in writer.iter_query(
                    "SELECT actor,partner FROM campus_peer_invitations WHERE day=? AND response='timeout'",
                    (day - 1,)):
                if writer.query("SELECT 1 FROM campus_peer_response_queue "
                                "WHERE day=? AND actor=?", (day, actor), max_rows=1):
                    continue
                response = "accepted" if unit(self.config.seed, "peer_delayed_response",
                                               day, actor, partner) < 0.72 else "rejected"
                writer.execute("INSERT INTO campus_peer_response_queue VALUES(?,?,?,?)",
                               (day, actor, partner, response))
                self.event(writer, day, partner, "peer_response", response,
                           detail={"inviter": actor, "partner": partner,
                                   "delayed": True, "response_day": day,
                                   "basis": "delayed_timeout_followup_v1"})
                for sid, other in ((actor, partner), (partner, actor)):
                    body = writer.query("SELECT body FROM campus_students WHERE id=?",
                                        (sid,), max_rows=1)[0][0]
                    state = json.loads(body)
                    update_long_term_memory(state, {"day": day, "action": "peer_response",
                                                    "partner": other, "response": response})
                    writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                                   (dumps(state), sid))
                if response == "accepted":
                    self.event(writer, day, partner, "peer_callback", "completed",
                               detail={"inviter": actor, "partner": partner,
                                       "source_day": day - 1,
                                       "relationship_type": network_relation(self.config, actor, partner)})
        self.store.transaction(write)
        return load

    def support_observation(self, scope, target, detail):
        """Record the service information actually read before this ordinary decision."""
        if target.key != scope.actor:
            return ActionResult("rejected", {"reason": "wrong_actor"})
        period = self.current_period or "day"
        def write(writer):
            previous = [json.loads(row[0]) for row in writer.iter_query(
                "SELECT detail FROM campus_events WHERE day=? AND actor=? AND action='support_observation'",
                (scope.moment.time, scope.actor))]
            if any(item["period"] == period for item in previous):
                return
            self.event(writer, scope.moment.time, scope.actor, "support_observation", "recorded",
                       detail={**detail, "period": period, "version": "support-observation-v1"})
        self.store.transaction(write)
        return ActionResult("completed", {})

    def model_decision(self, scope, target, detail):
        if target.key != scope.actor:
            return ActionResult("rejected", {"reason": "wrong_actor"})
        def write(writer):
            public = {key: value for key, value in detail.items() if key != "self_report"}
            if self.current_period:
                public["period"] = self.current_period
            self.event(writer, scope.moment.time, scope.actor, "model_decision", "completed", detail=public)
            text = self_report_text(detail.get("self_report"))
            if text is not None:
                if (self.config.driver != "llm" or detail["provider"] != self.config.model_provider
                        or detail["model"] != self.config.model_id):
                    raise ValueError("private expression must belong to the configured actor model")
                ordinal = writer.query("SELECT MAX(ordinal) FROM campus_events")[0][0]
                report = make_self_report(
                    actor=scope.actor, day=scope.moment.time, period=self.current_period or "day",
                    text=text, provider=detail["provider"], model=detail["model"],
                    prompt_version=detail["prompt_version"], decision_event_id=f"event:{ordinal}")
                writer.execute("INSERT INTO campus_self_reports VALUES(?,?,?,?)",
                               (report["day"], report["actor"], report["period"], dumps(report)))
        self.store.transaction(write)
        return ActionResult("completed", {"action": detail["action"]})

    def peer_invite(self, scope, target):
        day, actor = scope.moment.time, scope.actor
        if target.key != actor:
            return ActionResult("rejected", {"reason": "wrong_actor"})

        def write(writer):
            period = self.current_period if self.config.periods_per_day == 3 else None
            def rejected(reason, **extra):
                if period:
                    self.event(writer, day, actor, "peer", "rejected", reason,
                               {"period": period, **extra})
                return {"status": "rejected", "reason": reason, **extra}
            existing = writer.query(
                "SELECT partner,response FROM campus_peer_invitations WHERE day=? AND actor=?",
                (day, actor), max_rows=1)
            if existing and existing[0][1] == "accepted" and not writer.query(
                    "SELECT 1 FROM campus_events WHERE day=? AND actor=? "
                    "AND action='peer' AND status='completed'", (day, actor), max_rows=1):
                # An accepted invitation reserves today's allowance. Completing that
                # invitation is a continuation, not a second attempt or a new response.
                return {"status": "completed", "partner": existing[0][0], "response": "accepted"}
            if period:
                state_row = writer.query("SELECT body FROM campus_students WHERE id=?",
                                         (actor,), max_rows=1)
                state = json.loads(state_row[0][0])
                if state.get("peer_attempt_day") == day:
                    return rejected("already_contacted_today")
                if "peer" not in period_available_actions(
                        state, day, period, self.config,
                        {"open": False, "queue_turn": False, "slots_remaining": 0}):
                    return rejected("period_unavailable")
                state["peer_attempt_day"] = day
                writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                               (dumps(state), actor))
            if existing:
                partner, response = existing[0]
                if response == "accepted" and writer.query(
                        "SELECT 1 FROM campus_events WHERE day=? AND actor=? "
                        "AND action='peer' AND status='completed'", (day, actor), max_rows=1):
                    if period:
                        return rejected("already_contacted_today", partner=partner,
                                        response=response)
                    return {"status": "rejected", "partner": partner,
                            "response": response, "reason": "already_contacted_today"}
                if response != "accepted" and period:
                    return rejected(response, partner=partner, response=response)
                return {"status": "completed" if response == "accepted" else "rejected",
                        "partner": partner, "response": response}
            delayed = writer.query(
                "SELECT partner,response FROM campus_peer_response_queue "
                "WHERE day=? AND actor=? AND response='accepted'",
                (day, actor), max_rows=1)
            if delayed:
                partner, response = delayed[0]
                writer.execute("INSERT INTO campus_peer_invitations VALUES(?,?,?,?)",
                               (day, actor, partner, response))
                self.event(writer, day, actor, "peer_invitation", "completed",
                           detail={"partner": partner, "response": response,
                                   "delayed": True, "basis": "delayed_timeout_followup_v1",
                                   "relationship_type": network_relation(self.config, actor, partner)})
                return {"status": "completed", "partner": partner,
                        "response": response, "delayed": True}
            peers = writer.query(
                "SELECT CASE WHEN a=? THEN b ELSE a END FROM campus_edges "
                "WHERE a=? OR b=? ORDER BY 1", (actor, actor, actor))
            if not peers:
                if period:
                    return rejected("no_peer_edge")
                self.event(writer, day, actor, "peer", "rejected", "no_peer_edge")
                return {"status": "rejected", "reason": "no_peer_edge"}
            recent = writer.query(
                "SELECT partner,response FROM campus_peer_invitations "
                "WHERE actor=? AND day>=? AND day<? AND response IN ('rejected','timeout')",
                (actor, day - 2, day))
            excluded = {partner for partner, _ in recent}
            peers = [row for row in peers if row[0] not in excluded]
            if not peers:
                if period:
                    return rejected("invitation_cooldown")
                self.event(writer, day, actor, "peer", "rejected", "invitation_cooldown")
                return {"status": "rejected", "reason": "invitation_cooldown"}
            partner = peers[int(unit(self.config.seed, "peer_partner", day, actor)
                                * len(peers))][0]
            if network_settings(self.config)["topology"] == "campus":
                own = json.loads(writer.query("SELECT body FROM campus_students WHERE id=?", (actor,))[0][0])
                partner = choose_partner(self.config, day, actor, [row[0] for row in peers],
                                         own["long_term_memory"]["partners"])
            rows = writer.query("SELECT body FROM campus_students WHERE id=?", (partner,),
                                max_rows=1)
            partner_state = json.loads(rows[0][0])
            relation = network_relation(self.config, actor, partner)
            response = peer_response(self.config.seed, day, actor, partner, partner_state, relation)
            actor_state = json.loads(writer.query(
                "SELECT body FROM campus_students WHERE id=?", (actor,), max_rows=1)[0][0])
            if period:
                actor_state["peer_attempt_day"] = day
            update_long_term_memory(actor_state,
                {"day": day, "action": "peer_invitation", "partner": partner,
                 "response": response})
            update_long_term_memory(partner_state,
                                    {"day": day, "action": "peer_response", "partner": actor,
                                     "response": response})
            writer.execute("UPDATE campus_students SET body=? WHERE id=?", (dumps(actor_state), actor))
            writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                           (dumps(partner_state), partner))
            writer.execute("INSERT INTO campus_peer_invitations VALUES(?,?,?,?)",
                           (day, actor, partner, response))
            basis = "partner_state_availability_v2"
            self.event(writer, day, actor, "peer_invitation", "completed",
                       detail={"partner": partner, "response": response, "basis": basis,
                               "relationship_type": relation})
            self.event(writer, day, partner, "peer_response", response,
                       detail={"inviter": actor, "partner": partner, "basis": basis,
                               "relationship_type": relation})
            if response != "accepted":
                self.event(writer, day, actor, "peer", "rejected", response,
                           detail={"partner": partner, "partner_response": response,
                                   "response_reason": ("partner_unavailable" if response == "rejected"
                                                       else "no_reply_before_deadline"),
                                   **({"period": self.current_period}
                                      if self.current_period else {})})
            return {"status": "completed" if response == "accepted" else "rejected",
                    "partner": partner, "response": response,
                    "reason": response if response != "accepted" else None}

        result = self.store.transaction(write)
        return ActionResult(result["status"], result)

    def act(self, scope, target, action, args=None):
        day, actor = scope.moment.time, scope.actor
        args = args or {}
        if target.key != actor:
            return ActionResult("rejected", {"reason": "wrong_actor"})
        if action == "peer":
            invitation = self.peer_invite(scope, target)
            if invitation.status != "completed":
                return invitation
        if action == "peer" and self.config.driver == "llm":
            turns = _dialogue(json.dumps({"turns": args.get("turns")}), actor,
                              args.get("partner"))
            if not isinstance(args.get("usage"), dict) or not isinstance(
                    args.get("prompt_version"), str):
                raise ValueError("peer dialogue metadata is missing")
        def write(writer):
            rows = writer.query("SELECT body FROM campus_students WHERE id=?", (actor,), max_rows=1)
            if not rows:
                return {"status": "rejected", "reason": "unknown_actor"}
            state = json.loads(rows[0][0])
            period = self.current_period if self.config.periods_per_day == 3 else None
            if period:
                already = any(json.loads(detail).get("period") == period
                              for (detail,) in writer.iter_query(
                    "SELECT detail FROM campus_events WHERE day=? AND actor=? "
                    "AND action IN ('attend','rest','peer','request','accept_support')",
                    (day, actor)))
                if already:
                    return {"status": "rejected", "reason": "period_already_used"}
                service_open = day % policy_components(self.config)["service"]["open_every"] == 0
                head = writer.query(
                    "SELECT actor FROM campus_queue ORDER BY requested_day,ordinal LIMIT 1")
                used = writer.query("SELECT used FROM campus_service_usage WHERE day=?", (day,))
                remaining = min(self.available_slots(writer, day),
                                policy_components(self.config)["service"]["capacity"]) - (
                    used[0][0] if used else 0) - self.follow_up_slots_used(writer, day)
                available_actions = period_available_actions(
                    state, day, period, self.config,
                    {"open": service_open, "queue_turn": bool(head and head[0][0] == actor),
                     "slots_remaining": max(0, remaining)})
                if action == "peer" and state.get("peer_attempt_day") == day:
                    invitation = writer.query(
                        "SELECT response FROM campus_peer_invitations WHERE day=? AND actor=?",
                        (day, actor), max_rows=1)
                    if (invitation and invitation[0][0] == "accepted"
                            and "peer" not in available_actions):
                        available_actions.append("peer")
                if action not in available_actions:
                    self.event(writer, day, actor, action, "rejected", "period_unavailable",
                               {"period": period})
                    return {"status": "rejected", "reason": "period_unavailable"}
            before = {key: state[key] for key in ("stress", "mood", "recovery", "connection",
                                                   "academic_engagement", "self_efficacy",
                                                   "belonging", "help_seeking_belief", "social_avoidance")}
            reason = None
            if (action == "attend" and self.config.scenario == "school_refusal"
                    and state["school_refusal_avoid_today"]):
                reason = "school_refusal_avoidance"
            if action == "request" and state["pending_day"] is not None:
                reason = "already_pending"
            if action == "request" and state["supported"]:
                reason = "already_supported"
            if action == "request" and period and state.get("service_attempt_day") == day:
                reason = "service_attempt_today"
            open_every = policy_components(self.config)["service"]["open_every"]
            if action == "request" and day % open_every != 0:
                reason = "service_closed"
            if (self.config.driver == "llm" and action == "request"
                    and not policy_context(self.config, state, day)["request_available_today"]):
                reason = "policy_unavailable"
            if action == "accept_support":
                first = writer.query("SELECT actor FROM campus_queue ORDER BY requested_day,ordinal LIMIT 1")
                used = writer.query("SELECT used FROM campus_service_usage WHERE day=?", (day,))
                assigned_staff = self.next_staff(writer, day)
                if state["pending_day"] is None:
                    reason = "no_pending_request"
                elif period and state.get("service_attempt_day") == day:
                    reason = "service_attempt_today"
                elif day % open_every != 0:
                    reason = "service_closed"
                elif not first or first[0][0] != actor:
                    reason = "queue_turn"
                elif (assigned_staff is None
                      or (used[0][0] if used else 0) + self.follow_up_slots_used(writer, day)
                      >= min(self.available_slots(writer, day),
                             policy_components(self.config)["service"]["capacity"])):
                    reason = "capacity_full"
            if action == "peer":
                peers = writer.query(
                    "SELECT CASE WHEN a=? THEN b ELSE a END FROM campus_edges "
                    "WHERE a=? OR b=? ORDER BY 1", (actor, actor, actor))
                if not peers:
                    reason = "no_peer_edge"
            if action == "attend":
                schedule = campus_calendar(self.config.seed, day, actor, self.config.class_size, self.config.network_config)["course"]
                context = {key: schedule[key] for key in ("course_id", "venue", "section")}
                bookings = writer.query(
                    "SELECT COUNT(*) FROM campus_venue_bookings "
                    "WHERE day=? AND venue=? AND slot=? AND activity=?",
                    (day, schedule["venue"], schedule["slot"],
                     schedule["course_id"]))[0][0]
                conflict = writer.query(
                    "SELECT 1 FROM campus_venue_bookings WHERE day=? AND actor=? AND slot=?",
                    (day, actor, schedule["slot"]), max_rows=1)
                if not schedule["open"]:
                    reason = "course_closed"
                elif conflict:
                    reason = "schedule_conflict"
                elif bookings >= schedule["capacity"]:
                    reason = "capacity_full"
            if reason:
                detail = ({"context": context, "schedule": schedule,
                           "booked_slots": bookings} if action == "attend" else None)
                self.event(writer, day, actor, action, "rejected", reason,
                           {**(detail or {}), "period": period} if period else detail)
                return {"status": "rejected", "reason": reason}
            if period and action in {"request", "accept_support"}:
                state["service_attempt_day"] = day
            if action == "request":
                ordinal = writer.query("SELECT COALESCE(MAX(ordinal),0)+1 FROM campus_queue")[0][0]
                writer.execute("INSERT INTO campus_queue VALUES(?,?,?)", (actor, day, ordinal))
                state["pending_day"] = day
                state["ever_requested"] = True
                state["help_seeking_belief"] = clamp(state["help_seeking_belief"] + 0.04)
            elif action == "accept_support":
                wait = day - state["pending_day"]
                state["pending_day"] = None
                state["wait_days"] += 1 if wait else 0
                state["supported"] = True
                state["ever_supported"] = True
                state["supported_day"] = day
                state["stress"] = clamp(state["stress"] - mechanism_parameters(self.config)["support_stress_relief"])
                state["mood"] = clamp(state["mood"] + 0.04 * (1 - state["mood"]))
                writer.execute("DELETE FROM campus_queue WHERE actor=?", (actor,))
                writer.execute("INSERT INTO campus_service_usage VALUES(?,1) ON CONFLICT(day) DO UPDATE SET used=used+1", (day,))
            elif action == "rest":
                state["recovery"] = clamp(state["recovery"] + 0.09)
                state["stress"] = clamp(state["stress"] - mechanism_parameters(self.config)["rest_stress_relief"])
                state["mood"] = clamp(state["mood"] + 0.015 * (1 - state["mood"]))
            elif action == "peer":
                invitation = writer.query(
                    "SELECT partner,response FROM campus_peer_invitations WHERE day=? AND actor=?",
                    (day, actor), max_rows=1)
                partner = invitation[0][0]
                if self.config.driver == "llm" and args.get("partner") != partner:
                    raise ValueError("peer dialogue partner does not match selected partner")
                partner_rows = writer.query("SELECT body FROM campus_students WHERE id=?",
                                            (partner,), max_rows=1)
                partner_state = json.loads(partner_rows[0][0])
                relationship = record_peer_contact(self.config, writer, day, actor, partner, emit=self.event)
                # Familiar contacts retain value, with decreasing marginal benefit.
                social_gain = 1 / relationship["contacts"]**0.5
                state["connection"] = clamp(state["connection"] +
                    mechanism_parameters(self.config)["peer_connection_gain"] * social_gain * (1 - state["connection"]))
                state["mood"] = clamp(state["mood"] +
                                       0.02 * social_gain * (1 - state["mood"]))
                state["belonging"] = clamp(state["belonging"] +
                                            0.025 * social_gain * (1 - state["belonging"]))
                # Avoidance is updated once, by update_long_term_state below.
            elif action == "attend":
                writer.execute("INSERT INTO campus_venue_bookings VALUES(?,?,?,?,?)",
                               (day, actor, schedule["venue"], schedule["slot"],
                                schedule["course_id"]))
                state["willingness"] = clamp(state["willingness"] + 0.005)
                state["academic_engagement"] = clamp(state["academic_engagement"] + 0.012)
                state["self_efficacy"] = clamp(state["self_efficacy"] + 0.006)
            else:
                reason = "unknown_action"
                self.event(writer, day, actor, action, "rejected", reason)
                return {"status": "rejected", "reason": reason}
            update_long_term_state(state, action=action, outcome="completed", day=day)
            writer.execute("UPDATE campus_students SET body=? WHERE id=?", (dumps(state), actor))
            if action == "peer":
                partner_before = {key: partner_state[key] for key in ("connection", "mood")}
                partner_state["connection"] = clamp(partner_state["connection"] +
                    0.02 * social_gain * (1 - partner_state["connection"]))
                partner_state["mood"] = clamp(partner_state["mood"] +
                    0.01 * social_gain * (1 - partner_state["mood"]))
                writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                               (dumps(partner_state), partner))
            classmate = None
            if action == "attend":
                context = academic_context(self.config.seed, day, actor, self.config.class_size)
                arrivals = writer.query(
                    "SELECT actor,context FROM campus_interactions "
                    "WHERE day=? AND interaction='class_attendance' ORDER BY actor", (day,))
                classmates = [sid for sid, encoded in arrivals
                              if sid != actor and json.loads(encoded) == context]
                if classmates:
                    classmate = classmates[int(unit(self.config.seed, "classmate", day, actor)
                                              * len(classmates))]
            detail = ({"wait_days": wait, "staff_id": assigned_staff,
                       "service_kind": "nonclinical_student_advising"}
                      if action == "accept_support" else
                      {"partner": partner,
                       "turns": turns if self.config.driver == "llm" else
                           self.language.peer_dialogue(
                               seed=self.config.seed, day=day, actor=actor, partner=partner,
                               actor_state=state, partner_state=partner_state,
                               shared_memory=memory_context(
                                   state.get("social_memory", []), day)),
                       "backend": "llm" if self.config.driver == "llm" else self.language.backend,
                       **({"provider": self.config.model_provider,
                           "model": self.config.model_id,
                           "prompt_version": args["prompt_version"],
                           "usage": args["usage"]} if self.config.driver == "llm" else {})}
                      if action == "peer" else
                      {"context": academic_context(self.config.seed, day, actor, self.config.class_size),
                       "classmate": classmate,
                       "contact_rule": "same_course_prior_attendance_v1",
                       "schedule": schedule}
                      if action == "attend" else None)
            if action == "peer":
                detail["partner_response"] = "accepted"
                detail["delayed_response"] = bool(writer.query(
                    "SELECT 1 FROM campus_peer_response_queue "
                    "WHERE day=? AND actor=? AND partner=? AND response='accepted'",
                    (day, actor, partner), max_rows=1))
                detail["response_basis"] = "partner_edge_and_dialogue_completed_v1"
                detail["partner_state_before"] = {
                    key: partner_state[key] for key in ("mood", "connection", "stress")}
                detail["relationship"] = relationship
            memory = {"day": day, "action": action, "status": "completed"}
            if action == "peer":
                memory["partner"] = partner
                self.remember_social(state, {"day": day, "partner": partner, "action": "peer"})
                self.remember_social(partner_state, {"day": day, "partner": actor, "action": "peer"})
                update_long_term_memory(partner_state,
                                        {"day": day, "action": "peer", "partner": actor})
                writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                               (dumps(partner_state), partner))
            self.remember(state, memory)
            group_detail = None
            residence_detail = None
            if action == "attend":
                context = academic_context(self.config.seed, day, actor, self.config.class_size)
                ordinal = writer.query(
                    "SELECT COALESCE(MAX(ordinal),0)+1 FROM campus_interactions")[0][0]
                writer.execute("INSERT INTO campus_interactions VALUES(?,?,?,?,?,?)",
                               (ordinal, day, actor, classmate, "class_attendance", dumps(context)))
                prior = writer.query(
                    "SELECT actor,context FROM campus_interactions "
                    "WHERE day=? AND interaction='class_attendance' AND actor!=? ORDER BY ordinal",
                    (day, actor))
                group = [sid for sid, encoded in prior if json.loads(encoded) == context]
                if len(group) == 2:
                    participants = [*group, actor]
                    group_detail = {"participants": participants, "context": context,
                                    "trigger": "third_same_course_arrival_v1"}
                    writer.execute("INSERT INTO campus_interactions VALUES(?,?,?,?,?,?)",
                                   (ordinal + 1, day, actor, None, "study_group",
                                    dumps(group_detail)))
                if classmate:
                    partner_rows = writer.query("SELECT body FROM campus_students WHERE id=?",
                                                (classmate,), max_rows=1)
                    partner_state = json.loads(partner_rows[0][0])
                    partner_state["connection"] = clamp(partner_state["connection"] + 0.004)
                    writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                                   (dumps(partner_state), classmate))
            elif action == "rest" and (not period or period == "evening"):
                residence = campus_calendar(self.config.seed, day, actor, self.config.class_size, self.config.network_config)["residence"]
                arrivals = writer.query(
                    "SELECT actor,context FROM campus_interactions "
                    "WHERE day=? AND interaction='residence_presence' ORDER BY ordinal", (day,))
                roommates = [sid for sid, encoded in arrivals
                             if sid != actor and json.loads(encoded).get("venue") == residence["venue"]]
                ordinal = writer.query(
                    "SELECT COALESCE(MAX(ordinal),0)+1 FROM campus_interactions")[0][0]
                writer.execute("INSERT INTO campus_interactions VALUES(?,?,?,?,?,?)",
                               (ordinal, day, actor, None, "residence_presence",
                                dumps(residence_context(actor, network_settings(self.config)["dorm_size"]))))
                residence_detail = {"context": residence_context(actor, network_settings(self.config)["dorm_size"]), "roommates": roommates,
                                    "trigger": "shared_residence_presence_v1"}
            writer.execute("UPDATE campus_students SET body=? WHERE id=?", (dumps(state), actor))
            if action == "peer":
                feedback = {key: round(state[key] - before[key], 6)
                            for key in before if state[key] != before[key]}
                for key, value in partner_before.items():
                    feedback[f"partner_{key}_delta"] = round(partner_state[key] - value, 6)
            else:
                feedback = {key: round(state[key] - before[key], 6)
                            for key in before if state[key] != before[key]}
            if detail is None:
                detail = {}
            if period:
                detail["period"] = period
            if residence_detail is not None:
                detail.update(residence_detail)
            detail["feedback"] = feedback
            self.event(writer, day, actor, action, "completed",
                       detail=detail)
            if (self.config.driver == "rule" and action == "accept_support"
                    and (wait >= 3 or state["missed_course_streak"] >= 2)):
                referral = {"student_id": actor, "staff_id": assigned_staff,
                            "service": "professional_counseling",
                            "basis": ("long_wait_and_observed_absence" if wait >= 3
                                      and state["missed_course_streak"] >= 2 else
                                      "long_wait" if wait >= 3 else "observed_absence"),
                            "outcome": "information_offered_only"}
                self.event(writer, day, assigned_staff, "professional_referral_offer",
                           "offered", detail=referral)
                self.event(writer, day, actor, "referral_information", "received",
                           detail=referral)
            if group_detail is not None:
                self.event(writer, day, actor, "study_group", "completed",
                           detail=group_detail)
            return {"status": "completed", "action": action}
        result = self.store.transaction(write)
        return ActionResult(result["status"], result)

    def social_round(self, day):
        """Record one social choice per student and a class ballot on day five."""
        def write(writer):
            students = [json.loads(body) for (body,) in writer.iter_query(
                "SELECT body FROM campus_students ORDER BY id")]
            decisions = (social_actions.accepted_decisions(writer, day, students)
                         if social_actions.enabled(self.config) else {})
            if decisions and writer.query(
                    "SELECT 1 FROM campus_events WHERE day=? AND action='social_choice'", (day,)):
                counts = {choice: count for choice, count in writer.query(
                    "SELECT status,COUNT(*) FROM campus_events WHERE day=? AND action='social_choice' GROUP BY status", (day,))}
                return {"social_choices": sum(counts.values()), **counts}
            by_class = {}
            for student in students:
                by_class.setdefault(student["class_id"], []).append(student)
            counts = {"cooperate": 0, "compete": 0, "undermine": 0}
            for group in by_class.values():
                for index, student in enumerate(group):
                    choice = (decisions[student["id"]]["choice"] if decisions else
                              social_choice(self.config.seed, day, student,
                                            self.config.competition_intervention))
                    partner = group[(index + 1) % len(group)] if len(group) > 1 else None
                    effects = apply_social_effect(student, choice)
                    writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                                   (dumps(student), student["id"]))
                    self.event(writer, day, student["id"], "social_choice", choice,
                               detail={"period": "evening",
                                       "partner": partner["id"] if partner else None,
                                       "class_id": student["class_id"],
                                       "svo_prosociality": student["svo_prosociality"],
                                       "intervention": self.config.competition_intervention,
                                       "decision_driver": self.config.specialized_driver,
                                       **({"decision_ref": f"social:{day}:{student['id']}"} if decisions else {}),
                                       "psychological_effect": effects})
                    if partner is not None:
                        impact = apply_partner_effect(partner, choice)
                        if impact is not None:
                            writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                                           (dumps(partner), partner["id"]))
                            self.event(writer, day, partner["id"], "social_impact",
                                       "supportive" if choice == "cooperate" else "harmful",
                                       detail={"period": "evening", "source": student["id"],
                                               "class_id": student["class_id"],
                                               "psychological_effect": impact})
                    counts[choice] += 1
            if day == min(5, self.config.end):
                for class_id, group in by_class.items():
                    candidates = [student["id"] for student in group[:2]]
                    votes = {candidate: 0 for candidate in candidates}
                    for student in group:
                        candidate = (decisions[student["id"]]["vote"] if decisions else election_candidate(
                            self.config.seed, day, student, candidates,
                            self.config.competition_intervention))
                        votes[candidate] += 1
                        self.event(writer, day, student["id"], "election_vote", "cast",
                                   detail={"period": "evening", "class_id": class_id,
                                           "candidates": candidates, "candidate": candidate,
                                           "decision_driver": self.config.specialized_driver,
                                           **({"decision_ref": f"social:{day}:{student['id']}"} if decisions else {}),
                                           "intervention": self.config.competition_intervention})
                    winner = min(candidates, key=lambda candidate: (-votes[candidate], candidate))
                    elected = next(student for student in group if student["id"] == winner)
                    elected["elected_representative"] = True
                    writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                                   (dumps(elected), winner))
                    self.event(writer, day, "t" + class_id.removeprefix("class-"),
                               "election_result", "completed",
                               detail={"period": "evening", "class_id": class_id,
                                       "candidates": candidates, "votes": votes,
                                       "winner": winner, "tie_rule": "lowest_student_id"})
            return {"social_choices": sum(counts.values()), **counts}
        return self.store.transaction(write)

    def bullying_round(self, day):
        """Expose a fixed synthetic target, then let the class teacher respond."""
        if social_actions.enabled(self.config):
            return bullying_actions.apply(self, day)
        def write(writer):
            groups = {}
            for body, in writer.iter_query("SELECT body FROM campus_students ORDER BY id"):
                student = json.loads(body)
                groups.setdefault(student["class_id"], []).append(student)
            incident_count = 0
            response_count = 0
            for class_id, group in groups.items():
                target = next((s for s in group if s["bullying_target"]), None)
                if target is None or not incident_occurs(self.config.seed, day, target):
                    continue
                aggressor = aggressor_for_class(group)
                kind = incident_type(self.config.seed, day, target["id"])
                incident_effect = apply_incident(target, kind)
                writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                               (dumps(target), target["id"]))
                self.event(writer, day, target["id"], "bullying_incident", "observed",
                           detail={"period": "evening", "class_id": class_id,
                                   "aggressor_id": aggressor, "incident_type": kind,
                                   "psychological_effect": incident_effect})
                incident_count += 1
                teacher_id = "t" + class_id.removeprefix("class-")
                strategy = self.config.bullying_teacher_strategy
                response_effect = apply_teacher_response(target, strategy, day)
                self.event(writer, day, teacher_id, "bullying_teacher_response",
                           "observed_only" if strategy == "none" else "completed",
                           detail={"period": "evening", "class_id": class_id,
                                   "student_id": target["id"], "incident_type": kind,
                                   "strategy": strategy, "basis": "observed_same_day_incident",
                                   "psychological_effect": response_effect})
                if response_effect is not None:
                    writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                                   (dumps(target), target["id"]))
                    self.event(writer, day, target["id"], "bullying_support", "received",
                               detail={"period": "evening", "teacher_id": teacher_id,
                                       "strategy": strategy,
                                       "psychological_effect": response_effect,
                                       "protection_until": target["bullying_protection_until"]})
                    response_count += 1
            return {"bullying_incidents": incident_count,
                    "bullying_interventions": response_count}
        return self.store.transaction(write)

    def family_social_round(self, day):
        """Apply one accepted choice, or the original rule choice, per student-day."""
        def write(writer):
            counts = {"connect": 0, "withdraw": 0, "status_compete": 0}
            students = [json.loads(body) for body, in writer.iter_query("SELECT body FROM campus_students ORDER BY id")]
            decisions = social_actions.accepted_decisions(writer, day, students) if social_actions.enabled(self.config) else {}
            if decisions and writer.query("SELECT 1 FROM campus_events WHERE day=? AND action='family_social_choice'", (day,)):
                counts.update(dict(writer.query("SELECT status,COUNT(*) FROM campus_events WHERE day=? "
                                                "AND action='family_social_choice' GROUP BY status", (day,))))
                return {"family_social_choices": sum(counts.values()), **counts}
            for student in students:
                sid = student["id"]
                choice = decisions[sid]["choice"] if decisions else social_decision(self.config.seed, day, student)
                before = {key: student[key] for key in
                          ("family_pressure", "economic_vulnerability", "self_esteem",
                           "social_comparison", "stress")}
                effects = apply_social_decision(student, choice)
                writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                               (dumps(student), sid))
                self.event(writer, day, sid, "family_social_choice", choice,
                           detail={"period": "evening", "decision_state": before,
                                   "decision_driver": self.config.specialized_driver,
                                   **({"decision_ref": f"family_economic_pressure:{day}:{sid}"} if decisions else {}),
                                   "psychological_effect": effects})
                counts[choice] += 1
            return {"family_social_choices": sum(counts.values()), **counts}
        return self.store.transaction(write)

    def romantic_round(self, day):
        """Give each eligible student one scheduled, consent-bound interest event."""
        if social_actions.enabled(self.config):
            return romantic_actions.apply_copings(self, day)
        def write(writer):
            counts = {"accepted": 0, "rejected": 0}
            for sid, body in writer.iter_query("SELECT id,body FROM campus_students ORDER BY id"):
                student = json.loads(body)
                recover_affect(student)
                partner = student["romantic_partner_id"]
                if partner is not None and student["romantic_interest_day"] == day:
                    self.event(writer, day, sid, "romantic_interest", "expressed",
                               detail={"period": "evening", "partner_id": partner,
                                       "one_time": True})
                    result = response(self.config.seed, sid, partner,
                                      self.config.romantic_rejection_probability)
                    self.event(writer, day, partner, "romantic_response", result,
                               detail={"period": "evening", "initiator_id": sid,
                                       "consent_rule": "independent_matched_draw"})
                    effect = apply_outcome(student, result)
                    self.event(writer, day, sid, "romantic_outcome", result,
                               detail={"period": "evening", "partner_id": partner,
                                       "rejection_sensitivity": student["rejection_sensitivity"],
                                       "psychological_effect": effect})
                    counts[result] += 1
                    if result == "rejected":
                        choice = coping_decision(self.config.seed, day, student)
                        coping_effect = apply_coping(student, choice)
                        self.event(writer, day, sid, "romantic_coping", choice,
                                   detail={"period": "evening", "partner_id": partner,
                                           "psychological_effect": coping_effect,
                                           "support_not_assumed": choice == "seek_support"})
                writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                               (dumps(student), sid))
            return {"romantic_interests": sum(counts.values()), **counts}
        return self.store.transaction(write)

    def peer_pressure_round(self, day):
        """Record a matched peer norm signal and one response per student daily."""
        def write(writer):
            students = [(sid, json.loads(body)) for sid, body in writer.iter_query(
                "SELECT id,body FROM campus_students ORDER BY id")]
            classes = {}
            for sid, student in students:
                classes.setdefault(student["class_id"], []).append(sid)
            decisions = (social_actions.accepted_decisions(writer, day, [student for _, student in students])
                         if social_actions.enabled(self.config) else {})
            if decisions and writer.query(
                    "SELECT 1 FROM campus_events WHERE day=? AND action='peer_pressure_choice'", (day,)):
                counts = dict(writer.query("SELECT status,COUNT(*) FROM campus_events "
                                           "WHERE day=? AND action='peer_pressure_choice' GROUP BY status", (day,)))
                return {"peer_pressure_choices": sum(counts.values()), **counts}
            counts = {name: 0 for name in
                      ("conform_risky", "resist", "withdraw", "no_pressure")}
            for sid, student in students:
                offer = peer_offer(self.config, day, sid, classes[student["class_id"]])
                peer_id, signal = offer["peer_id"], offer["pressure_signal"]
                self.event(writer, day, sid, "peer_pressure_exposure",
                           "exposed" if signal else "none",
                           detail={"period": "evening", "peer_id": peer_id,
                                   "pressure_signal": signal,
                                   "context": "skip_optional_study_activity",
                                   "source_kind": "synthetic_peer_norm"})
                choice = (decisions[sid]["choice"] if decisions else
                          choose_response(self.config.seed, day, student, signal))
                before = {key: student[key] for key in
                          ("evaluation_fear", "self_esteem", "stress", "mood",
                           "social_avoidance")}
                effect = apply_response(student, choice, signal)
                self.event(writer, day, sid, "peer_pressure_choice", choice,
                           detail={"period": "evening", "peer_id": peer_id,
                                   "pressure_signal": signal, "decision_state": before,
                                   "risk_context": "skip_optional_study_activity",
                                   "decision_driver": self.config.specialized_driver,
                                   "decision_source": self.config.specialized_driver if signal else "not_applicable",
                                   **({"decision_ref": f"peer_pressure:{day}:{sid}"} if decisions and signal else {}),
                                   "psychological_effect": effect})
                writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                               (dumps(student), sid))
                counts[choice] += 1
            return {"peer_pressure_choices": len(students), **counts}
        return self.store.transaction(write)

    def rumor_round(self, day):
        """Spread an anonymous signal along observed same-class peer links."""
        def write(writer):
            students = [(sid, json.loads(body)) for sid, body in writer.iter_query(
                "SELECT id,body FROM campus_students ORDER BY id")]
            offers = rumor_offers(writer, self.config, day)
            decisions = (social_actions.accepted_decisions(writer, day, [student for _, student in students])
                         if social_actions.enabled(self.config) else {})
            if decisions and writer.query(
                    "SELECT 1 FROM campus_events WHERE day=? AND action='rumor_response'", (day,)):
                counts = dict(writer.query("SELECT status,COUNT(*) FROM campus_events "
                                           "WHERE day=? AND action='rumor_response' AND status!='none' GROUP BY status", (day,)))
                return {"rumor_exposed": sum(counts.values()), **counts}
            counts = {name: 0 for name in ("share", "correct", "ignore")}
            for sid, student in students:
                source = offers[sid]["source_peer_id"]
                target = offers[sid]["target_id"]
                exposed = source is not None
                relationship = None
                if exposed and source != sid:
                    left, right = sorted((sid, source))
                    rows = writer.query(
                        "SELECT strength FROM campus_relationships WHERE a=? AND b=?",
                        (left, right), max_rows=1)
                    if rows:
                        before = rows[0][0]
                        after = clamp(before - 0.02 * self.config.rumor_spread_level)
                        writer.execute(
                            "UPDATE campus_relationships SET strength=? WHERE a=? AND b=?",
                            (after, left, right))
                        relationship = {"before": before, "after": after}
                self.event(writer, day, sid, "rumor_exposure",
                           "seen" if exposed else "none",
                           detail={"period": "evening", "source_peer_id": source,
                                   "target_id": target,
                                   "signal": "anonymous_synthetic_rumor",
                                   "relationship_effect": relationship})
                correction_sources = offers[sid].get("correction_sources", [])
                if correction_sources:
                    correction_refs = [f"event:{ordinal}" for ordinal, actor in writer.query(
                        "SELECT ordinal,actor FROM campus_events WHERE day=? AND action='rumor_response' AND status='correct'",
                        (day - 1,)) if actor in correction_sources]
                    self.event(writer, day, sid, "rumor_correction_received", "completed",
                               detail={"sources": correction_sources, "source_day": day - 1,
                                       "source_refs": correction_refs,
                                       "basis": "prior_recorded_correction_on_contact_edge"})
                if decisions:
                    response = decisions[sid]["choice"]
                else:
                    response = ("share" if day == 1 and source == sid else
                                rumor_response(self.config.seed, day, student,
                                               self.config.rumor_spread_level * (0.5 if correction_sources else 1))
                                if exposed else "none")
                if exposed:
                    counts[response] += 1
                student["rumor_shared_day"] = day if response == "share" else 0
                student["rumor_corrected_day"] = day if response == "correct" else 0
                reach = (offers[sid]["class_reach"]
                         if day > 1 and target == sid else 0)
                effect = apply_rumor_effect(student, exposed=exposed,
                                            target=target == sid,
                                            response=response, reach=reach)
                self.event(writer, day, sid, "rumor_response", response,
                           detail={"period": "evening", "source_peer_id": source,
                                   "target_id": target, "class_reach": offers[sid]["class_reach"],
                                   "decision_driver": self.config.specialized_driver,
                                   "decision_source": self.config.specialized_driver if exposed else "not_applicable",
                                   **({"decision_ref": f"rumor_spread:{day}:{sid}"} if decisions and exposed else {}),
                                   "psychological_effect": effect})
                writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                               (dumps(student), sid))
            return {"rumor_exposed": sum(offer["source_peer_id"] is not None for offer in offers.values()), **counts}
        return self.store.transaction(write)

    def school_refusal_prepare(self, day):
        """Use observed prior absence to offer attendance support before decisions."""
        def write(writer):
            students = [(sid, json.loads(body)) for sid, body in writer.iter_query(
                "SELECT id,body FROM campus_students ORDER BY id")]
            prior_absent = {sid for sid, in writer.iter_query(
                "SELECT actor FROM campus_events WHERE day=? AND action='course_absence'",
                (day - 1,))}
            selected = {}
            if self.config.school_refusal_strategy != "none":
                for teacher_id, body in writer.iter_query(
                        "SELECT id,body FROM campus_teachers ORDER BY id"):
                    class_id = json.loads(body)["class_id"]
                    candidates = [student for sid, student in students
                                  if sid in prior_absent and student["class_id"] == class_id]
                    if candidates:
                        student = min(candidates, key=lambda row: (
                            -row["missed_course_streak"], row["id"]))
                        accepted = (self.config.school_refusal_strategy == "teacher_peer_plan"
                                    and accepts_peer_offer(self.config.seed, day, teacher_id,
                                                           student["id"]))
                        selected[student["id"]] = (teacher_id, accepted)
                        self.event(writer, day, teacher_id, "school_refusal_intervention",
                                   "offered", detail={"student_id": student["id"],
                                   "class_id": class_id,
                                   "strategy": self.config.school_refusal_strategy,
                                   "basis": "observed_prior_course_absence",
                                   "period": "morning"})
                        if self.config.school_refusal_strategy == "teacher_peer_plan":
                            self.event(writer, day, student["id"],
                                       "school_refusal_peer_offer",
                                       "accepted" if accepted else "declined",
                                       detail={"teacher_id": teacher_id,
                                               "class_id": class_id,
                                               "period": "morning",
                                               "support_not_assumed": not accepted})
            opportunities = 0
            avoided = 0
            for sid, student in students:
                intervention = sid in selected
                peer_accepted = selected[sid][1] if intervention else False
                update_state(student, prior_absence=sid in prior_absent,
                             intervention=intervention, peer_accepted=peer_accepted)
                course = campus_calendar(self.config.seed, day, sid, self.config.class_size, self.config.network_config)["course"]
                student["school_refusal_avoidance_probability"] = avoidance_probability(student)
                student["school_refusal_avoid_today"] = (
                    course["open"] and avoids_class(self.config.seed, day, student))
                if course["open"]:
                    opportunities += 1
                    avoided += student["school_refusal_avoid_today"]
                    self.event(writer, day, sid, "school_refusal_avoidance",
                               "avoided" if student["school_refusal_avoid_today"]
                               else "available", detail={
                                   "course_id": course["course_id"],
                                   "period": "morning",
                                   "probability": student["school_refusal_avoidance_probability"],
                                   "prior_absence": sid in prior_absent,
                                   "observed_absence_streak": student["missed_course_streak"]})
                writer.execute("UPDATE campus_students SET body=? WHERE id=?",
                               (dumps(student), sid))
            return {"course_opportunities": opportunities, "avoidance_choices": avoided,
                    "interventions": len(selected)}
        return self.store.transaction(write)

    def settle(self, day, load):
        def write(writer):
            usage = writer.query("SELECT used FROM campus_service_usage WHERE day=?", (day,))
            served = usage[0][0] if usage else 0
            available = self.available_slots(writer, day)
            if served + self.follow_up_slots_used(writer, day) > available:
                raise ValueError("staff usage exceeds registered staff slots")
            follow_up = policy_components(self.config)["follow_up"]
            follow_used = self.follow_up_slots_used(writer, day)
            if follow_up["enabled"] and self.config.driver == "rule":
                candidates = []
                for sid, body in writer.iter_query("SELECT id,body FROM campus_students"):
                    state = json.loads(body)
                    due = (state["supported_day"] is not None
                           and not state["follow_up_sent"]
                           and day - state["supported_day"] >= follow_up["days_after_support"])
                    if due:
                        candidates.append((state["supported_day"], sid, state))
                for _, sid, state in sorted(candidates):
                    if served + follow_used >= available:
                        break
                    assigned_staff = self.next_staff(writer, day)
                    if assigned_staff is None:
                        break
                    state["follow_up_sent"] = True
                    state["stress"] = clamp(state["stress"] - 0.04)
                    state["mood"] = clamp(state["mood"] + 0.03 * (1 - state["mood"]))
                    self.remember(state, {"day": day, "action": "staff_follow_up", "status": "completed"})
                    writer.execute("UPDATE campus_students SET body=? WHERE id=?", (dumps(state), sid))
                    follow_used += 1
                    self.event(writer, day, sid, "staff_follow_up", "completed",
                               detail={"days_after_support": follow_up["days_after_support"],
                                       "service_slot": served + follow_used,
                                       "staff_id": assigned_staff})
                if follow_used != self.follow_up_slots_used(writer, day):
                    writer.execute("INSERT INTO campus_follow_up_usage VALUES(?,?) ON CONFLICT(day) DO UPDATE SET used=?",
                                   (day, follow_used, follow_used))
            states = []
            before_states = []
            missed_courses = 0
            for actor, body in list(writer.iter_query("SELECT id,body FROM campus_students ORDER BY id")):
                state = json.loads(body)
                before_states.append(state.copy())
                course = campus_calendar(self.config.seed, day, actor, self.config.class_size, self.config.network_config)["course"]
                absence_streak = state.get("missed_course_streak", 0)
                if course["open"]:
                    present = writer.query(
                        "SELECT 1 FROM campus_venue_bookings WHERE day=? AND actor=? "
                        "AND activity=?", (day, actor, course["course_id"]), max_rows=1)
                    if present:
                        absence_streak = 0
                    else:
                        absence_streak += 1
                        missed_courses += 1
                        self.event(writer, day, actor, "course_absence", "completed",
                                   detail={"course_id": course["course_id"],
                                           "missed_course_streak": absence_streak,
                                           "venue": course["venue"]})
                        update_long_term_memory(state, {"day": day, "action": "course_absence",
                                                        "event_type": "academic_setback",
                                                        "impact": 0.22})
                state["missed_course_streak"] = absence_streak
                if state["pending_day"] is not None and day > state["pending_day"]:
                    state["wait_days"] += 1
                state["stress"] = next_stress(state["stress"], state["recovery"],
                                               load, state["supported"])
                state["mood"] = next_mood(state["mood"], state["stress"],
                                          state["recovery"], state["connection"] >= 0.3)
                state["recovery"] = clamp(state["recovery"] - 0.025)
                state["connection"] = clamp(state["connection"] - 0.012)
                state["academic_engagement"] = clamp(state["academic_engagement"] +
                                                      (0.004 if state["recent_events"] and
                                                       state["recent_events"][-1].get("action") == "attend" else -0.003))
                state["self_efficacy"] = clamp(state["self_efficacy"] +
                                                (0.002 if state["academic_engagement"] >= 0.5 else -0.002))
                state["belonging"] = clamp(state["belonging"] +
                                            (0.003 * (1 - state["belonging"])
                                             if state["connection"] >= 0.3 else -0.004))
                state["help_seeking_belief"] = clamp(state["help_seeking_belief"] +
                                                      (0.004 if state["supported"] else -0.001))
                state["social_avoidance"] = clamp(state["social_avoidance"] +
                                                   (0.004 * (1 - state["social_avoidance"])
                                                    if state["connection"] < 0.3
                                                    else -0.002 * state["social_avoidance"]))
                # Actions already applied their state effects when executed.
                # Only a newly observed absence needs an additional update here.
                if course["open"] and not present:
                    update_long_term_state(state, action="course_absence",
                                           outcome="completed", day=day)
                state["low_streak"] = state["low_streak"] + 1 if state["connection"] < 0.3 else 0
                decay_long_term_memory(state, day)
                writer.execute("UPDATE campus_students SET body=? WHERE id=?", (dumps(state), actor))
                self.event(writer, day, actor, "student_state", "completed", detail={
                    "phase": "end_of_day_v1", "stress": state["stress"],
                    "mood": state["mood"], "connection": state["connection"],
                    "academic_engagement": state["academic_engagement"],
                    "self_efficacy": state["self_efficacy"],
                    "belonging": state["belonging"],
                    "help_seeking_belief": state["help_seeking_belief"],
                    "social_avoidance": state["social_avoidance"],
                    "memory_action_counts": state["long_term_memory"]["action_counts"],
                    "memory_partner_traces": state["long_term_memory"]["partners"],
                    "missed_course_streak": state["missed_course_streak"],
                    "supported": state["supported"],
                    **({"teacher_trust": state["teacher_trust"]} if "teacher_trust" in state else {}),
                    **({"self_esteem": state["self_esteem"], "safety": state["safety"],
                        "bullying_target": state["bullying_target"]}
                       if self.config.scenario == "school_bullying" else {}),
                    **(value_dimensions(state) if self.config.bullying_value_study
                       and state["bullying_target"] else {}),
                    **({"family_pressure": state["family_pressure"],
                        "economic_vulnerability": state["economic_vulnerability"],
                        "social_comparison": state["social_comparison"],
                        "self_esteem": state["self_esteem"]}
                       if self.config.scenario == "family_economic_pressure" else {}),
                    **({"self_esteem": state["self_esteem"],
                        "positive_affect": state["positive_affect"],
                        "negative_affect": state["negative_affect"],
                        "rejection_sensitivity": state["rejection_sensitivity"]}
                       if self.config.scenario == "romantic_rejection" else {}),
                    **({"school_anxiety": state["school_anxiety"],
                        "low_mood": state["low_mood"],
                        "school_refusal_avoid_today": state["school_refusal_avoid_today"],
                        "school_refusal_avoidance_probability":
                            state["school_refusal_avoidance_probability"]}
                       if self.config.scenario == "school_refusal" else {}),
                    **({"evaluation_fear": state["evaluation_fear"],
                        "self_esteem": state["self_esteem"]}
                       if self.config.scenario == "peer_pressure" else {}),
                    **({"trust": state["trust"], "loneliness": state["loneliness"],
                        "self_esteem": state["self_esteem"]}
                       if self.config.scenario == "rumor_spread" else {})})
                states.append(state)
            rel_decay = 0
            for left, right, strength, first_day, last_day, contacts, relation_kind in writer.iter_query(
                    "SELECT a,b,strength,first_day,last_day,contacts,relationship_type FROM campus_relationships"):
                network = network_settings(self.config)
                if network["topology"] == "campus" and last_day is not None:
                    if day - last_day == network["estrangement_days"] and contacts >= network["formation_contacts"]:
                        self.event(writer, day, left, "relationship_estranged", "completed",
                                   detail={"partner": right, "last_contact_day": last_day,
                                           "days_without_contact": day - last_day,
                                           "basis": "no_completed_peer_contact"})
                    if day > last_day + 1:
                        updated = clamp(strength - network["daily_decay"])
                        if updated != strength:
                            rel_decay += 1
                            writer.execute("UPDATE campus_relationships SET strength=? WHERE a=? AND b=?",
                                           (updated, left, right))
                            self.event(writer, day, left, "relationship_decay", "completed",
                                       detail={"partner": right, "before": strength, "after": updated,
                                               "last_contact_day": last_day, "basis": "inactivity"})
                    continue
                if last_day is not None and day > last_day + 1:
                    decay = {"roommate": 0.012, "club_member": 0.018,
                             "study_partner": 0.02, "friend": 0.015,
                             "acquaintance": 0.025}.get(relation_kind, 0.025)
                    updated = clamp(strength - decay * (day - last_day - 1))
                    if updated != strength:
                        rel_decay += 1
                        writer.execute("UPDATE campus_relationships SET strength=? WHERE a=? AND b=?",
                                       (updated, left, right))
            metrics = {
                "day": day, "academic_load": load, "requested": sum(s["ever_requested"] for s in states),
                "supported": sum(s["ever_supported"] for s in states), "served_today": served,
                "available_slots": available,
                "follow_ups_today": follow_used,
                "pending": sum(s["pending_day"] is not None for s in states),
                "missed_courses_today": missed_courses,
                "low_connection_7d": sum(s["low_streak"] >= 7 for s in states),
                "mean_stress": round(sum(s["stress"] for s in states) / len(states), 6),
                "mean_mood": round(sum(s["mood"] for s in states) / len(states), 6),
                "long_term_state_means": {key: round(sum(s[key] for s in states) / len(states), 6)
                                          for key in ("academic_engagement", "self_efficacy",
                                                      "belonging", "help_seeking_belief",
                                                      "social_avoidance")},
                "mean_stress_change": round(sum(s["stress"] - s["initial_stress"]
                                                 for s in states) / len(states), 6),
                "mean_stress_before": round(sum(s["stress"] for s in before_states) / len(states), 6),
                "mean_mood_before": round(sum(s["mood"] for s in before_states) / len(states), 6),
                "mean_stress_delta": round(sum(s["stress"] - b["stress"]
                                                for s, b in zip(states, before_states)) / len(states), 6),
                "mean_mood_delta": round(sum(s["mood"] - b["mood"]
                                              for s, b in zip(states, before_states)) / len(states), 6),
                "relationship_decay_updates": rel_decay,
                "scenario": {"exam_period": 4 - ((day - 1) % 7) <= 2,
                              "exam_days_remaining": 4 - ((day - 1) % 7),
                              "help_waiting_students": sum(s["pending_day"] is not None for s in states),
                              "post_support_recovery_students": sum(
                                  s["supported_day"] is not None and day - s["supported_day"] <= 3
                                  for s in states)},
            }
            if self.config.scenario == "school_bullying":
                targets = [state for state in states if state["bullying_target"]]
                metrics["bullying_target_count"] = len(targets)
                for key in ("self_esteem", "safety", "belonging", "stress", "mood"):
                    metrics[f"target_mean_{key}"] = (
                        round(sum(state[key] for state in targets) / len(targets), 6)
                        if targets else None)
            if self.config.scenario == "family_economic_pressure":
                for key in ("family_pressure", "self_esteem", "social_comparison",
                            "belonging"):
                    metrics[f"family_mean_{key}"] = round(
                        sum(state[key] for state in states) / len(states), 6)
            if self.config.scenario == "romantic_rejection":
                for key in ("self_esteem", "positive_affect", "negative_affect",
                            "belonging"):
                    metrics[f"romantic_mean_{key}"] = round(
                        sum(state[key] for state in states) / len(states), 6)
            if self.config.scenario == "school_refusal":
                for key in ("school_anxiety", "low_mood", "social_avoidance",
                            "stress", "mood"):
                    metrics[f"school_refusal_mean_{key}"] = round(
                        sum(state[key] for state in states) / len(states), 6)
            if self.config.scenario == "peer_pressure":
                for key in ("evaluation_fear", "self_esteem", "stress", "mood"):
                    metrics[f"peer_pressure_mean_{key}"] = round(
                        sum(state[key] for state in states) / len(states), 6)
            if self.config.scenario == "rumor_spread":
                for key in ("trust", "loneliness", "self_esteem", "stress"):
                    metrics[f"rumor_mean_{key}"] = round(
                        sum(state[key] for state in states) / len(states), 6)
            writer.execute("INSERT INTO campus_days VALUES(?,?)", (day, dumps(metrics)))
            save_role_snapshots(writer, day)
            return metrics
        return self.store.transaction(write)


class CampusInformation:
    def __init__(self, campus):
        self.campus = campus

    def ref(self, path):
        parts = path.strip("/").split("/")
        if len(parts) == 2 and parts[0] == "students":
            return Ref("campus", "student", parts[1])
        if len(parts) == 2 and parts[0] == "social_decisions":
            teacher = self.campus.config.scenario == "school_bullying" or (
                self.campus.config.scenario == "school_refusal" and parts[1].startswith("t"))
            return Ref("campus", "teacher" if teacher else "student", parts[1])
        if len(parts) == 2 and parts[0] == "teachers":
            return Ref("campus", "teacher", parts[1])
        if len(parts) == 2 and parts[0] == "advisers":
            return Ref("campus", "staff", parts[1])
        if path == "/service":
            return Ref("campus", "service", "main")
        if path == "/course":
            return Ref("campus", "course", "main")
        if len(parts) == 2 and parts[0] == "peers":
            return Ref("campus", "peer", parts[1])
        if len(parts) == 2 and parts[0] == "peer_dialogue":
            return Ref("campus", "student", parts[1])
        return None

    def read(self, scope, path, *, offset=0, size=65536):
        ref = self.ref(path)
        if ref is None:
            raise LookupError(path)
        if ref.kind == "teacher" and ref.key != scope.actor:
            raise PermissionError("teacher context belongs to another actor")
        if path.startswith("/advisers/") and ref.key != scope.actor:
            raise PermissionError("adviser context belongs to another actor")
        if path.startswith("/peer_dialogue/") and ref.key != scope.actor:
            raise PermissionError("peer dialogue context belongs to another actor")
        if path.startswith("/social_decisions/"):
            social_actions.check_scope(scope, ref, self.campus.config)
            def social_context(view):
                stage = scope.moment.phase if self.campus.config.scenario in {"romantic_rejection", "school_refusal"} else None
                saved = social_actions.stored(view, scope.moment.time, ref.key, stage)
                return {"saved": saved, "packet": (saved["context"] if saved else
                    social_actions.context(view, self.campus.config, scope.moment.time, ref.key, stage))}
            data = self.campus.store.read(social_context)
        elif path.startswith("/peer_dialogue/"):
            def partner_context(view):
                invitation = view.query(
                    "SELECT partner FROM campus_peer_invitations "
                    "WHERE day=? AND actor=? AND response='accepted'",
                    (scope.moment.time, ref.key), max_rows=1)
                if not invitation:
                    raise ValueError("peer dialogue requires an accepted invitation")
                partner = invitation[0][0]
                body = view.query("SELECT body FROM campus_students WHERE id=?", (partner,),
                                  max_rows=1)[0][0]
                state = json.loads(body)
                return {"partner": partner, "partner_state": {
                    key: state[key] for key in ("stress", "mood", "connection", "recent_events",
                                             "social_memory", "long_term_memory")}}
            data = self.campus.store.read(partner_context)
        elif path.startswith("/advisers/"):
            data = self.campus.adviser_context(ref.key, scope.moment.time)
        elif ref.kind == "teacher":
            data = self.campus.teacher_context(ref.key, scope.moment.time)
        elif ref.kind == "student":
            state = self.campus.student(ref.key)
            data = {key: state[key] for key in ("id", "class_id", "class_committee",
                                                  "stress", "mood", "recovery", "connection", "willingness",
                                                  "academic_engagement", "self_efficacy", "belonging",
                                                  "help_seeking_belief", "social_avoidance",
                                                  "missed_course_streak",
                                                  "supported", "pending_day", "outreach_seen",
                                                  "initial_group", "recent_events",
                                                  "social_memory", "long_term_memory",
                                                  "supported_day", "follow_up_sent")}
            if state.get("transfer_newcomer"):
                data["transfer_newcomer"] = True
            reminder = state.get("support_queue_reminder")
            if ref.key == scope.actor and reminder and reminder["day"] == scope.moment.time:
                data["support_queue_reminder"] = reminder
            if "teacher_trust" in state:
                data["teacher_trust"] = state["teacher_trust"]
            data["peer_attempt_day"] = state.get("peer_attempt_day")
            data["service_attempt_day"] = state.get("service_attempt_day")
            if "persona_description" in state:
                data["persona_description"] = state["persona_description"]
                data["persona_provenance"] = state.get("persona_provenance")
            if self.campus.game_master:
                data["situation_observations"] = self.campus.gm_observations(ref.key, scope.moment.time)
            reports = self.campus.store.read(lambda view:
                recorded_self_reports(view, scope.moment.time, ref.key))
            data["subjective_self_reports"] = [
                {key: report[key] for key in ("day", "period", "phase", "text")} for report in reports[-5:]]
            if self.campus.config.scenario == "school_refusal":
                data["school_refusal_avoid_today"] = state["school_refusal_avoid_today"]
            data["memory_context"] = {
                "recent_events": memory_context(state["recent_events"], scope.moment.time),
                "social_memory": memory_context(state["social_memory"], scope.moment.time),
            }
        elif ref.kind == "service":
            components = policy_components(self.campus.config)
            barrier = intervention_effects(self.campus.config, self.campus.student(scope.actor),
                                           scope.moment.time)["effective_access_barrier"]
            def queue_status(view):
                first = view.query("SELECT actor FROM campus_queue ORDER BY requested_day,ordinal LIMIT 1")
                used = view.query("SELECT used FROM campus_service_usage WHERE day=?",
                                  (scope.moment.time,))
                remaining = min(components["service"]["capacity"],
                                self.campus.available_slots(view, scope.moment.time)) - (
                    used[0][0] if used else 0) - self.campus.follow_up_slots_used(
                        view, scope.moment.time)
                return {"queue_turn": bool(first and first[0][0] == scope.actor),
                        "slots_remaining": max(0, remaining)}
            data = {"open": scope.moment.time % components["service"]["open_every"] == 0,
                    "period": self.campus.current_period,
                    "capacity": components["service"]["capacity"],
                    "access_barrier": barrier,
                    "available_slots": self.campus.store.read(lambda view:
                        self.campus.available_slots(view, scope.moment.time)),
                    **self.campus.store.read(queue_status)}
        elif ref.kind == "course":
            calendar = campus_calendar(self.campus.config.seed, scope.moment.time, scope.actor, self.campus.config.class_size, self.campus.config.network_config)
            scheduled = calendar["course"]
            occupied = self.campus.store.read(lambda view: view.query(
                "SELECT COUNT(*) FROM campus_venue_bookings "
                "WHERE day=? AND venue=? AND slot=? AND activity=?",
                (scope.moment.time, scheduled["venue"], scheduled["slot"],
                 scheduled["course_id"]))[0][0])
            data = {"day": scope.moment.time,
                    "academic_load": campus_academic_load(self.campus.config, scope.moment.time),
                    "context": academic_context(self.campus.config.seed, scope.moment.time, scope.actor, self.campus.config.class_size),
                    "calendar": calendar, "course_available_slots": max(
                        0, scheduled["capacity"] - occupied) if scheduled["open"] else 0,
                    "scenario": scenario_context(self.campus.config.seed, scope.moment.time,
                                                  self.campus.student(scope.actor))}
            if self.campus.config.transfer_longitudinal:
                data["scenario"]["transfer_phase"] = transfer_phase(scope.moment.time)
        else:
            data = {"peer_interactions_today": self.campus.store.read(lambda view: [row[0] for row in
                view.iter_query("SELECT DISTINCT e.actor FROM campus_events e JOIN campus_edges t ON (t.a=? AND t.b=e.actor) OR (t.b=? AND t.a=e.actor) WHERE e.day=? AND e.action='peer' AND e.status='completed' ORDER BY e.actor",
                                (ref.key, ref.key, scope.moment.time))])}
        body = dumps(data).encode()
        revision = self.campus.store.read(lambda view: view.live_revision)
        return DocumentChunk(body[offset:offset + size], len(body),
                             offset + size if offset + size < len(body) else None, revision, ref)


def campus_plugin(config, *, gm_audit_path=None):
    population, edges = make_population(config)
    staff = make_staff(config)
    teachers = make_teachers(config)
    def initialize(writer):
        for state in population:
            writer.execute("INSERT INTO campus_students VALUES(?,?)", (state["id"], dumps(state)))
        for member in staff:
            writer.execute("INSERT INTO campus_staff VALUES(?,?)", (member["id"], dumps(member)))
        for teacher in teachers:
            writer.execute("INSERT INTO campus_teachers VALUES(?,?)",
                           (teacher["id"], dumps(teacher)))
        for a, b in edges:
            writer.execute("INSERT OR IGNORE INTO campus_edges VALUES(?,?)", (a, b))
            left, right = sorted((a, b))
            writer.execute("INSERT OR IGNORE INTO campus_relationships VALUES(?,?,?,?,?,?,?)",
                           (left, right, 0.5, None, None, 0, network_relation(config, a, b)))
        writer.execute("INSERT INTO campus_initial_state VALUES(?,?)",
                       ("campus", dumps(capture_initial_state(population, staff, teachers, edges))))
        save_role_snapshots(writer, 0)
    def install(context):
        campus = Campus(context.require("storage", "store"), config, gm_audit_path=gm_audit_path)
        information = context.require("interaction", "information")
        actions = context.require("interaction", "actions")
        information.mount("/students", CampusInformation(campus))
        information.mount("/teachers", CampusInformation(campus))
        information.mount("/advisers", CampusInformation(campus))
        information.mount("/service", CampusInformation(campus))
        information.mount("/course", CampusInformation(campus))
        information.mount("/peers", CampusInformation(campus))
        information.mount("/peer_dialogue", CampusInformation(campus))
        information.mount("/social_decisions", CampusInformation(campus))
        social_schema = {"type": "object", "properties": {
            "context_sha256": {"type": "string"}, "response": {"type": "string", "maxLength": 12000},
            "usage": {"type": "object"}}, "additionalProperties": False}
        operations = [("social_begin", social_actions.begin), ("social_finish", social_actions.finish)]
        if config.scenario == "school_refusal":
            operations += [("refusal_teacher_begin", social_actions.begin), ("refusal_teacher_finish", social_actions.finish)]
        for name, operation in operations:
            action_schema = {**social_schema, "required": ["context_sha256"] if name.endswith("begin") else ["response", "usage"]}
            kind = "teacher" if config.scenario == "school_bullying" or name.startswith("refusal_teacher") else "student"
            actions.register(Action("campus." + name, ("campus", kind), name, action_schema,
                lambda scope, target, args, operation=operation: ActionResult(
                    "completed", operation(campus, scope, target, args)),
                available=lambda scope, target: target.key == scope.actor),
                dependencies=("campus_students", "campus_teachers", "campus_events", "campus_social_decisions", "campus_gm_days", "campus_bullying_days",
                              "campus_romantic_days", "campus_romantic_responses", "campus_romantic_coping",
                              "campus_refusal_days", "campus_refusal_teachers", "campus_refusal_peers", "campus_refusal_avoidance"))
        schema = {"type": "object", "properties": {}, "additionalProperties": False}
        for name in ("attend", "rest", "peer", "request", "accept_support"):
            action_schema = ({"type": "object", "properties": {
                "partner": {"type": "string"}, "turns": {"type": "array"},
                "usage": {"type": "object"}, "prompt_version": {"type": "string"}},
                "required": ["partner", "turns", "usage", "prompt_version"]
                    if config.driver == "llm" else [],
                "additionalProperties": False} if name == "peer" else schema)
            actions.register(Action("campus." + name, ("campus", "student"), name, action_schema,
                lambda scope, target, args, name=name: campus.act(scope, target, name, args),
                available=lambda scope, target: target.key == scope.actor),
                dependencies=("campus_students", "campus_queue", "campus_edges",
                              "campus_relationships", "campus_peer_invitations",
                              "campus_peer_response_queue", "campus_venue_bookings",
                              "campus_service_usage", "campus_follow_up_usage",
                              "campus_interactions"))
        actions.register(Action("campus.staff_shift", ("campus", "staff"), "staff_shift", schema,
            lambda scope, target, args: campus.staff_shift(scope, target),
            available=lambda scope, target: target.key == scope.actor),
            dependencies=("campus_staff", "campus_staff_shifts"))
        adviser_schema = {"type": "object", "properties": {
            "follow_up_ids": {"type": "array", "items": {"type": "string"}},
            "referral_ids": {"type": "array", "items": {"type": "string"}},
            "provider": {"type": "string"}, "model": {"type": "string"},
            "prompt_version": {"type": "string"}, "usage": {"type": "object"}},
            "required": ["follow_up_ids", "referral_ids"], "additionalProperties": False}
        actions.register(Action("campus.adviser_review", ("campus", "staff"),
            "adviser_review", adviser_schema,
            lambda scope, target, args: campus.adviser_review(scope, target, args),
            available=lambda scope, target: target.key == scope.actor),
            dependencies=("campus_staff_shifts", "campus_students", "campus_events",
                          "campus_service_usage", "campus_follow_up_usage"))
        teacher_schema = {"type": "object", "properties": {
            "student_id": {"type": ["string", "null"]}, "provider": {"type": "string"},
            "approach": {"type": "string", "enum": ["none", "check_in", "study_plan"]},
            "model": {"type": "string"}, "prompt_version": {"type": "string"},
            "usage": {"type": "object"}}, "additionalProperties": False}
        actions.register(Action("campus.teacher_review", ("campus", "teacher"),
            "teacher_review", teacher_schema,
            lambda scope, target, args: campus.teacher_review(scope, target, args),
            available=lambda scope, target: target.key == scope.actor),
            dependencies=("campus_teachers", "campus_teacher_reviews", "campus_students",
                          "campus_events"))
        actions.register(Action("campus.committee_check_in", ("campus", "student"),
            "committee_check_in", schema,
            lambda scope, target, args: campus.committee_check_in(scope, target),
            available=lambda scope, target: target.key == scope.actor),
            dependencies=("campus_students", "campus_committee_contacts", "campus_events"))
        support_schema = {"type": "object", "properties": {
            "available_actions": {"type": ["array", "null"], "items": {"type": "string"}},
            "selected_action": {"type": "string"}, "service": {"type": "object"},
            "pending_day": {"type": ["integer", "null"]}, "supported": {"type": "boolean"},
            "parse_fallback": {"type": "boolean"},
            "service_attempt_today": {"type": "boolean"}},
            "required": ["available_actions", "selected_action", "service", "pending_day",
                         "supported", "parse_fallback", "service_attempt_today"], "additionalProperties": False}
        actions.register(Action("campus.support_observation", ("campus", "student"),
            "support_observation", support_schema,
            lambda scope, target, args: campus.support_observation(scope, target, args),
            available=lambda scope, target: target.key == scope.actor), dependencies=("campus_events",))
        decision_schema = {"type": "object", "properties": {
            "action": {"type": "string"}, "provider": {"type": "string"},
            "model": {"type": "string"}, "temperature": {"type": "number"},
            "prompt_version": {"type": "string"}, "decision_context": {"type": "object"},
            "policy": {"type": "object"}, "usage": {"type": "object"},
            "self_report": {"type": ["string", "null"], "maxLength": 400},
            "period": {"type": "string"}},
            "required": ["action", "provider", "model", "temperature", "prompt_version",
                         "decision_context", "policy", "usage"],
            "additionalProperties": False}
        actions.register(Action("campus.model_decision", ("campus", "student"),
            "model_decision", decision_schema,
            lambda scope, target, args: campus.model_decision(scope, target, args),
            available=lambda scope, target: target.key == scope.actor),
            dependencies=("campus_events", "campus_self_reports"))
        actions.register(Action("campus.peer_invite", ("campus", "student"),
            "peer_invite", schema,
            lambda scope, target, args: campus.peer_invite(scope, target),
            available=lambda scope, target: target.key == scope.actor),
            dependencies=("campus_students", "campus_edges", "campus_peer_invitations",
                          "campus_peer_response_queue",
                          "campus_events"))
        context.provide("campus", campus)
    return Plugin("campus", ("storage", "interaction"), install, schema=SCHEMA, initialize=initialize)
