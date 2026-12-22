"""Importable synchronous Society0 plan factory."""

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from society0.kernel.actors import ActorRecord, actor_plugin
from society0.kernel.drivers import rule_driver_plugin
from society0.kernel.interaction import Ref, interaction_plugin
from society0.kernel.results import results_plugin
from society0.kernel.runner import RunContract, RunPlan
from society0.kernel.runtime import DriverResult, runtime_plugin

from . import SOCIETY0_SHA
from .domain import (
    Config,
    action_choice,
    period_action_choice,
    period_available_actions,
    policy_context,
    scenario_context,
)
from .game_master import FRAMEWORK_VERSION
from .game_master import PROMPT_VERSION as GM_PROMPT_VERSION
from .mechanism import campus_plugin
from .models import (
    ADVISER_PROMPT_VERSION,
    DECISION_PROMPT_VERSION,
    DIALOGUE_PROMPT_VERSION,
    GM_CONTEXT_VERSION,
    TEACHER_PROMPT_VERSION,
    ModelClient,
)
from .schedule import campus_schedule_plugin
from .school_bullying import VALUE_VERSION as BULLYING_VALUE_VERSION
from .social_actions import VERSION as SOCIAL_VERSION
from .social_actions import VERSIONS as SPECIALIZED_VERSIONS
from .social_actions import system_for
from .student_context import PERSONA_VERSION, SELF_REPORT_VERSION
from .svo_study import MAX_TOKENS as SVO_MAX_TOKENS
from .svo_study import prompt_version as svo_prompt_version
from .svo_study import validate_response as verify_svo_response


def _source_sha():
    fingerprint = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        fingerprint.update(path.name.encode("utf-8") + b"\0" + path.read_bytes())
    return fingerprint.hexdigest()


def _git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "uncommitted"


def build(raw, *, gm_audit_path=None, model_calls_offset=0, on_settle=None, on_committed=None):
    config = Config.parse(raw)
    ids = tuple(f"s{i:03d}" for i in range(config.n_students))
    staff_ids = tuple(f"c{i:03d}" for i in range(config.n_staff))
    teacher_ids = tuple(f"t{i:03d}" for i in range(
        (config.n_students + config.class_size - 1) // config.class_size))
    specialized_activations = (2 * config.n_students + len(teacher_ids) if config.scenario == "school_refusal" else
                              2 * config.n_students if config.scenario == "romantic_rejection" else config.n_students)
    if config.specialized_driver != "llm":
        specialized_activations = 0
    client = (ModelClient(config.model_provider, config.model_id, config.max_model_calls,
                          config.model_temperature, base_url=config.model_base_url,
                          enable_thinking=config.model_enable_thinking)
              if config.driver == "llm" or config.svo_mode is not None else None)
    if client is not None:
        client.calls = model_calls_offset
    model_client = client if config.driver == "llm" else None

    async def rule(session):
        actor = session.actor.id
        if session.moment.phase in {"social_decide", "romantic_response_decide", "romantic_coping_decide",
                                    "refusal_teacher_decide", "refusal_peer_decide", "refusal_avoid_decide"}:
            data = json.loads((await session.information.read("/social_decisions/" + actor)).data)
            if data["saved"]:
                if data["saved"]["status"] not in {"accepted", "not_applicable"}:
                    raise RuntimeError("prior social request is unresolved; inspect audit before a new run")
                return DriverResult("completed", {"action": "social_decision", "cached": True}, "rule")
            packet = data["packet"]
            teacher_phase = session.moment.phase == "refusal_teacher_decide"
            kind = "teacher" if config.scenario == "school_bullying" or teacher_phase else "student"
            prefix = "campus.refusal_teacher_" if teacher_phase else "campus.social_"
            reservation = await session.actions.invoke(prefix + "begin", Ref("campus", kind, actor),
                                                       {"context_sha256": packet["sha256"]})
            if reservation.value["existing"]:
                raise RuntimeError("social decision already reserved")
            if reservation.value["status"] == "not_applicable":
                return DriverResult("completed", {"action": "specialized_decision", "status": "not_applicable"}, "rule")
            system = system_for(config)
            request = json.dumps(packet, ensure_ascii=False)
            tokens = SVO_MAX_TOKENS if config.svo_mode is not None else 800
            rejected_formats = []
            for attempt in range(4 if config.svo_mode is not None else 1):
                retry_system = system
                if attempt and config.svo_setting is None:
                    retry_system += (
                        "\nReturn one JSON object. Keep the private reason to one short sentence under 350 characters. "
                        "Keep each candidate statement under 200 characters and each effect under 250 characters."
                    )
                response, usage = client._request(retry_system, request, tokens)
                if config.svo_mode is None or attempt == 3:
                    break
                try:
                    verify_svo_response(packet, response)
                except (TypeError, ValueError):
                    rejected_formats.append({"response": response, "usage": usage})
                    continue
                break
            if rejected_formats:
                usage = {**usage, "invalid_format_attempts": rejected_formats}
            result = await session.actions.invoke(prefix + "finish", Ref("campus", kind, actor),
                                                   {"response": response, "usage": usage})
            if result.value["status"] != "accepted":
                raise RuntimeError("invalid social model decision; audit retained, no rule fallback")
            return DriverResult("completed", {"action": "social_decision"}, "rule")
        if actor in staff_ids:
            if model_client is not None:
                context = json.loads((await session.information.read(
                    "/advisers/" + actor)).data)
                if context["on_shift"]:
                    args = {"follow_up_ids": [], "referral_ids": []}
                    can_follow_up = bool(context["follow_up_candidates"]
                                         and context["max_follow_ups"] > 0)
                    if can_follow_up or context["referral_candidates"]:
                        follow_ids, referral_ids, usage = model_client.adviser_decide(
                            day=session.moment.time, adviser=actor,
                            follow_up_candidates=context["follow_up_candidates"],
                            referral_candidates=context["referral_candidates"],
                            max_follow_ups=context["max_follow_ups"],
                            **({"situations": context["situation_observations"]}
                               if config.game_master == "llm" else {}))
                        if config.game_master == "llm":
                            usage = {**usage, "gm_observation_ids": [o["id"] for o in context["situation_observations"]],
                                     "gm_context_version": GM_CONTEXT_VERSION}
                        args.update(follow_up_ids=follow_ids, referral_ids=referral_ids,
                                    provider=config.model_provider, model=config.model_id,
                                    prompt_version=ADVISER_PROMPT_VERSION, usage=usage)
                    result = await session.actions.invoke("campus.adviser_review",
                        Ref("campus", "staff", actor), args)
                    return DriverResult("completed", {"action": "adviser_review",
                        "status": result.status}, "rule")
            result = await session.actions.invoke("campus.staff_shift",
                Ref("campus", "staff", actor), {})
            return DriverResult("completed", {"action": "staff_shift",
                "status": result.status}, "rule")
        if actor in teacher_ids:
            args = {}
            if model_client is not None:
                context = json.loads((await session.information.read(
                    "/teachers/" + actor)).data)
                if context["candidates"]:
                    selected, approach, usage = model_client.teacher_decide(
                        day=session.moment.time, teacher=actor,
                        class_id=context["class_id"], candidates=context["candidates"],
                        **({"situations": context["situation_observations"]}
                           if config.game_master == "llm" else {}))
                    if config.game_master == "llm":
                        usage = {**usage, "gm_observation_ids": [o["id"] for o in context["situation_observations"]],
                                 "gm_context_version": GM_CONTEXT_VERSION}
                    args = {"student_id": selected, "approach": approach,
                            "provider": config.model_provider,
                            "model": config.model_id, "prompt_version": TEACHER_PROMPT_VERSION,
                            "usage": usage}
            result = await session.actions.invoke("campus.teacher_review",
                Ref("campus", "teacher", actor), args)
            return DriverResult("completed", {"action": "teacher_review",
                "status": result.status}, "rule")
        course = await session.information.read("/course")
        service = await session.information.read("/service")
        peers = await session.information.read("/peers/" + actor)
        service_data = json.loads(service.data)
        period = service_data["period"] if config.periods_per_day == 3 else None
        if int(actor[1:]) % config.class_size == 0 and period in (None, "morning"):
            await session.actions.invoke("campus.committee_check_in",
                Ref("campus", "student", actor), {})
        chunk = await session.information.read("/students/" + actor)
        state = json.loads(chunk.data)
        calendar = json.loads(course.data)
        if model_client is None:
            action = (period_action_choice(state, session.moment.time, period, config,
                                           service_data, calendar["course_available_slots"])
                      if period else
                      action_choice(state, session.moment.time, config))
        else:
            policy = policy_context(config, state, session.moment.time)
            if period:
                policy["available_actions"] = period_available_actions(
                    state, session.moment.time, period, config, service_data,
                    calendar["course_available_slots"])
                policy["period"] = period
            elif (not calendar["calendar"]["course"]["open"]
                    or calendar["course_available_slots"] == 0):
                policy["available_actions"] = [action for action in policy["available_actions"]
                                               if action != "attend"]
            if (config.scenario == "school_refusal"
                    and state["school_refusal_avoid_today"]):
                policy["available_actions"] = [action for action in policy["available_actions"]
                                               if action != "attend"]
            action, self_report, usage = model_client.decide_with_report(
                day=session.moment.time, student=state, course=calendar,
                service=service_data, peers=json.loads(peers.data), policy=policy)
            await session.actions.invoke("campus.model_decision", Ref("campus", "student", actor),
                {"action": action, "provider": config.model_provider,
                 "model": config.model_id, "temperature": config.model_temperature,
                 "prompt_version": DECISION_PROMPT_VERSION,
                 "decision_context": {
                     **({"gm_observation_ids": [o["id"] for o in state["situation_observations"]],
                         "gm_context_version": GM_CONTEXT_VERSION} if config.game_master == "llm" else {}),
                     **({"support_queue_reminder": state["support_queue_reminder"]}
                        if "support_queue_reminder" in state else {}),
                     "available_actions": policy["available_actions"],
                     "connection": state["connection"], "stress": state["stress"],
                     "mood": state["mood"], "pending_request": state["pending_day"] is not None,
                     "recent_peer_contacts": sum(
                         event["action"] == "peer"
                         for event in state["recent_events"]),
                     "social_memory_count": len(state["social_memory"]),
                     "long_term_memory": state["long_term_memory"],
                     "scenario": scenario_context(config.seed, session.moment.time, state),
                     "long_term_state": {key: state[key] for key in (
                         "academic_engagement", "self_efficacy", "belonging",
                         "help_seeking_belief", "social_avoidance")},
                 },
                 "policy": policy, "usage": usage, "self_report": self_report,
                 **({"period": period} if period else {})})
        observed_actions = None
        if model_client is not None:
            observed_actions = policy["available_actions"]
        elif period:
            observed_actions = period_available_actions(
                state, session.moment.time, period, config, service_data,
                calendar["course_available_slots"])
        await session.actions.invoke("campus.support_observation", Ref("campus", "student", actor),
            {"available_actions": observed_actions, "selected_action": action,
             "service": service_data, "pending_day": state["pending_day"],
             "supported": state["supported"],
             "parse_fallback": bool(usage.get("parse_fallback")) if model_client is not None else False,
             "service_attempt_today": state.get("service_attempt_day") == session.moment.time})
        args = {}
        if action == "peer" and model_client is not None:
            invitation = await session.actions.invoke(
                "campus.peer_invite", Ref("campus", "student", actor), {})
            if invitation.status != "completed":
                return DriverResult("completed", {"action": action,
                    "status": invitation.status,
                    "reason": (invitation.value or {}).get("reason"),
                    **({"period": period} if period else {})}, "rule")
            peer_details = await session.information.read("/peer_dialogue/" + actor)
            peer_context = json.loads(peer_details.data)
            partner = invitation.value["partner"]
            if peer_context["partner"] != partner:
                raise ValueError("peer invitation partner does not match dialogue context")
            shared_memory = state["memory_context"]["social_memory"]
            partner_trace = state["long_term_memory"]["partners"].get(partner)
            if partner_trace:
                shared_memory = [*shared_memory,
                                 {"partner": partner, "long_term_trace": partner_trace}]
            turns, dialogue_usage = model_client.peer_dialogue(
                day=session.moment.time, actor=actor, partner=partner,
                actor_state=state, partner_state=peer_context["partner_state"],
                shared_memory=shared_memory)
            args = {"partner": partner, "turns": turns, "usage": dialogue_usage,
                    "prompt_version": DIALOGUE_PROMPT_VERSION}
        result = await session.actions.invoke("campus." + action,
                                               Ref("campus", "student", actor), args)
        return DriverResult("completed", {"action": action, "status": result.status,
                                           "reason": (result.value or {}).get("reason"),
                                           **({"period": period} if period else {})}, "rule")

    def allows(scope, operation, target):
        if target.namespace != "campus":
            return False
        if target.kind in {"service", "course"}:
            return operation in {"discover", "read"}
        return target.kind in {"student", "peer", "staff", "teacher"} and target.key == scope.actor

    plugins = [interaction_plugin(allows,
               access_dependencies=("campus_students", "campus_staff", "campus_teachers")),
               results_plugin(),
               rule_driver_plugin(rule),
               actor_plugin({"rule": ("rule_driver", "factory")},
                            records=[ActorRecord(actor, "rule") for actor in
                                     (*staff_ids, *teacher_ids, *ids)]),
               campus_plugin(config, gm_audit_path=gm_audit_path),
               runtime_plugin(actor_service=("actors", "actors"),
                              information=("interaction", "information"),
                              actions=("interaction", "actions"), store=("storage", "store"),
                              results=("results", "results"),
                              max_activations=config.n_students * config.periods_per_day +
                              specialized_activations +
                              config.n_staff * (2 if model_client else 1) + len(teacher_ids)),
               campus_schedule_plugin(config, ids, staff_ids, teacher_ids,
                   on_settle=(None if on_settle is None else lambda day:
                              on_settle(day, client.calls if client else 0)),
                   on_committed=on_committed)]
    public = asdict(config)
    if not config.transfer_longitudinal:
        public.pop("transfer_longitudinal")
    if config.support_reminder is None:
        public.pop("support_reminder")
        public.pop("support_reminder_limit")
    if config.svo_mode is None:
        public.pop("svo_mode")
    if config.svo_setting is None:
        public.pop("svo_setting")
    if not config.bullying_value_study:
        public.pop("bullying_value_study")
    if "periods_per_day" not in raw:
        public.pop("periods_per_day")
    public["release"] = raw.get("release", {"scenario": "0.6.0"})
    config_hash = hashlib.sha256(json.dumps(public, sort_keys=True,
                                separators=(",", ":")).encode()).hexdigest()
    return RunPlan(plugins, RunContract(
        release={"scenario": "0.6.0", "scenario_git": _git_sha(), "scenario_source_sha256": _source_sha(),
                 "society0_git": SOCIETY0_SHA,
                 "student_persona_version": PERSONA_VERSION, "student_expression_version": SELF_REPORT_VERSION,
                 "student_decision_prompt": DECISION_PROMPT_VERSION,
                 **({"bullying_value_protocol": BULLYING_VALUE_VERSION} if config.bullying_value_study else {}),
                 **({"social_decision_prompt": SOCIAL_VERSION} if config.specialized_driver == "llm" and config.scenario == "social_competition" else {}),
                 **({"specialized_decision_prompt": (svo_prompt_version(config.svo_mode, config.svo_setting)
                     if config.svo_mode is not None else SPECIALIZED_VERSIONS[config.scenario])}
                    if config.specialized_driver == "llm" else {}),
                 **({"game_master_framework": FRAMEWORK_VERSION, "game_master_prompt": GM_PROMPT_VERSION,
                     "gm_context_version": GM_CONTEXT_VERSION} if config.game_master == "llm" else {})},
        dependencies={"python": sys.version.split()[0], "society0_git": SOCIETY0_SHA},
        configuration={"plugins": {"campus": public},
                       "actors": [*staff_ids, *teacher_ids, *ids], "models": (
                           {config.model_provider: config.model_id} if client else {}),
                       "config_sha256": config_hash, "driver": config.driver},
        time={"start": config.start, "end": config.end, "unit": "day"},
        budgets={"max_activations": config.n_students * config.periods_per_day +
                 specialized_activations +
                 config.n_staff * (2 if model_client else 1) + len(teacher_ids),
                 "http_requests": config.max_model_calls + config.gm_max_calls,
                 "game_master_calls": config.gm_max_calls,
                 "action_calls": config.max_model_calls,
                 "paid_model_calls": config.max_model_calls + config.gm_max_calls}))
