"""Daily Society0 phases; service settlement follows all actor actions."""

import json

from society0.kernel.plugins import Plugin
from society0.kernel.results import StepResult
from society0.kernel.runtime import Phase
from society0.kernel.schedule import SequenceSchedule, activate

from . import (
    academic_integrity,
    bullying_actions,
    discipline,
    intergroup_bias,
    refusal_actions,
    romantic_actions,
    svo_study,
    transfer_integration,
)


class _CommittedSchedule:
    """Run read-only observations between fully committed simulation steps."""

    def __init__(self, schedule, on_committed):
        self.schedule = schedule
        self.on_committed = on_committed
        self.observed = 0

    async def next_step(self, completed_step):
        following = await self.schedule.next_step(completed_step)
        if completed_step > self.observed:
            self.on_committed(completed_step)
            self.observed = completed_step
        return following


def campus_schedule_plugin(config, actor_ids, staff_ids, teacher_ids, *, on_settle=None, on_committed=None):
    def install(context):
        campus = context.require("campus", "campus")
        current = {}

        def prepare(phase):
            day = phase.moment.time
            current["load"] = campus.prepare(day)
            return StepResult(metrics={"academic_load": current["load"]})

        def game_master(phase):
            return StepResult(metrics=campus.game_master_prepare(phase.moment.time))

        async def staff_shift(phase):
            results = await activate(phase, staff_ids)
            return StepResult(metrics={"staff_shifts": len(results)}, tables={"staff_actions": (
                {"actor": item.actor_id, **item.result.value} for item in results)})

        async def teacher_review(phase):
            results = await activate(phase, teacher_ids)
            return StepResult(metrics={"teacher_reviews": len(results)},
                              tables={"teacher_actions": (
                {"actor": item.actor_id, **item.result.value} for item in results)})

        async def adviser_review(phase):
            results = await activate(phase, staff_ids)
            return StepResult(metrics={"adviser_reviews": len(results)},
                              tables={"adviser_actions": (
                {"actor": item.actor_id, **item.result.value} for item in results)})

        async def decide(phase):
            results = await activate(phase, actor_ids)
            return StepResult(metrics={"decisions": len(results)}, tables={"actions": (
                {"actor": item.actor_id, **item.result.value} for item in results)})

        def period_decide(period):
            async def run(phase):
                campus.current_period = period
                try:
                    actors = (campus.afternoon_order(actor_ids) if period == "afternoon"
                              else actor_ids)
                    results = await activate(phase, actors)
                finally:
                    campus.current_period = None
                return StepResult(metrics={f"{period}_decisions": len(results)},
                                  tables={f"{period}_actions": (
                    {"actor": item.actor_id, "period": period, **item.result.value}
                    for item in results)})
            return run

        def settle(phase):
            day = phase.moment.time
            metrics = campus.settle(day, current["load"])
            if on_settle is not None:
                on_settle(day)
            events = campus.store.read(lambda view: [
                {"ordinal": ordinal, "day": d, "actor": actor, "action": action,
                 "status": status, "reason": reason, "detail": json.loads(detail)}
                for ordinal, d, actor, action, status, reason, detail in
                view.iter_query("SELECT ordinal,day,actor,action,status,reason,detail FROM campus_events WHERE day=? ORDER BY ordinal", (day,))])
            return StepResult(metrics=metrics, tables={"events": events})

        def social_round(phase):
            return StepResult(metrics=campus.social_round(phase.moment.time))

        def study_round(phase):
            return StepResult(metrics=svo_study.run_round(campus, phase.moment.time))

        def bullying_round(phase):
            return StepResult(metrics=campus.bullying_round(phase.moment.time))

        def bullying_prepare(phase):
            return StepResult(metrics=bullying_actions.prepare(campus, phase.moment.time))

        async def specialized_decide(phase):
            actors = teacher_ids if config.scenario == "school_bullying" or phase.moment.phase == refusal_actions.TEACHER else actor_ids
            results = await activate(phase, actors)
            return StepResult(metrics={"specialized_decisions": len(results)})

        def family_social_round(phase):
            return StepResult(metrics=campus.family_social_round(phase.moment.time))

        def romantic_round(phase):
            return StepResult(metrics=campus.romantic_round(phase.moment.time))

        def romantic_prepare(phase):
            return StepResult(metrics=romantic_actions.prepare(campus, phase.moment.time))

        def romantic_outcomes(phase):
            return StepResult(metrics=romantic_actions.apply_outcomes(campus, phase.moment.time))

        def integrity_round(phase):
            return StepResult(metrics=academic_integrity.run_round(campus, phase.moment.time))

        def discipline_round(phase):
            return StepResult(metrics=discipline.run_round(campus, phase.moment.time))

        def intergroup_round(phase):
            return StepResult(metrics=intergroup_bias.run_round(campus, phase.moment.time))

        def transfer_round(phase):
            return StepResult(metrics=transfer_integration.run_round(campus, phase.moment.time))

        def school_refusal_prepare(phase):
            return StepResult(metrics=campus.school_refusal_prepare(phase.moment.time))

        def refusal_prepare(phase):
            return StepResult(metrics=refusal_actions.prepare(campus, phase.moment.time))

        def refusal_teachers(phase):
            return StepResult(metrics=refusal_actions.apply_teachers(campus, phase.moment.time))

        def refusal_states(phase):
            return StepResult(metrics=refusal_actions.apply_states(campus, phase.moment.time))

        def refusal_avoidance(phase):
            return StepResult(metrics=refusal_actions.apply_avoidance(campus, phase.moment.time))

        def peer_pressure_round(phase):
            return StepResult(metrics=campus.peer_pressure_round(phase.moment.time))

        def rumor_round(phase):
            return StepResult(metrics=campus.rumor_round(phase.moment.time))

        decisions = ((Phase("morning", period_decide("morning")),
                      Phase("afternoon", period_decide("afternoon")),
                      Phase("evening", period_decide("evening")))
                     if config.periods_per_day == 3 else (Phase("decide", decide),))
        adviser_phases = ((Phase("adviser_review", adviser_review),)
                          if config.driver == "llm" else ())
        schedule = SequenceSchedule(range(config.start, config.end + 1),
            (Phase("prepare", prepare),
             *((Phase("game_master", game_master),) if config.game_master == "llm" else ()),
             Phase("staff_shift", staff_shift),
             Phase("teacher_review", teacher_review),
             *((Phase("school_refusal_prepare", school_refusal_prepare),)
               if config.scenario == "school_refusal" and config.specialized_driver == "rule" else ()),
             *((Phase("refusal_prepare", refusal_prepare),
                Phase(refusal_actions.TEACHER, specialized_decide), Phase("refusal_teachers", refusal_teachers),
                Phase(refusal_actions.PEER, specialized_decide), Phase("refusal_states", refusal_states),
                Phase(refusal_actions.AVOID, specialized_decide), Phase("refusal_avoidance", refusal_avoidance))
               if config.scenario == "school_refusal" and config.specialized_driver == "llm" else ()),
             *decisions, *adviser_phases,
             *((Phase("bullying_prepare", bullying_prepare),)
               if config.specialized_driver == "llm" and config.scenario == "school_bullying" else ()),
             *((Phase("social_decide", specialized_decide),)
               if config.specialized_driver == "llm" and config.scenario not in {"romantic_rejection", "school_refusal"} else ()),
             *((Phase("romantic_prepare", romantic_prepare),
                Phase(romantic_actions.RESPONSE, specialized_decide),
                Phase("romantic_outcomes", romantic_outcomes),
                Phase(romantic_actions.COPING, specialized_decide))
               if config.specialized_driver == "llm" and config.scenario == "romantic_rejection" else ()),
             *((Phase("social_round", social_round),)
               if config.scenario == "social_competition" else ()),
             *((Phase("svo_study_round", study_round),) if config.svo_mode is not None else ()),
             *((Phase("bullying_round", bullying_round),)
               if config.scenario == "school_bullying" else ()),
             *((Phase("family_social_round", family_social_round),)
               if config.scenario == "family_economic_pressure" else ()),
             *((Phase("romantic_round", romantic_round),)
               if config.scenario == "romantic_rejection" else ()),
             *((Phase("peer_pressure_round", peer_pressure_round),)
               if config.scenario == "peer_pressure" else ()),
             *((Phase("rumor_round", rumor_round),)
               if config.scenario == "rumor_spread" else ()),
             *((Phase("transfer_round", transfer_round),)
               if config.scenario == "transfer_integration" else ()),
             *((Phase("intergroup_round", intergroup_round),)
               if config.scenario == "intergroup_bias" else ()),
             *((Phase("discipline_round", discipline_round),)
               if config.scenario == "discipline" else ()),
             *((Phase("integrity_round", integrity_round),)
               if config.scenario == "academic_integrity" else ()),
             Phase("settle", settle)))
        context.provide("schedule", schedule if on_committed is None else _CommittedSchedule(schedule, on_committed))
    return Plugin("schedule", ("campus", "runtime"), install)
