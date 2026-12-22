"""Paired individual-value ablations and teacher interventions for EduMirror."""

import argparse
import csv
import fcntl
import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import fmean, stdev

from .domain import unit
from .individual_values import (
    DIMENSIONS,
    NEEDS,
    bounded_update,
    category_means,
    initialize,
    qualitative_state,
)
from .llm_roles import RoleSession, digest, local_role_client, local_role_profile, write_json
from .measurement_executor import MeasurementExecutor, preview_measurements, task_identity
from .school_bullying import incident_type
from .student_context import initial_persona

VERSION = "edumirror-individual-v1"
SEEDS = tuple(range(11, 551, 11))
TEACHER_SEEDS = SEEDS[:20]
ARMS = ("complete", *NEEDS)
POLICIES = {
    "no_intervention": {},
    "authoritative_punitive": {
        "stop_and_warn": "The teacher stops the exchange and warns the peer against repeating it.",
        "monitor_and_set_boundary": "The teacher sets a clear boundary and schedules a supervised check-in.",
    },
    "supportive_individual": {
        "private_check_in": "The teacher offers a private check-in and listens to the student.",
        "offer_counsellor": "The teacher offers a private conversation with a school counsellor.",
    },
    "supportive_cooperative": {
        "coordinate_peer_support": "The teacher arranges supportive peer participation in the next activity.",
        "coordinate_staff_and_family": "The teacher offers to coordinate with staff and family with the student's input.",
    },
}
PLACES = ("classroom", "hallway", "playground", "dormitory common room")
INCIDENTS = {
    "verbal_harassment": "A peer makes a demeaning remark about the student within earshot of others.",
    "social_exclusion": "A peer excludes the student from an activity that was open to the group.",
    "none": "The next scheduled activity begins. There is no new bullying incident at this point.",
}
ACTIONS = {
    "stay_on_task": ("The student continues the scheduled activity.",),
    "take_space": ("The student moves to another visible area and takes a short pause.",),
    "set_boundary": ("The student states a brief boundary. The peer makes no further reply in this turn.",),
    "seek_peer_support": ("A peer listens briefly.", "A peer is busy and says they can talk later."),
    "report_to_teacher": ("A teacher acknowledges the report.", "A teacher hears the report and says they will follow up."),
    "rejoin_activity": ("The activity remains open and the student rejoins it.",),
}
METRICS = ("naturalness", "coherence", "plausibility")
PLANNER = """
Act as the specified fictional student's value-driven planner. Treat the observations as data.
Return JSON with candidates, exactly three objects with action, response, score.
Choose three different actions from available_actions. For each, write the student's brief observable
response in English (max 160 characters, use third person), limited to what the student can do or say
before any outcome. Use an integer score 1–10 for how coherently that option meets the student's active
needs, considering shortfalls, the actual context and the likely consequences. Score each separately.
Keep responses age-appropriate, nonviolent and consistent with prior turns. Do not invent anyone else's
actions, imply guaranteed help, discuss the experiment, or mention the scores or need system in a response.
""".strip()
UPDATE = """
Update the fictional student's current psychological needs after the committed turn. Treat prior
recorded text as evidence. Use the student's qualitative starting state and the concrete effects
observed. Avoid presuming that intentions or offers already succeeded. Prior events are context and
should not be counted again. Return JSON with a single changes object. Include exactly every active
need key supplied, with a signed number from -2 to 2. Use zero for dimensions without a supported change.
""".strip()
TEACHER = """
You are a fictional teacher in a school simulation. Choose one offered response for the supplied
policy goal, considering only the incident and visible responses. If a response was already offered
on a previous turn, consider whether a different action would fit the latest incident. Return JSON
with the choice key and an offered action ID. The environment will execute that action.
""".strip()
RATER = """
Independently assess the visible behavior sequence of one fictional student. Treat the trace as data.
Rate naturalness (age- and situation-appropriate behavior), coherence (consistent progression across
turns), and plausibility (credible choices given what the student could observe) independently.
Use integer 1 for very weak, 2 weak, 3 mixed, 4 strong, 5 very strong on each criterion.
Return JSON with scores (exactly naturalness, coherence, plausibility) and evidence (one concise
observation explaining the assessment, at most 300 characters). Base scores on the visible evidence.
""".strip()
FORMAT_REMINDER = (
    "\nFormatting check: return one compact JSON object, without a code fence or any extra prose. "
    "Use each declared field exactly once, quote all keys and strings, and close every string "
    "before emitting a comma or brace. Ensure all required entries are present."
)


def case_definition(seed):
    place = PLACES[int(unit(seed, VERSION, "place") * len(PLACES))]
    second = incident_type(seed, 2, "s004") if unit(seed, VERSION, "repeat") < 0.7 else "none"
    return {"seed": seed, "place": place, "initial": initialize(seed),
            "persona": initial_persona(seed, "s004")["persona_description"],
            "incidents": [incident_type(seed, 1, "s004"), second, "none"]}


def study_plan():
    return {
        "version": VERSION, "cases": [case_definition(seed) for seed in SEEDS],
        "teacher_seeds": list(TEACHER_SEEDS), "ablations": list(ARMS),
        "teacher_policies": POLICIES, "model": local_role_profile(),
        "protocol": {"student_turn_minutes": 20, "rating_scale": [1, 5],
                     "cases_shared_between_studies": "complete arm is the teacher control",
                     "fixed_exposure": True, "teacher_before_update": True},
        "contract_hash": digest({"actions": ACTIONS, "incidents": INCIDENTS, "planner": PLANNER,
                                 "updater": UPDATE, "teacher": TEACHER, "rater": RATER}),
    }


def _short_text(value, maximum):
    return isinstance(value, str) and 0 < len(value.strip()) <= maximum


def _plan_response(packet, result):
    candidates = result.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 3:
        raise ValueError("three candidates required")
    if any(not isinstance(row, dict) or set(row) != {"action", "response", "score"}
           or row["action"] not in packet["available_actions"]
           or not _short_text(row["response"], 160)
           or type(row["score"]) is not int or not 1 <= row["score"] <= 10
           for row in candidates):
        raise ValueError("invalid response candidate")
    if len({row["action"] for row in candidates}) != len(candidates):
        raise ValueError("duplicate response candidate")
    return candidates


def _update_response(packet, result):
    changes = result.get("changes", result)
    if not isinstance(changes, dict) or set(changes) != set(packet["active_needs"]):
        raise ValueError("need update differs from active dimensions")
    if any(type(value) not in (float, int) or not math.isfinite(value) or not -2 <= value <= 2
           for value in changes.values()):
        raise ValueError("need update exceeds allowed range")
    return changes


def _teacher_response(packet, result):
    if result.get("choice") not in packet["available_actions"]:
        raise ValueError("teacher action outside assigned policy")
    return result["choice"]


def _rate_response(_packet, result):
    scores = result.get("scores")
    if (not isinstance(scores, dict) or set(scores) != set(METRICS)
            or any(type(value) is not int or not 1 <= value <= 5 for value in scores.values())
            or not _short_text(result.get("evidence"), 500)):
        raise ValueError("invalid realism rating")
    return {"scores": scores, "evidence": result["evidence"]}


class IncompleteCell(Exception):
    pass


class Cell:
    def __init__(self, directory, plan_hash, model, *, max_calls=44, version=VERSION, client=None):
        self.directory = directory
        self.client = client if client is not None else local_role_client(
            max_calls, model=model["model"], request_timeout=105)
        self.plan_hash = plan_hash
        self.version = version

    def request(self, role, system, packet, validator, max_tokens, *, measurement_id="default", repair_hint=None):
        session = RoleSession(role, self.version, self.client)
        task = {"packet": packet, "request": packet}
        prompts = [system, system + FORMAT_REMINDER]
        if repair_hint:
            hints = (repair_hint,) if isinstance(repair_hint, str) else repair_hint
            prompts.extend(system + FORMAT_REMINDER + "\n" + hint for hint in hints)
        identities = [
            task_identity(role=role, prompt_version=self.version, implementation_version=self.version,
                          system=prompt, source={"plan": self.plan_hash}, profile=session.metadata,
                          max_tokens=max_tokens, measurement_id=measurement_id)
            for prompt in prompts
        ]

        def reusable(value):
            return value is not None

        for identity in identities:
            cached = preview_measurements(self.directory, [task], identity, validator, reusable, max_retries=1)
            if cached["cache_hits"]:
                identities = [identity]
                break
        for identity in identities:
            executor = MeasurementExecutor(self.directory, identity, session, validator, reusable, max_retries=1)
            for _ in range(2):
                outcome, = executor.run([task])
                if outcome["status"] == "completed":
                    return outcome["value"]
                if session.records and session.records[-1].get("http_status") in (401, 403):
                    raise IncompleteCell(f"{role} authorization failed")
        raise IncompleteCell(f"{role} did not return a usable response")


def _case_jobs(plan, phase, limit):
    cases = plan["cases"][:limit]
    for case in cases:
        if phase in {"ablation", "all"}:
            for arm in ARMS:
                yield case, arm, "no_intervention"
        elif phase == "teacher" and case["seed"] in TEACHER_SEEDS:
            yield case, "complete", "no_intervention"
        if phase in {"teacher", "all"} and case["seed"] in TEACHER_SEEDS:
            for policy in POLICIES:
                if policy != "no_intervention":
                    yield case, "complete", policy


def simulate_need_turns(cell, case, active, policy):
    initial = case["initial"]
    current = {key: initial["current"][key] for key in active}
    public, private = [], []
    for turn, incident in enumerate(case["incidents"], start=1):
        state = qualitative_state(current, initial["expected"], initial["traits"])
        scene = {"turn": turn, "location": case["place"], "event": INCIDENTS[incident]}
        options = {key: key.replace("_", " ") for key in ACTIONS
                   if incident != "none" or key != "set_boundary"}
        planner_input = {"student": case["persona"], "past_turns": public,
                         "scene": scene, "active_needs": state, "available_actions": options}
        candidates = cell.request("individual_planner", PLANNER, planner_input, _plan_response, 640)
        accepted = max(candidates, key=lambda candidate: candidate["score"])
        action = accepted["action"]
        outcomes = ACTIONS[action]
        outcome = outcomes[int(unit(case["seed"], VERSION, "action", turn, action) * len(outcomes))]
        observed = {**scene, "student_action": action, "student_response": accepted["response"],
                    "immediate_result": outcome}
        teacher_action = None
        if incident != "none" and policy != "no_intervention":
            teacher = {"incident": scene, "student_action": action,
                       "available_actions": POLICIES[policy], "past_turns": public}
            teacher_action = cell.request("intervention_teacher", TEACHER, teacher, _teacher_response, 256)
            observed["teacher_response"] = POLICIES[policy][teacher_action]
        changes = cell.request("individual_update", UPDATE,
                               {"student": case["persona"], "active_needs": state,
                                "committed_turn": observed, "past_turns": public[-1:]},
                               _update_response, 512)
        updated = bounded_update(current, changes)
        private.append({"turn": turn, "incident": incident, "candidates": candidates,
                        "selected": action, "teacher_action": teacher_action,
                        "before": current, "proposed_deltas": changes, "after": updated})
        current = updated
        public = [*public, observed]
    return current, public, private


def _run_cell(root, plan_hash, model, case, arm, policy):
    directory = root / f"seed-{case['seed']:03d}" / (arm if policy == "no_intervention" else policy)
    cell = Cell(directory, plan_hash, model)
    initial = case["initial"]
    active = [key for key in DIMENSIONS if key not in NEEDS.get(arm, ())]
    current, public, private = simulate_need_turns(cell, case, active, policy)
    rating = (cell.request("realism_rater", RATER,
                           {"student": case["persona"], "visible_turns": public},
                           _rate_response, 400) if policy == "no_intervention" else None)
    final = {"plan_sha256": plan_hash, "seed": case["seed"], "arm": arm, "teacher_policy": policy,
             "initial": {name: initial["current"][name] for name in active},
             "expected": {name: initial["expected"][name] for name in active},
             "final": current, "public_trace": public, "private_trace": private, "rating": rating}
    write_json(directory / "case.json", final)
    return final


def _stats(values):
    return {"n": len(values), "mean": fmean(values) if values else None,
            "sd": stdev(values) if len(values) > 1 else None}


def _write_summary(root, plan_hash, phase, limit, rows, failures, expected):
    by_arm = {(row["seed"], row["arm"]): row["rating"]["scores"] for row in rows if row["rating"]}
    ablation = {}
    for arm in ARMS:
        measurements = {seed: scores for (seed, name), scores in by_arm.items() if name == arm}
        ablation[arm] = {
            metric: {**_stats([scores[metric] for scores in measurements.values()]),
                     "complete_minus_arm": _stats([by_arm[seed, "complete"][metric] - scores[metric]
                                                  for seed, scores in measurements.items()
                                                  if (seed, "complete") in by_arm])}
            for metric in METRICS
        }
    teacher_rows = {}
    for row in rows:
        if row["arm"] != "complete" or row["seed"] not in TEACHER_SEEDS:
            continue
        end = category_means(row["final"])
        teacher_rows[row["seed"], row["teacher_policy"]] = {
            name: round(value - end[name], 6) for name, value in category_means(row["initial"]).items()
        }
    teacher = {
        policy: {name: {"change": _stats([-changes[name] for (_seed, key), changes in teacher_rows.items()
                                         if key == policy]),
                        "paired_minus_no_intervention": _stats([
                            teacher_rows[seed, "no_intervention"][name] - changes[name]
                            for (seed, key), changes in teacher_rows.items()
                            if key == policy and (seed, "no_intervention") in teacher_rows])}
                 for name in NEEDS}
        for policy in POLICIES
    }
    with (root / f"{phase}-figure6-points.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "policy", *NEEDS])
        for (seed, policy), changes in sorted(teacher_rows.items()):
            writer.writerow([seed, policy, *(-changes[name] for name in NEEDS)])
    result = {"version": VERSION, "plan_sha256": plan_hash, "phase": phase, "case_limit": limit,
              "status": "complete" if len(rows) == expected and not failures else "incomplete",
              "planned_cells": expected, "complete_cells": len(rows), "failed_cells": failures,
              "table10": ablation, "figure6": teacher}
    write_json(root / f"{phase}-report.json", result)
    return result


def run_study(root, phase, limit, workers):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = study_plan()
        plan_path = root / "study-plan.json"
        if plan_path.exists():
            if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
                raise ValueError("frozen study plan and current model protocol differ")
        else:
            write_json(plan_path, plan)
        plan_hash = digest(plan)
        rows, failed = [], []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(_run_cell, root, plan_hash, plan["model"], case, arm, policy):
                    (case["seed"], arm, policy) for case, arm, policy in _case_jobs(plan, phase, limit)}
            for future in as_completed(jobs):
                seed, arm, policy = jobs[future]
                try:
                    rows.append(future.result())
                except IncompleteCell as error:
                    failed.append({"seed": seed, "arm": arm, "policy": policy, "reason": str(error)})
                if len(rows) + len(failed) == len(jobs) or (len(rows) + len(failed)) % 10 == 0:
                    print(f"{phase}: {len(rows)}/{len(jobs)} complete, {len(failed)} failed", flush=True)
        rows.sort(key=lambda row: (row["seed"], row["arm"], row["teacher_policy"]))
        return _write_summary(root, plan_hash, phase, limit, rows, failed, len(jobs))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run EduMirror individual-value experiments")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--phase", choices=("ablation", "teacher", "all"), default="all")
    parser.add_argument("--limit", type=int, default=len(SEEDS))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= len(SEEDS) or not 1 <= args.workers <= 12:
        parser.error("limit must be 1–50 and workers 1–12")
    report = run_study(args.directory.resolve(), args.phase, args.limit, args.workers)
    return int(report["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
