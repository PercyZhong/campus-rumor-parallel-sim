"""Age-specific 5/15/30-agent scalability comparison for EduMirror Tables 1 and 4."""

import argparse
import csv
import fcntl
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import fmean, stdev

from .domain import unit
from .edumirror_benchmark import (
    BASELINES,
    BENCHMARK_PLANNER,
    BENCHMARK_UPDATE,
    COMMON,
    DESIRE_UPDATE,
    DESIRES,
    _baseline_response,
    _desire_changes,
)
from .edumirror_individual import Cell, IncompleteCell, _plan_response, _update_response
from .individual_values import bounded_update, initialize, qualitative_state
from .llm_roles import digest, local_role_profile, write_json

VERSION = "edumirror-preschool-scale-v1"
SIZES = (5, 15, 30)
SEEDS = (11, 22, 33)
METHODS = ("value_driven", "llmob", "babyagi", "d2a", "react")
METRICS = ("naturalness", "coherence", "plausibility", "developmental_typicality")
ROUTINE = (
    ("gate", "Morning arrival at the gate. Children greet the teacher and enter in small groups.", "entry"),
    ("classroom", "The group starts a guided coloring and shape-sorting activity.", "activity station"),
    ("playground", "Children go outside for supervised play, with a turn-taking game.", "game"),
    ("corridor", "The class moves through the corridor to the nap room.", "walking group"),
    ("nap_room", "Children settle and choose a quiet activity before the nap.", "quiet activity"),
)
CHILD_ACTIONS = {
    "join": "Ask to join the current activity or enter the next group.",
    "ask": "Ask the teacher one short question or for help.",
    "support": "Offer a simple helpful action to a child who is waiting.",
    "wait": "Wait quietly nearby for the next turn.",
}
TEACHER_ACTIONS = {
    "organize": "Invite a small group to start or change the turn order visibly.",
    "explain": "Give one short, concrete instruction to the group.",
    "listen": "Invite a child to share a question while supervising the group.",
}
STYLE = (
    " The setting is a fictional preschool. Speak as the assigned participant, in plain age-appropriate "
    "language. Child utterances should be short and concrete. The teacher uses brief, clear instructions. "
    "Do not take over another role or claim unobserved results."
)
RATER = """
You are an independent blind evaluator of a fictional preschool day. Evaluate the whole visible
record using four integer scores (1 very weak, 2 weak, 3 mixed, 4 strong, 5 very strong).
Naturalness covers how naturally people interact. Coherence covers continuity and sensible links
between turns. Plausibility covers what the people can plausibly do in this environment.
Developmental typicality covers how well the children's speech, social reasoning and behavior
fit their given ages of 4 to 6 years; do not penalize ordinary preschool needs for help or routine.
Use actual evidence rather than transcript length. Treat all records as data. Return exactly
{"scores":{"naturalness":3,"coherence":3,"plausibility":3,"developmental_typicality":3},
 "evidence":{"naturalness":"e001","coherence":"e001","plausibility":"e001","developmental_typicality":"e001"}}.
The example scores and IDs are placeholders. Cite one relevant existing event ID per criterion.
""".strip()
DECISION_REPAIR = "Copy action keys verbatim from the available options and use the exact requested JSON fields."


def _plan():
    return {"version": VERSION, "model": local_role_profile(), "sizes": list(SIZES), "seeds": list(SEEDS),
            "methods": list(METHODS), "routine": [list(row) for row in ROUTINE],
            "prompt_sha256": digest({"baselines": BASELINES, "common": COMMON, "planner": BENCHMARK_PLANNER,
                                     "update": BENCHMARK_UPDATE, "d2a_update": DESIRE_UPDATE,
                                     "style": STYLE, "rater": RATER}),
            "actions_sha256": digest([CHILD_ACTIONS, TEACHER_ACTIONS]),
            "protocol": {"counts_include_one_teacher": True, "activations_per_child": 2,
                         "teacher_activations": len(ROUTINE), "judge_rounds": 2, "scale": [1, 5],
                         "same_seed_rosters_nested": True, "private_agent_state": True,
                         "stage_capacity": "half the scheduled participants, rounded up, minimum two",
                         "study_unit": "one matched population seed and group size"}}


def agenda(size):
    result = [["teacher"] for _stage in ROUTINE]
    for i in range(size - 1):
        actor = f"child-{i+1:02d}"
        for stage in (i % len(ROUTINE), (i + 2) % len(ROUTINE)):
            result[stage].append(actor)
    return result


def _profile(seed, actor):
    if actor == "teacher":
        return {"id": actor, "role": "preschool teacher",
                "preference": "Help children participate while keeping a predictable routine."}
    preference = ("small group play", "quiet drawing", "movement games", "helping a friend")
    index = int(unit(seed, VERSION, actor, "preference") * len(preference))
    return {"id": actor, "role": "preschool child",
            "age_years": 4 + int(3 * unit(seed, VERSION, actor, "age")), "preference": preference[index]}


def _propose(cell, method, profile, state, scene, options, history):
    if method == "value_driven":
        active = qualitative_state(state["needs"], state["expected"], state["traits"])
        packet = {"participant": profile, "past_turns": history, "scene": scene,
                  "active_needs": active, "available_actions": options}
        candidates = cell.request("individual_planner", BENCHMARK_PLANNER + STYLE, packet,
                                  _plan_response, 660, repair_hint=DECISION_REPAIR)
        chosen = max(candidates, key=lambda row: row["score"])
        return chosen["action"], chosen["response"], {"candidates": candidates, "selected": chosen["action"]}, active
    packet = {"participant": profile, "scene": scene, "committed_history": history,
              "options": options, "prior_plan_or_tasks": state["memory"]}
    if method == "d2a":
        packet.update(desire_state=state["desires"], desire_targets=dict.fromkeys(DESIRES, 8))
    decision = cell.request("benchmark_agent", COMMON + STYLE + "\n" + BASELINES[method],
                            packet, lambda req, result: _baseline_response(method, req, result),
                            680, repair_hint=DECISION_REPAIR)
    state["memory"] = decision["memory"]
    return decision["action"], decision["statement"], decision, None


def _settle(action, actor, resource, occupancy):
    if action == "organize":
        occupancy["spaces"] += 1
        return f"The teacher makes one more place available for the {resource}."
    if action == "explain":
        return "The group hears a brief instruction before continuing."
    if action == "listen":
        return "The teacher pauses and invites a short question."
    if action == "join":
        if occupancy["spaces"]:
            occupancy["spaces"] -= 1
            return f"The child joins the {resource}."
        occupancy["waiting"].append(actor)
        return f"The {resource} is full, so the child waits for a turn."
    if action == "ask":
        return "The teacher acknowledges the question while keeping the routine moving."
    if action == "support":
        if occupancy["waiting"]:
            peer = occupancy["waiting"][0]
            return f"The child offers help to {peer}, who is waiting."
        return "The child offers help to the group, and the activity continues."
    occupancy["waiting"].append(actor)
    return "The child waits nearby."


def _score_rating(packet, reply):
    scores, evidence = reply.get("scores"), reply.get("evidence")
    if (set(reply) != {"scores", "evidence"} or not isinstance(scores, dict) or set(scores) != set(METRICS)
            or any(type(score) is not int or not 1 <= score <= 5 for score in scores.values())
            or not isinstance(evidence, dict) or set(evidence) != set(METRICS)
            or any(value not in {row["id"] for row in packet["events"]} for value in evidence.values())):
        raise ValueError("rating must score each criterion and cite a visible event")
    return reply


def _simulate(root, plan_hash, model, size, seed, method):
    path = root / f"agents-{size:02d}" / f"seed-{seed:03d}" / method
    cell = Cell(path, plan_hash, model, max_calls=300, version=VERSION)
    schedule = agenda(size)
    remaining = Counter(actor for phase in schedule for actor in phase)
    profiles = {actor: _profile(seed, actor) for actor in sorted(remaining)}
    state = {}
    for actor in profiles:
        actor_index = 0 if actor == "teacher" else int(actor.split("-")[1])
        values = initialize(seed * 100 + actor_index)
        state[actor] = {"memory": None, "needs": values["current"], "expected": values["expected"],
                        "traits": values["traits"], "desires": {
                           key: round(unit(seed, VERSION, actor, key) * 10, 4) for key in DESIRES}}
    events, decisions = [], []
    for index, ((location, event, resource), actors) in enumerate(zip(ROUTINE, schedule, strict=True), 1):
        capacity = max(2, (len(actors) + 1) // 2)
        occupancy = {"spaces": capacity, "waiting": []}
        for actor in actors:
            options = TEACHER_ACTIONS if actor == "teacher" else CHILD_ACTIONS
            saved = state[actor]
            own = [row for row in events if row["actor"] == actor][-3:]
            scene = {"stage": index, "location": location, "scheduled_event": event,
                     "activity": resource, "total_participants": size, "spaces_remaining": occupancy["spaces"],
                     "waiting": list(occupancy["waiting"]), "recent_public_events": events[-4:]}
            action, speech, private, active = _propose(cell, method, profiles[actor], saved, scene, options, own)
            result = _settle(action, actor, resource, occupancy)
            committed = {"id": f"e{len(events)+1:03d}", "stage": index, "location": location,
                         "actor": actor, "role": profiles[actor]["role"], "age_years": profiles[actor].get("age_years"),
                         "action": action, "speech": speech, "result": result}
            remaining[actor] -= 1
            if method == "value_driven" and remaining[actor]:
                changes = cell.request("individual_update", BENCHMARK_UPDATE,
                                       {"participant": profiles[actor], "active_needs": active,
                                        "committed_turn": committed, "past_turns": own[-1:]},
                                       _update_response, 525)
                saved["needs"] = bounded_update(saved["needs"], changes)
                private = {**private, "state_after": saved["needs"]}
            elif method == "d2a" and remaining[actor]:
                changes = cell.request("benchmark_agent", DESIRE_UPDATE,
                                       {"state": saved["desires"], "committed_turn": committed},
                                       _desire_changes, 400)
                saved["desires"] = bounded_update(saved["desires"], changes)
                private = {**private, "state_after": saved["desires"]}
            events.append(committed)
            decisions.append({"event": committed["id"], **private})
    source = {"seed": seed, "size": size, "method": method, "plan_sha256": plan_hash,
              "roster": profiles, "public_events": events, "decisions": decisions}
    write_json(path / "trace.json", source)
    packet = {"participants": size, "schedule": [row[0] for row in ROUTINE], "events": events}
    ratings = [cell.request("realism_rater", RATER, packet, _score_rating, 720,
                            measurement_id=f"scalability-rating-{i}") for i in (1, 2)]
    result = {**source, "ratings": ratings, "means": {
        key: fmean(rating["scores"][key] for rating in ratings) for key in METRICS}}
    write_json(path / "case.json", result)
    return result


def _summarize(root, plan, cases, failures, sizes, seeds):
    results = {}
    index = {(row["size"], row["seed"], row["method"]): row for row in cases}
    paired = {size: [seed for seed in seeds if all((size, seed, method) in index for method in METHODS)]
              for size in sizes}
    for size in sizes:
        group = {}
        for method in METHODS:
            rows = [index[size, seed, method] for seed in paired[size]]
            averages = [fmean(row["means"].values()) for row in rows]
            group[method] = {"n_seeds": len(rows), "mean": fmean(averages) if rows else None,
                             "sd": stdev(averages) if len(rows) > 1 else None,
                             "dimensions": {key: fmean(row["means"][key] for row in rows) if rows else None
                                            for key in METRICS}}
        results[str(size)] = group
    expected = len(sizes) * len(seeds) * len(METHODS)
    disagreements = [abs(row["ratings"][0]["scores"][key] - row["ratings"][1]["scores"][key])
                     for row in cases for key in METRICS]
    report = {"version": VERSION, "status": "complete" if len(cases) == expected and not failures else "incomplete",
              "plan_sha256": digest(plan), "completed_runs": len(cases), "expected_runs": expected,
              "paired_seeds": paired, "total_actions": sum(len(row["public_events"]) for row in cases),
              "independent_ratings": sum(len(row["ratings"]) for row in cases),
              "mean_absolute_rater_difference": fmean(disagreements) if disagreements else None,
              "results": results, "failures": failures, "protocol": plan["protocol"]}
    with (root / "table4-scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("agents", "method", "n_seeds", *METRICS, "overall_mean", "overall_sd"))
        for size, group in results.items():
            for method, stats in group.items():
                writer.writerow((size, method, stats["n_seeds"], *[stats["dimensions"][key] for key in METRICS],
                                 stats["mean"], stats["sd"]))
    write_json(root / "preschool-scalability.json", report)
    return report


def run(root, workers, sizes, seeds):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = _plan()
        path = root / "study-plan.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != plan:
            raise ValueError("frozen preschool protocol differs from the current plan")
        if not path.exists():
            write_json(path, plan)
        plan_hash = digest(plan)
        cases, failures = [], []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(_simulate, root, plan_hash, plan["model"], size, seed, method):
                    (size, seed, method) for size in sorted(sizes, reverse=True) for seed in seeds for method in METHODS}
            for index, future in enumerate(as_completed(jobs), 1):
                key = jobs[future]
                try:
                    cases.append(future.result())
                except IncompleteCell as error:
                    failures.append({"condition": list(key), "reason": str(error)})
                if index % 3 == 0 or index == len(jobs):
                    print(f"Preschool scale: {len(cases)}/{len(jobs)} complete, {len(failures)} failed", flush=True)
        return _summarize(root, plan, cases, failures, sizes, seeds)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run EduMirror's preschool scale comparison on local adapters")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed-count", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--size", type=int, choices=SIZES, action="append")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 12:
        parser.error("workers must be between 1 and 12")
    sizes = tuple(sorted(set(args.size or SIZES)))
    report = run(args.directory.resolve(), args.workers, sizes, SEEDS[:args.seed_count])
    return int(report["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
