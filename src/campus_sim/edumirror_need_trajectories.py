"""Reconstruct Figure 5 with matched initial-condition contrasts."""

import argparse
import csv
import fcntl
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import fmean, stdev

from .domain import unit
from .edumirror_individual import (
    ACTIONS,
    INCIDENTS,
    PLANNER,
    UPDATE,
    Cell,
    IncompleteCell,
    simulate_need_turns,
)
from .individual_values import DIMENSIONS, category_means, initialize
from .llm_roles import digest, local_role_profile, write_json
from .school_bullying import incident_type
from .student_context import initial_persona

VERSION = "edumirror-initial-needs-v1"
SEEDS = tuple(range(11, 133, 11))
LEVELS = {"low": 3, "high": 6}
PRE_EXPOSURE = 1
LAST_EXPOSURE = 3
END = 6


def definition(seed, level):
    initial = initialize(seed)
    initial["current"] = {name: round(LEVELS[level] + 2 * unit(seed, VERSION, name), 4)
                          for name in DIMENSIONS}
    exposures = [incident_type(seed, turn, "s004") for turn in (2, 3)]
    return {"seed": seed, "place": "dormitory common room", "initial": initial,
            "persona": initial_persona(seed, "s004")["persona_description"],
            "incidents": ["none", *exposures, "none", "none", "none"]}


def _plan():
    return {"version": VERSION, "model": local_role_profile(),
            "contract_sha256": digest({"actions": ACTIONS, "incidents": INCIDENTS,
                                      "planner": PLANNER, "updater": UPDATE}),
            "cases": [{"seed": seed, "level": level, "definition": definition(seed, level)}
                      for seed in SEEDS for level in LEVELS],
            "protocol": {"minutes_per_turn": 20, "pre_exposure_turn": PRE_EXPOSURE,
                         "exposure_turns": [2, 3], "final_turn": END, "no_teacher_intervention": True,
                         "same_seed": ["personality", "desired levels", "exposure", "action outcome random stream"],
                         "initial_ranges": {key: [low, low + 2] for key, low in LEVELS.items()},
                         "primary_unit": "paired population seed", "exposure_is_fixed": True}}


def trajectory_metrics(initial, turns):
    states = [initial, *(turn["after"] for turn in turns)]
    start, exposed, end = (states[i] for i in (PRE_EXPOSURE, LAST_EXPOSURE, END))
    return {
        "exposure_change": fmean(exposed[key] - start[key] for key in DIMENSIONS),
        "recovery_change": fmean(end[key] - exposed[key] for key in DIMENSIONS),
        "net_change": fmean(end[key] - initial[key] for key in DIMENSIONS),
        "mean_step_volatility": fmean(abs(turn["after"][key] - turn["before"][key])
                                      for turn in turns for key in DIMENSIONS),
        "mean_proposed_volatility": fmean(abs(turn["proposed_deltas"][key])
                                          for turn in turns for key in DIMENSIONS),
        "boundary_fraction": fmean(turn["after"][key] in (0, 10) for turn in turns for key in DIMENSIONS),
    }


def _run_case(root, frozen, plan_hash, model):
    seed, level, case = (frozen[key] for key in ("seed", "level", "definition"))
    directory = root / f"seed-{seed:03d}" / level
    cell = Cell(directory, plan_hash, model, max_calls=120, version=VERSION)
    final, public, private = simulate_need_turns(cell, case, DIMENSIONS, "no_intervention")
    initial = case["initial"]["current"]
    report = {"seed": seed, "level": level, "plan_sha256": plan_hash, "initial": initial,
              "final": final, "private_turns": private, "public_turns": public,
              "metrics": trajectory_metrics(initial, private)}
    write_json(directory / "case.json", report)
    return report


def _stats(values):
    return {"n": len(values), "mean": fmean(values) if values else None,
            "sd": stdev(values) if len(values) > 1 else None}


def _summarize(root, plan, rows, failures, limit):
    indexed = {(row["seed"], row["level"]): row for row in rows}
    paired = [seed for seed in SEEDS[:limit] if all((seed, level) in indexed for level in LEVELS)]
    rows = [indexed[seed, level] for seed in paired for level in LEVELS]
    metrics = list(rows[0]["metrics"]) if rows else []
    result = {"version": VERSION, "status": "complete" if len(paired) == limit and not failures else "incomplete",
              "expected_pairs": limit, "paired_seeds": paired, "failures": failures,
              "plan_sha256": digest(plan), "protocol": plan["protocol"],
              "by_level": {level: {metric: _stats([indexed[seed, level]["metrics"][metric] for seed in paired])
                                    for metric in metrics} for level in LEVELS},
              "high_minus_low": {metric: _stats([indexed[seed, "high"]["metrics"][metric]
                                                 - indexed[seed, "low"]["metrics"][metric]
                                                 for seed in paired]) for metric in metrics},
              "paired_metrics": [{"seed": row["seed"], "level": row["level"], **row["metrics"]} for row in rows]}
    with (root / "figure5-points.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("seed", "level", "turn", "category", "value"))
        writer.writeheader()
        for row in rows:
            states = [row["initial"], *(turn["after"] for turn in row["private_turns"])]
            for turn, state in enumerate(states):
                for category, value in category_means(state).items():
                    writer.writerow({"seed": row["seed"], "level": row["level"], "turn": turn,
                                     "category": category, "value": value})
    write_json(root / "initial-needs-trajectories.json", result)
    return result


def run(root, limit, workers):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = _plan()
        path = root / "study-plan.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != plan:
            raise ValueError("frozen Figure 5 plan differs from the current protocol")
        if not path.exists():
            write_json(path, plan)
        plan_hash = digest(plan)
        jobs = plan["cases"][:limit * len(LEVELS)]
        rows, failures = [], []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_case, root, case, plan_hash, plan["model"]): case for case in jobs}
            for future in as_completed(futures):
                case = futures[future]
                try:
                    rows.append(future.result())
                except IncompleteCell as error:
                    failures.append({"seed": case["seed"], "level": case["level"], "reason": str(error)})
                if (len(rows) + len(failures)) % 2 == 0:
                    print(f"Figure 5: {len(rows)}/{len(jobs)} complete, {len(failures)} failed", flush=True)
        return _summarize(root, plan, rows, failures, limit)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the matched Figure 5 psychological trajectories")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--limit", type=int, default=len(SEEDS))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= len(SEEDS) or not 1 <= args.workers <= 12:
        parser.error("limit and workers must be between 1 and 12")
    result = run(args.directory.resolve(), args.limit, args.workers)
    return int(result["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
