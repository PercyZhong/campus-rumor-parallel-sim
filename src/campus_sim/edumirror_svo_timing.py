"""Compare live and deferred Slider surveys against the same committed state."""

import argparse
import asyncio
import csv
import fcntl
import json
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import fmean, stdev

from society0.kernel.observation import Observation
from society0.kernel.runner import run_plan

from .analysis import export
from .domain import Config
from .edumirror_individual import Cell, IncompleteCell
from .edumirror_svo_agreement import agreement
from .llm_roles import digest, local_role_profile, write_json
from .plan import build
from .role_snapshots import read_snapshot_rows
from .surveyor import _packet, load_survey_input
from .svo_measurement import SURVEYOR_SYSTEM, score_slider, slider_form, slider_request
from .svo_settings import ELECTION
from .svo_study import SCENARIO

VERSION = "edumirror-slider-timing-v1"
DAY = 2
END = 3
STUDENTS = 8
SEEDS = tuple(range(11, 89, 11))
MODES = ("in_situ", "post_hoc")
REPAIR_HINT = (
    'Use exactly the object shape {"actor":"ID","day":2,'
    '"choices":{"q1":0,"q2":0,"q3":0,"q4":0,"q5":0,"q6":0}}. '
    "The zeroes are structural examples only. Choose the actual option independently for each question."
)


def _config(seed, model):
    return {"seed": seed, "scenario": SCENARIO, "svo_setting": ELECTION, "svo_mode": "dynamic",
            "end": END, "n_students": STUDENTS, "class_size": STUDENTS, "n_staff": 1,
            "driver": "rule", "specialized_driver": "llm", "model_provider": "local", "model_id": model,
            "max_model_calls": STUDENTS * END * 4}


def _plan():
    model = local_role_profile()
    return {"version": VERSION, "model": model, "scenarios": [_config(seed, model["model"]) for seed in SEEDS],
            "instrument_sha256": digest(slider_form()), "prompt_sha256": digest(SURVEYOR_SYSTEM),
            "protocol": {"survey_day": DAY, "final_day": END, "setting": ELECTION,
                         "same_packet_and_prompt": True, "survey_answers_visible_to_planner": False,
                         "survey_order": ["before day 3", "after the run, with the same day-2 evidence"],
                         "primary_unit": "population seed", "measurement_modes": list(MODES)}}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _live_packets(run):
    with Observation(run) as observation:
        status = observation.status()
        if status["failed"] or status["complete"]["step"] != DAY:
            raise ValueError("in-situ survey requires the exact committed day")
        rows = observation.reader.read(lambda view: read_snapshot_rows(view, DAY))
    grouped = defaultdict(list)
    for record in rows:
        if record["role"] == "student":
            grouped[record["actor"]].append(record)
    packets = [_packet(actor, DAY, history) for actor, history in sorted(grouped.items())]
    return status["complete"], packets


def _survey(cell, packets, mode):
    if len(packets) != STUDENTS:
        raise ValueError("Slider measurement requires all eight actors at the frozen day")
    return {packet["actor"]: cell.request("surveyor", SURVEYOR_SYSTEM, slider_request(packet),
                                          score_slider, 640, measurement_id=mode, repair_hint=REPAIR_HINT)
            for packet in packets}


def _run_case(root, plan_hash, model, config):
    seed = config["seed"]
    run = root / f"seed-{seed:03d}" / "simulation"
    if run.exists():
        path = run / "runner-status.json"
        status = _read(path) if path.exists() else {}
        if status.get("status") != "completed":
            archive = run.parent / "failed-attempts"
            archive.mkdir(exist_ok=True)
            run.rename(archive / uuid.uuid4().hex[:10])
    cell = Cell(run, plan_hash, model, max_calls=150, version=VERSION)
    live_path = run / "in-situ-slider.json"

    def committed(step):
        if step != DAY:
            return
        location, packets = _live_packets(run)
        score = _survey(cell, packets, "in_situ")
        write_json(live_path, {"plan_sha256": plan_hash, "committed": location,
                               "packet_sha256": {p["actor"]: p["sha256"] for p in packets}, "scores": score})

    if not run.exists():
        asyncio.run(run_plan(run, build(config, on_committed=committed)))
    captured = _read(run / "runner.json")["contract"]["configuration"]["plugins"]["campus"]
    if Config.parse(captured) != Config.parse(config):
        raise ValueError("archived run differs from its timing condition")
    live = _read(live_path)
    summary = export(run)
    source = load_survey_input(run, days=[DAY])
    packets = source["packets"]
    if (live["plan_sha256"] != plan_hash or live["committed"]["run_id"] != source["run_id"]
            or live["committed"]["step"] != DAY or source["complete_steps"] != END
            or live["packet_sha256"] != {p["actor"]: p["sha256"] for p in packets}):
        raise ValueError("archived evidence differs between the timing conditions")
    after = _survey(cell, packets, "post_hoc")
    rows = []
    for actor, scored in after.items():
        trajectory = summary["svo_study"]["actors"][actor]
        state = next(row for row in trajectory["trajectory"] if row["day"] == DAY)
        angle = state["orientation"]["angle_degrees"]
        rows.append({"seed": seed, "actor": actor, "day": DAY, "profile": trajectory["initial"]["assigned_profile"],
                     "internal_angle": angle, "evidence_sha256": live["packet_sha256"][actor],
                     "in_situ": live["scores"][actor], "post_hoc": scored})
    write_json(run.parent / "timing-pairs.json", {"plan_sha256": plan_hash, "run_id": source["run_id"], "rows": rows})
    return rows


def _mode_rows(rows, mode):
    return [{"seed": row["seed"], "internal_angle": row["internal_angle"],
             "slider_angle": row[mode]["angle_degrees"],
             "slider_minus_internal": round(row[mode]["angle_degrees"] - row["internal_angle"], 6)}
            for row in rows]


def _summarize(root, plan, rows, failures, limit):
    rows.sort(key=lambda row: (row["seed"], row["actor"]))
    metrics = {mode: agreement(_mode_rows(rows, mode)) for mode in MODES} if rows else {}
    paired_seeds = sorted({row["seed"] for row in rows})
    by_seed = {}
    for seed in paired_seeds:
        pairs = [row for row in rows if row["seed"] == seed]
        errors = {mode: fmean(abs(row[mode]["angle_degrees"] - row["internal_angle"]) for row in pairs)
                  for mode in MODES}
        by_seed[str(seed)] = errors["in_situ"] - errors["post_hoc"]
    deltas = list(by_seed.values())
    report = {"version": VERSION, "status": "complete" if not failures and len(paired_seeds) == limit else "incomplete",
              "planned_seed_count": limit, "paired_seeds": paired_seeds, "paired_actors": len(rows),
              "mode_agreement": metrics, "by_seed_in_situ_minus_post_hoc_mae_degrees": by_seed,
              "paired_mae_difference": {"mean": fmean(deltas) if deltas else None,
                                        "sd": stdev(deltas) if len(deltas) > 1 else None},
              "mean_absolute_mode_difference_degrees": fmean(abs(row["in_situ"]["angle_degrees"]
                                                                 - row["post_hoc"]["angle_degrees"])
                                                               for row in rows) if rows else None,
              "protocol": plan["protocol"], "failures": failures, "plan_sha256": digest(plan)}
    with (root / "figure10-timing-points.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seed", "actor", "day", "profile", "internal_angle", *MODES))
        for row in rows:
            writer.writerow([*(row[key] for key in ("seed", "actor", "day", "profile", "internal_angle")),
                             *(row[mode]["angle_degrees"] for mode in MODES)])
    write_json(root / "svo-timing-agreement.json", report)
    return report


def run(root, limit, workers):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = _plan()
        path = root / "study-plan.json"
        if path.exists() and _read(path) != plan:
            raise ValueError("frozen Figure 10 timing plan differs from the current protocol")
        if not path.exists():
            write_json(path, plan)
        plan_hash = digest(plan)
        rows, failures = [], []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_case, root, plan_hash, plan["model"], config): config["seed"]
                       for config in plan["scenarios"][:limit]}
            for index, future in enumerate(as_completed(futures), start=1):
                seed = futures[future]
                try:
                    rows.extend(future.result())
                except (IncompleteCell, RuntimeError) as error:
                    failures.append({"seed": seed, "error": type(error).__name__})
                print(f"Figure 10 timing: {index-len(failures)}/{limit} complete, {len(failures)} failed", flush=True)
        return _summarize(root, plan, rows, failures, limit)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run in-situ and post-hoc Slider measurement at the same day")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--limit", type=int, default=len(SEEDS))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= len(SEEDS) or not 1 <= args.workers <= len(SEEDS):
        parser.error("limit and workers must be between 1 and 8")
    result = run(args.directory.resolve(), args.limit, args.workers)
    return int(result["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
