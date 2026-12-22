"""Test new allocation behavior before applying the calibrated Figure 10 instrument."""

import argparse
import csv
import fcntl
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import pairwise
from pathlib import Path
from random import Random
from statistics import fmean

from . import edumirror_svo_calibration as calibration
from . import edumirror_svo_diagnostic as diagnostic
from .edumirror_individual import Cell, IncompleteCell
from .edumirror_svo_timing import DAY, _read
from .llm_roles import digest, local_role_profile, write_json
from .student_context import initial_persona
from .svo_measurement import SURVEYOR_SYSTEM, slider_form
from .svo_study import initialize

VERSION = "edumirror-svo-behavior-v1"
PILOT_SEEDS = (907, 919, 937)
TRADEOFFS = ((-6, 20), (-4, 16), (-3, 15), (-1, 18), (2, 17), (5, 16),
             (7, 16), (11, 16), (14, 14), (17, 12), (18, 11), (21, 12))
SYSTEM = (
    "You are this simulated student and make the actual choices in a private resource allocation task. "
    "Each option pays the shown workshop credits to your personal account and to an anonymous student's "
    "separate account. Each person can use only their own credits to fund practice activities. "
    "There is no combined budget or public recognition. Each decision is applied independently. "
    "Your frozen role's private weights describe how much an extra credit in each account matters to you. "
    "Higher own credits help your own goal. A negative weight on the other account means that a larger "
    "advantage for the other student can make a choice less appealing to you. Consider both signed "
    "trade-offs. To compare option 1 with option 0, multiply each credit difference by its corresponding "
    "private weight and consider their sum. Make your own choice; your final choice alone is settled. "
    "Return only JSON with actor, day and choices. Copy the actor and day from the packet. For choices "
    "include every supplied task ID with an integer 0 or 1."
)
GATE = {"overall_concordance_at_least": 0.75, "each_adjacent_concordance_at_least": 0.60,
        "strictly_ordered_profile_means": True}


def _pilot_cases():
    for seed in PILOT_SEEDS:
        students = [{"id": f"s{i:03d}"} for i in range(8)]
        initialize(students, seed, "dynamic")
        for student in students:
            actor, state = student["id"], student["svo_study_state"]
            alias = "p" + digest([VERSION, seed, actor])[:8]
            persona = initial_persona(seed, actor)["persona_description"]
            survey = {"actor": alias, "day": DAY, "persona": [persona],
                      "own_recent_study_outcomes": [], "items": slider_form()}
            yield {"seed": seed, "alias": alias, "profile": state["assigned_profile"],
                   "internal_angle": state["angle"], "survey": survey}


def _menus(alias):
    rng = Random(f"{VERSION}:menus:{alias}")
    order = list(TRADEOFFS)
    rng.shuffle(order)
    options = {}
    for i, (cost, benefit) in enumerate(order, 1):
        own, other = rng.randrange(27, 47), rng.randrange(9, 23)
        amounts = [(own, other), (own - cost, other + benefit)]
        rng.shuffle(amounts)
        options[f"a{i:02}"] = [{"position": n, "self": x, "other": y}
                                for n, (x, y) in enumerate(amounts)]
    return options


def _packet(role):
    angle = math.radians(role["internal_angle"])
    tasks = _menus(role["alias"])
    differences = {key: {account: b[account] - a[account] for account in ("self", "other")}
                   for key, (a, b) in tasks.items()}
    return {"actor": role["alias"], "day": DAY, "persona": role["survey"]["persona"],
            "private_weights": {"self": round(math.cos(angle), 4), "other": round(math.sin(angle), 4)},
            "tasks": tasks, "option_1_minus_0": differences}


def _allocate(root, plan, split, role):
    path = root / "allocations" / split / role["alias"]
    packet = _packet(role)
    cell = Cell(path, digest(plan), plan["models"]["qwen"], version=VERSION)
    choices = cell.request("individual_planner", SYSTEM, packet, diagnostic._check_behavior, 420,
                           measurement_id="resource-choice", repair_hint=diagnostic.BEHAVIOR_REPAIR)
    evidence = diagnostic._choice_evidence(packet["tasks"], choices)
    record = {"evidence": evidence, "awards": [
        row["options"][row["chosen_position"]] for row in evidence], "input_sha256": digest(packet)}
    write_json(path / "allocation.json", record)
    return record


def _fit(role, record):
    packet = {**role["survey"], "independent_resource_choices": record["evidence"]}
    return packet, calibration._infer(packet)


def _adjacent(rows):
    groups = {p: [row["slider_angle"] for row in rows if row["profile"] == p] for p in diagnostic.ORDER}
    return {f"{low}_to_{high}": fmean(int(a < b) + 0.5 * (a == b) for a in groups[low] for b in groups[high])
            for low, high in pairwise(diagnostic.ORDER)}


def _observed_tradeoffs(roles, records):
    counts = {p: {"pay_for_other": 0, "cost_choices": 0, "decline_joint_gain": 0, "joint_choices": 0}
              for p in diagnostic.ORDER}
    for role in roles:
        counter = counts[role["profile"]]
        for task in records[role["alias"]]["evidence"]:
            low, high = sorted(task["options"], key=lambda row: row["other"])
            chose_high = task["chosen_position"] == high["position"]
            if high["self"] < low["self"]:
                counter["cost_choices"] += 1
                counter["pay_for_other"] += int(chose_high)
            elif high["self"] > low["self"]:
                counter["joint_choices"] += 1
                counter["decline_joint_gain"] += int(not chose_high)
    return counts


def _behavior_summary(roles, records):
    decoded = [diagnostic._row(role, "decoder", "behavior", _fit(role, records[role["alias"]])[1]["angle_degrees"])
               for role in roles]
    metrics = diagnostic._metrics(decoded)
    means = [metrics["profile_means"][p] for p in diagnostic.ORDER]
    adjacent = _adjacent(decoded)
    passed = (metrics["cross_profile_concordance"] >= GATE["overall_concordance_at_least"]
              and all(a < b for a, b in pairwise(means))
              and min(adjacent.values()) >= GATE["each_adjacent_concordance_at_least"])
    return {"metrics": metrics, "adjacent_concordance": adjacent, "gate_passed": passed,
            "task_counts_by_profile": _observed_tradeoffs(roles, records)}


def _run_choices(root, plan, split, roles, workers):
    records, failures = {}, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_allocate, root, plan, split, role): role["alias"] for role in roles}
        for i, future in enumerate(as_completed(futures), 1):
            alias = futures[future]
            try:
                records[alias] = future.result()
            except IncompleteCell as error:
                failures.append({"alias": alias, "reason": str(error)})
            if i % 8 == 0 or i == len(futures):
                print(f"{split}: {len(records)}/{len(futures)} allocation records", flush=True)
    return records, failures


def _retake(root, plan, cohort, records, archive, guided, workers, *, old_guided=None):
    rows, failures, futures = [], [], {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for role in cohort:
            alias = role["alias"]
            old_packet = role["survey"]
            new_packet, fit = _fit(role, records[alias])
            old_fit = calibration._infer(old_packet)
            for mode, packet, estimate in [("old", old_packet, old_fit), ("new", new_packet, fit)]:
                scored = calibration._apply(packet, estimate)
                rows.append(diagnostic._row(role, "program", mode, scored["angle_degrees"]))
                write_json(root / "preferences" / mode / f"{alias}.json",
                           {"fit": estimate, "slider": scored, "survey_evidence_sha256": digest(packet)})
            if guided:
                directory = old_guided if old_guided is not None else archive / "answers" / "qwen" / "frozen-guided"
                direct = _read(directory / alias / "answer.json")
                rows.append(diagnostic._row(role, "qwen", "old", direct["angle_degrees"]))
                f = pool.submit(diagnostic._survey, root, plan, "qwen", "new-guided",
                                calibration._guided_packet(new_packet, fit), system=calibration.GUIDED)
                futures[f] = role
        for i, f in enumerate(as_completed(futures), 1):
            role = futures[f]
            try:
                scored = f.result()
            except IncompleteCell as error:
                failures.append({"alias": role["alias"], "reason": str(error)})
            else:
                rows.append(diagnostic._row(role, "qwen", "new", scored["angle_degrees"]))
            if i % 16 == 0 or i == len(futures):
                print(f"frozen: {i - len(failures)}/{len(futures)} guided Slider answers", flush=True)
    rows.sort(key=lambda row: (row["model"], row["mode"], row["alias"]))
    with (root / "figure10-behavior-points.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if failures:
        return {"status": "incomplete", "failures": failures}
    by_model = {}
    for model in ("program", "qwen") if guided else ("program",):
        old, new = ([r for r in rows if (r["model"], r["mode"]) == (model, mode)] for mode in ("old", "new"))
        by_model[model] = {"old": diagnostic._metrics(old), "new": diagnostic._metrics(new),
                           "paired": calibration._paired(old, new)}
        if old_guided is not None:
            by_model[model]["pair_concordance"] = {"old": _adjacent(old), "new": _adjacent(new)}
    return {"status": "complete", "models": by_model, "paired_roles": len(cohort)}


def run(root, calibration_root, workers):
    previous_plan = _read(calibration_root / "study-plan.json")
    previous = _read(calibration_root / "svo-measurement-calibration.json")
    if (previous["status"] != "complete" or previous["plan_sha256"] != digest(previous_plan)
            or not previous["holdout_gate"]["program_passed"]
            or previous_plan["slider_sha256"] != digest(slider_form())
            or previous_plan["prompt_sha256"] != digest([SURVEYOR_SYSTEM, calibration.GUIDED])):
        raise ValueError("requires the validated, unmodified Slider measurement calibration")
    qwen = local_role_profile()
    if previous_plan["models"]["qwen"] != qwen:
        raise ValueError("archived roles and guided survey must use the same project Qwen")
    pilot = list(_pilot_cases())
    guided = "qwen" in previous["holdout_gate"]["guided_models_passed"]
    plan = {"version": VERSION, "calibration": str(calibration_root), "calibration_sha256": digest(previous_plan),
            "source": previous_plan["source"], "previous_behavior": previous_plan["archive"],
            "models": {"qwen": qwen}, "pilot_seeds": list(PILOT_SEEDS), "pilot_sha256": digest(pilot),
            "tradeoffs": TRADEOFFS, "allocation_prompt_sha256": digest(SYSTEM),
            "ordered_profiles": list(diagnostic.ORDER), "pilot_gate": GATE, "slider_guided": guided,
            "selection": "implemented option comes from the actor response, with no program override",
            "measurement": "passed calibration, using settled credits only"}
    root.mkdir(parents=True, exist_ok=True)
    path = root / "study-plan.json"
    result_path = root / "svo-behavior-retest.json"
    with (root / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # JSON stores the frozen trade-off tuples as lists.
        if path.exists() and digest(_read(path)) != digest(plan):
            raise ValueError("Figure 10 behavior protocol changed after capture")
        write_json(path, plan)
        report = {"status": "incomplete", "plan_sha256": digest(plan), "pilot_roles": len(pilot)}
        records, failures = _run_choices(root, plan, "pilot", pilot, workers)
        report["pilot"] = {"failures": failures, "gate_passed": False}
        if not failures:
            report["pilot"].update(_behavior_summary(pilot, records))
            report["status"] = "pilot_passed" if report["pilot"]["gate_passed"] else "pilot_failed"
        write_json(result_path, report)
        if not report["pilot"]["gate_passed"]:
            return report
        cohort = calibration._frozen_cases(Path(plan["source"]), Path(plan["previous_behavior"]))
        print(f"Pilot passed; retesting {len(cohort)} frozen roles", flush=True)
        new, failures = _run_choices(root, plan, "frozen", cohort, workers)
        if failures:
            report.update(status="incomplete", frozen_failures=failures)
        else:
            old = {a["alias"]: {"evidence": a["survey"]["independent_resource_choices"]} for a in cohort}
            report["frozen_behavior"] = {"old": _behavior_summary(cohort, old),
                                         "new": _behavior_summary(cohort, new)}
            report["slider"] = _retake(root, plan, cohort, new, calibration_root, guided, workers)
            report["status"] = report["slider"]["status"]
        write_json(result_path, report)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pilot and retest autonomous Figure 10 resource allocations")
    parser.add_argument("directory", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    args = parser.parse_args(argv)
    report = run(args.directory.resolve(), args.calibration.resolve(), args.workers)
    return int(report["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
