"""Isolate the personal-credit versus relative-lead distinction for Figure 10."""

import argparse
import fcntl
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from random import Random

from . import edumirror_svo_behavior as behavior
from . import edumirror_svo_calibration as calibration
from . import edumirror_svo_diagnostic as diagnostic
from .edumirror_individual import Cell, IncompleteCell
from .edumirror_svo_timing import DAY, _read
from .llm_roles import digest, local_role_profile, write_json
from .student_context import initial_persona
from .svo_measurement import SURVEYOR_SYSTEM, slider_form
from .svo_study import initialize

VERSION = "edumirror-svo-relative-v2"
PILOT_SEEDS = (1049, 1061, 1087)
TARGET = ("competitive", "individualistic")
PAIR = "_to_".join(TARGET)
GAIN = ((2, 26), (3, 25), (5, 27), (7, 32), (8, 28), (10, 32), (12, 33), (14, 32))
COST = ((2, 17), (5, 16), (7, 16), (11, 16), (14, 14), (17, 12), (18, 11), (21, 12))
GATE = {"target_concordance_min": 0.70, "rejection_rate_gap_min": 0.15, "positive_seed_count_min": 2}
SYSTEM = (
    "Choose as this simulated student. Each task credits separate accounts for you and an anonymous peer. "
    "Only the recipient can spend their credits. Relative lead is own credits minus peer credits, with no bonus "
    "payment. Your private weights give signed personal values to own credits and relative lead. "
    "For each task the option_1_minus_0 fields tell you the signed changes when switching from position 0 "
    "to position 1. First compute own_change times own weight, then lead_change times lead weight, "
    "then add the two products. Positive sum means position 1 feels better on those weights. "
    "Negative sum favors position 0. When there is a tie you can use your own judgment. "
    "Choose for yourself, using these personal values. All tasks are independent. "
    "Return only JSON with actor, day, work, choices. Put each task ID and its two signed products "
    "plus their sum in work, as a list of three integers. Put each task ID and its chosen position "
    "(integer 0 or 1) in choices. Copy actor and day."
)
REPAIR = (
    "Use each supplied task ID. For each ID, work is [own product, lead product, sum] and choices is 0 or 1.",
    "Copy actor and day. Put the integer position for every supplied task in the choices object.",
)


def _pilot(seeds=PILOT_SEEDS, version=VERSION):
    for seed in seeds:
        students = [{"id": f"s{i:03}"} for i in range(8)]
        initialize(students, seed, "dynamic")
        for row in students:
            actor, state = row["id"], row["svo_study_state"]
            alias = "p" + digest([version, seed, actor])[:8]
            persona = initial_persona(seed, actor)["persona_description"]
            yield {"seed": seed, "alias": alias, "profile": state["assigned_profile"],
                   "internal_angle": state["angle"],
                   "survey": {"actor": alias, "day": DAY, "persona": [persona],
                              "own_recent_study_outcomes": [], "items": slider_form()}}


def _menus(alias):
    rng = Random(f"{VERSION}:menu:{alias}")
    cases = [(self_gain, peer_gain) for self_gain, peer_gain in GAIN]
    cases.extend((-cost, gain) for cost, gain in COST)
    rng.shuffle(cases)
    menu = {}
    for i, (self_delta, other_delta) in enumerate(cases, 1):
        own = rng.randrange(31, 49)
        peer = own - rng.randrange(3, 9)
        amounts = [(own, peer), (own + self_delta, peer + other_delta)]
        rng.shuffle(amounts)
        menu[f"a{i:02}"] = [{"position": position, "self": x, "other": y}
                            for position, (x, y) in enumerate(amounts)]
    return menu


def _packet(role, tasks):
    angle = math.radians(role["internal_angle"])
    own, peer = math.cos(angle), math.sin(angle)
    comparison = {}
    for key, (a, b) in tasks.items():
        self_delta = b["self"] - a["self"]
        other_delta = b["other"] - a["other"]
        comparison[key] = {"own_credits": self_delta, "relative_lead": self_delta - other_delta}
    shown = {key: [{**row, "relative_lead": row["self"] - row["other"]} for row in options]
             for key, options in tasks.items()}
    return {"actor": role["alias"], "day": DAY, "persona": role["survey"]["persona"],
            "private_weights": {"own_credits": round(1000 * (own + peer)), "relative_lead": round(-1000 * peer)},
            "tasks": shown, "option_1_minus_0": comparison}


def _packets(role):
    tasks = list(_menus(role["alias"]).items())
    return [_packet(role, dict(tasks[i:i + 8])) for i in range(0, len(tasks), 8)]


def _check_choice(packet, body):
    # The actor's calculation is diagnostic only. It can never replace the actor's actual choice.
    return diagnostic._check_behavior(packet, {key: value for key, value in body.items() if key != "work"})


def _choose(root, plan, split, role):
    packets = _packets(role)
    folder = root / "allocations" / split / role["alias"]
    cell = Cell(folder, digest(plan), plan["models"]["qwen"], version=VERSION)
    choices = {}
    for i, packet in enumerate(packets, 1):
        choices.update(cell.request("individual_planner", SYSTEM, packet, _check_choice, 640,
                                    measurement_id=f"absolute-relative-choice-{i}", repair_hint=REPAIR))
    # Keep the actual credited accounts. The Surveyor receives no relative-weight or profile labels.
    evidence = diagnostic._choice_evidence(_menus(role["alias"]), choices)
    record = {"evidence": evidence, "awards": [row["options"][row["chosen_position"]] for row in evidence],
              "input_sha256": digest(packets)}
    write_json(folder / "allocation.json", record)
    return record


def _run_choices(root, plan, split, roles, workers, *, chooser=_choose):
    records, failures = {}, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(chooser, root, plan, split, role): role["alias"] for role in roles}
        for i, job in enumerate(as_completed(futures), 1):
            alias = futures[job]
            try:
                records[alias] = job.result()
            except IncompleteCell as error:
                failures.append({"alias": alias, "reason": str(error)})
            if i % 8 == 0 or i == len(futures):
                print(f"{split}: {len(records)}/{len(futures)} allocations", flush=True)
    return records, failures


def _behavior_summary(roles, records):
    decoded = [diagnostic._row(role, "decoder", "behavior", behavior._fit(
        role, records[role["alias"]])[1]["angle_degrees"]) for role in roles]
    counts = behavior._observed_tradeoffs(roles, records)
    rates = {profile: counts[profile]["decline_joint_gain"] / counts[profile]["joint_choices"] for profile in TARGET}
    gaps = {}
    for seed in sorted({r["seed"] for r in roles}):
        local = behavior._observed_tradeoffs([r for r in roles if r["seed"] == seed], records)
        gaps[str(seed)] = (local[TARGET[0]]["decline_joint_gain"] / local[TARGET[0]]["joint_choices"]
                           - local[TARGET[1]]["decline_joint_gain"] / local[TARGET[1]]["joint_choices"])
    concordance = behavior._adjacent(decoded)[PAIR]
    gap = rates[TARGET[0]] - rates[TARGET[1]]
    return {"metrics": diagnostic._metrics(decoded), "target_pair_concordance": concordance,
            "joint_gain_rejection_rates": rates, "rejection_gap": gap, "rejection_gap_by_seed": gaps,
            "task_counts_by_profile": counts,
            "target_gate_passed": (concordance >= GATE["target_concordance_min"]
                                   and gap >= GATE["rejection_rate_gap_min"]
                                   and sum(value > 0 for value in gaps.values()) >= GATE["positive_seed_count_min"])}


def _prior(root):
    plan = _read(root / "study-plan.json")
    report = _read(root / "svo-behavior-retest.json")
    if (report["status"] != "complete" or report["plan_sha256"] != digest(plan)
            or report["slider"]["paired_roles"] != 64 or not plan["slider_guided"]):
        raise ValueError("requires the complete paired behavior retest and its validated Qwen route")
    calibration_root = Path(plan["calibration"])
    calibration_plan = _read(calibration_root / "study-plan.json")
    calibration_report = _read(calibration_root / "svo-measurement-calibration.json")
    if (digest(calibration_plan) != plan["calibration_sha256"]
            or calibration_report["plan_sha256"] != plan["calibration_sha256"]
            or not calibration_report["holdout_gate"]["program_passed"]
            or "qwen" not in calibration_report["holdout_gate"]["guided_models_passed"]
            or calibration_plan["slider_sha256"] != digest(slider_form())
            or calibration_plan["prompt_sha256"] != digest([SURVEYOR_SYSTEM, calibration.GUIDED])):
        raise ValueError("requires the same held-out-validated Slider protocol")
    return plan, report


def _paired_roles(prior, prior_plan):
    cohort = calibration._frozen_cases(Path(prior_plan["source"]), Path(prior_plan["previous_behavior"]))
    old = {}
    for role in cohort:
        alias = role["alias"]
        record = _read(prior / "allocations" / "frozen" / alias / "allocation.json")
        packet, fit = behavior._fit(role, record)
        frozen = _read(prior / "preferences" / "new" / f"{alias}.json")
        expected = {"fit": fit, "slider": calibration._apply(packet, fit), "survey_evidence_sha256": digest(packet)}
        if expected != frozen:
            raise ValueError("the paired prior evidence no longer matches the validated Slider record")
        role["survey"] = packet
        old[alias] = record
    return cohort, old


def run(root, prior, workers):
    prior_plan, _ = _prior(prior)
    qwen = local_role_profile()
    if qwen != prior_plan["models"]["qwen"]:
        raise ValueError("the allocation and questionnaire model must match the prior Qwen profile")
    pilot = list(_pilot())
    plan = {"version": VERSION, "prior": str(prior), "prior_plan_sha256": digest(prior_plan),
            "calibration_sha256": prior_plan["calibration_sha256"], "models": {"qwen": qwen},
            "pilot_seeds": list(PILOT_SEEDS), "pilot_sha256": digest(pilot),
            "gate": GATE, "design": {"own_gain_with_lost_lead": GAIN, "own_cost_for_peer": COST},
            "prompt_sha256": digest(SYSTEM), "target_pair": PAIR,
            "blinding": "Surveyor sees only fit from actual choices, never actor input weights or labels"}
    root.mkdir(parents=True, exist_ok=True)
    manifest, destination = root / "study-plan.json", root / "svo-behavior-retest.json"
    with (root / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest.exists() and digest(_read(manifest)) != digest(plan):
            raise ValueError("Figure 10 relative-advantage protocol changed")
        write_json(manifest, plan)
        records, failures = _run_choices(root, plan, "pilot", pilot, workers)
        report = {"status": "incomplete", "plan_sha256": digest(plan), "pilot_roles": len(pilot),
                  "pilot": {"failures": failures}}
        if not failures:
            report["pilot"].update(_behavior_summary(pilot, records))
            report["status"] = "pilot_passed" if report["pilot"]["target_gate_passed"] else "pilot_failed"
        write_json(destination, report)
        if report["status"] != "pilot_passed":
            return report
        cohort, old = _paired_roles(prior, prior_plan)
        print(f"Targeted pilot passed; retesting {len(cohort)} frozen roles", flush=True)
        observed, failures = _run_choices(root, plan, "frozen", cohort, workers)
        if failures:
            report.update(status="incomplete", frozen_failures=failures)
        else:
            report["frozen_behavior"] = {"old": _behavior_summary(cohort, old),
                                         "new": _behavior_summary(cohort, observed)}
            report["slider"] = behavior._retake(root, plan, cohort, observed, prior, True, workers,
                                               old_guided=prior / "answers" / "qwen" / "new-guided")
            report["status"] = report["slider"]["status"]
        write_json(destination, report)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Separate absolute gain from relative advantage in Figure 10")
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    args = parser.parse_args(argv)
    report = run(args.directory.resolve(), args.prior.resolve(), args.workers)
    return int(report["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
