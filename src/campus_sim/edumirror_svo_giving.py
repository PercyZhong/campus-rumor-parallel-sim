"""Test graded personal costs of giving with the calibrated Figure 10 measurement."""

import argparse
import fcntl
import math
from functools import partial
from pathlib import Path
from random import Random

from . import edumirror_svo_behavior as behavior
from . import edumirror_svo_diagnostic as diagnostic
from . import edumirror_svo_relative as relative
from .edumirror_individual import Cell
from .edumirror_svo_timing import DAY, _read
from .llm_roles import digest, local_role_profile, write_json

VERSION = "edumirror-svo-giving-v1"
PILOT_SEEDS = (1103, 1129, 1151)
TARGET = "individualistic_to_prosocial"
COSTS = (2, 4, 7, 10, 12, 17, 24, 32)
PEER_GAIN = 20
GATE = {"target_concordance_min": 0.75, "giving_gap_min": 0.20,
        "positive_seed_count_min": 2, "relative_pair_concordance_min": 0.70}
SYSTEM = (
    "You are making real choices for this simulated student's separate practice account. "
    "An anonymous peer can spend only the credits in their own account. Every task has one "
    "choice that keeps all your credits and another that costs you some credits and gives the peer "
    "20 additional credits. Each task is independent, with no public recognition or extra reward. "
    "Use the private values of one own credit and one peer credit to guide your decisions. "
    "First find the personal value of the extra 20 peer credits by multiplying 20 by your "
    "peer_credit_value, keeping its sign. Then for each task compare this benefit with the "
    "personal value of its own cost (own_cost times own_credit_value). If the benefit exceeds "
    "the cost, the giving position is more attractive on those values. If the cost exceeds the "
    "benefit, keeping your credits is more attractive. Use your own judgment for ties. "
    "Submit your actual choices. Each option is listed as [own credits, peer credits] in order "
    "from position 0 to position 1. Return only JSON with actor, day, and choices. In choices "
    "include each supplied task ID and your selected integer position 0 or 1. Copy actor and day."
)
REPAIR = (
    "Copy actor and day exactly. Put all supplied task IDs in choices, each with integer 0 or 1.",
    "Use the listed giving_position when you choose to give and the other integer when you choose to keep.",
)


def _is_joint(options):
    a, b = options
    return (a["self"] - b["self"]) * (a["other"] - b["other"]) > 0


def _gain_menus(alias):
    return {key: options for key, options in relative._menus(alias).items() if _is_joint(options)}


def _giving_menus(alias):
    rng = Random(f"{VERSION}:menu:{alias}")
    order = list(COSTS)
    rng.shuffle(order)
    menus = {}
    for index, cost in enumerate(order, 1):
        own, peer = rng.randrange(62, 70), rng.randrange(4, 8)
        amounts = [(own, peer), (own - cost, peer + PEER_GAIN)]
        rng.shuffle(amounts)
        menus[f"g{index:02}"] = [{"position": position, "self": a, "other": b}
                                 for position, (a, b) in enumerate(amounts)]
    return menus


def _giving_packet(role, menus):
    angle = math.radians(role["internal_angle"])
    tasks = {}
    for key, options in menus.items():
        give, keep = sorted(options, key=lambda row: row["self"])
        tasks[key] = {"own_cost": keep["self"] - give["self"], "giving_position": give["position"],
                      "options": [[option["self"], option["other"]] for option in options]}
    return {"actor": role["alias"], "day": DAY, "persona": role["survey"]["persona"],
            "private_values": {"own_credit_value": 100, "peer_credit_value": round(100 * math.tan(angle))},
            "tasks": tasks}


def _choose(root, plan, split, role, *, archived=None):
    alias = role["alias"]
    folder = root / "allocations" / split / alias
    cell = Cell(folder, digest(plan), plan["models"]["qwen"], version=VERSION)
    menus = _giving_menus(alias)
    giving = _giving_packet(role, menus)
    packets = [giving]
    if archived is None:
        gain_menus = _gain_menus(alias)
        gain = relative._packet(role, gain_menus)
        choices = cell.request("individual_planner", relative.SYSTEM, gain, relative._check_choice, 640,
                               measurement_id="relative-choice", repair_hint=relative.REPAIR)
        anchors = diagnostic._choice_evidence(gain_menus, choices)
        packets.insert(0, gain)
    else:
        anchors = [row for row in archived[alias]["evidence"] if _is_joint(row["options"])]
        if [row["options"] for row in anchors] != list(_gain_menus(alias).values()):
            raise ValueError(f"prior relative-lead menus changed for {alias}")
    responses = cell.request("individual_planner", SYSTEM, giving, diagnostic._check_behavior, 400,
                             measurement_id="giving-choice", repair_hint=REPAIR)
    evidence = anchors + diagnostic._choice_evidence(menus, responses)
    record = {"evidence": evidence, "awards": [row["options"][row["chosen_position"]] for row in evidence],
              "input_sha256": digest(packets), "relative_evidence_sha256": digest(anchors),
              "relative_evidence_source": "new_pilot_choices" if archived is None else "prior_frozen_choices"}
    write_json(folder / "allocation.json", record)
    return record


def _breakdown(roles, records):
    counts = {profile: {} for profile in diagnostic.ORDER}
    for role in roles:
        for row in records[role["alias"]]["evidence"]:
            if _is_joint(row["options"]):
                continue
            give, keep = sorted(row["options"], key=lambda option: option["self"])
            cost = keep["self"] - give["self"]
            cost_counts = counts[role["profile"]].setdefault(str(cost), {"give": 0, "choices": 0})
            cost_counts["give"] += int(row["chosen_position"] == give["position"])
            cost_counts["choices"] += 1
    return counts


def _behavior_summary(roles, records):
    decoded = [diagnostic._row(role, "decoder", "behavior", behavior._fit(
        role, records[role["alias"]])[1]["angle_degrees"]) for role in roles]
    counts = behavior._observed_tradeoffs(roles, records)
    rates = {p: counts[p]["pay_for_other"] / counts[p]["cost_choices"] for p in diagnostic.ORDER}
    gaps = {}
    for seed in sorted({r["seed"] for r in roles}):
        local = behavior._observed_tradeoffs([r for r in roles if r["seed"] == seed], records)
        gaps[str(seed)] = (local["prosocial"]["pay_for_other"] / local["prosocial"]["cost_choices"]
                           - local["individualistic"]["pay_for_other"] / local["individualistic"]["cost_choices"])
    pairs = behavior._adjacent(decoded)
    gap = rates["prosocial"] - rates["individualistic"]
    return {"metrics": diagnostic._metrics(decoded), "pair_concordance": pairs, "giving_rates": rates,
            "giving_gap": gap, "giving_gap_by_seed": gaps, "giving_by_own_cost": _breakdown(roles, records),
            "task_counts_by_profile": counts,
            "target_gate_passed": (pairs[TARGET] >= GATE["target_concordance_min"]
                                   and gap >= GATE["giving_gap_min"]
                                   and sum(value > 0 for value in gaps.values()) >= GATE["positive_seed_count_min"]
                                   and pairs[relative.PAIR] >= GATE["relative_pair_concordance_min"])}


def _prior(root):
    plan = _read(root / "study-plan.json")
    report = _read(root / "svo-behavior-retest.json")
    if (plan["version"] != relative.VERSION or plan["prompt_sha256"] != digest(relative.SYSTEM)
            or report["status"] != "complete" or report["plan_sha256"] != digest(plan)
            or report["slider"]["paired_roles"] != 64):
        raise ValueError("requires the completed relative-advantage retest as paired baseline")
    behavior_plan, _ = relative._prior(Path(plan["prior"]))
    if (plan["prior_plan_sha256"] != digest(behavior_plan)
            or plan["calibration_sha256"] != behavior_plan["calibration_sha256"]
            or plan["models"]["qwen"] != behavior_plan["models"]["qwen"]):
        raise ValueError("prior relative-advantage evidence must use the calibrated Slider routes")
    return plan, behavior_plan


def run(root, prior, workers):
    previous, behavior_plan = _prior(prior)
    qwen = local_role_profile()
    if qwen != previous["models"]["qwen"]:
        raise ValueError("the simulation and guided Slider must use the same project Qwen as the prior retest")
    pilot = list(relative._pilot(PILOT_SEEDS, VERSION))
    plan = {"version": VERSION, "prior": str(prior), "prior_plan_sha256": digest(previous),
            "calibration_sha256": previous["calibration_sha256"], "models": {"qwen": qwen},
            "pilot_seeds": list(PILOT_SEEDS), "pilot_sha256": digest(pilot), "gate": GATE,
            "target_pair": TARGET, "retained_pair": relative.PAIR, "giving_costs": COSTS, "peer_gain": PEER_GAIN,
            "giving_prompt_sha256": digest(SYSTEM), "relative_prompt_sha256": digest(relative.SYSTEM),
            "paired_evidence": "replace eight giving choices; keep all eight prior relative-lead choices for each role",
            "blinding": "Slider sees only fit from actual account choices, without internal angles or labels"}
    root.mkdir(parents=True, exist_ok=True)
    manifest, destination = root / "study-plan.json", root / "svo-behavior-retest.json"
    with (root / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest.exists() and digest(_read(manifest)) != digest(plan):
            raise ValueError("Figure 10 giving protocol changed")
        write_json(manifest, plan)
        records, failures = relative._run_choices(root, plan, "pilot", pilot, workers, chooser=_choose)
        report = {"status": "incomplete", "plan_sha256": digest(plan), "pilot_roles": len(pilot),
                  "pilot": {"failures": failures}}
        if not failures:
            report["pilot"].update(_behavior_summary(pilot, records))
            report["status"] = "pilot_passed" if report["pilot"]["target_gate_passed"] else "pilot_failed"
        write_json(destination, report)
        if report["status"] != "pilot_passed":
            return report
        cohort, old = relative._paired_roles(prior, behavior_plan)
        print(f"Giving pilot passed; retesting {len(cohort)} frozen roles", flush=True)
        observed, failures = relative._run_choices(root, plan, "frozen", cohort, workers,
                                                   chooser=partial(_choose, archived=old))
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
    parser = argparse.ArgumentParser(description="Test graded giving costs in the Figure 10 retest")
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    args = parser.parse_args(argv)
    report = run(args.directory.resolve(), args.prior.resolve(), args.workers)
    return int(report["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
