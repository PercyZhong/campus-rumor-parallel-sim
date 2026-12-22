"""Compare equal splits with costly peer-favoring splits for Figure 10."""

import argparse
import fcntl
import math
from collections import Counter
from functools import partial
from pathlib import Path
from random import Random

from . import edumirror_svo_behavior as behavior
from . import edumirror_svo_diagnostic as diagnostic
from . import edumirror_svo_giving as giving
from . import edumirror_svo_relative as relative
from .edumirror_individual import Cell
from .edumirror_svo_timing import DAY, _read
from .llm_roles import digest, local_role_profile, write_json

VERSION = "edumirror-svo-balance-v1"
PILOT_SEEDS = (1171, 1187, 1201, 1213)
TARGET = "prosocial_to_altruistic"
LOWER_PAIRS = (relative.PAIR, giving.TARGET)
COSTS = (20, 24, 28, 29, 30, 31, 33, 37)
PEER_BONUS = 20
GATE = {"target_concordance_min": 0.75, "peer_favoring_gap_min": 0.30,
        "positive_seed_count_min": 3, "lower_pair_concordance_min": 0.70}
SYSTEM = (
    "Choose as this fictional student in an anonymous practice-credit allocation. Each row is "
    "a separate decision. Each person spends only their own credits. There is no bonus or reward "
    "for either division. One position divides credits equally. In the other position your own "
    "account loses the listed own_cost and the other student gains exactly 20 credits. This can "
    "reduce the combined credits, and the other student ends with a larger share. The private "
    "peer_bonus_value is how much those EXTRA 20 peer credits are worth to you, expressed in units "
    "of your own credits. It already includes the full 20-credit bonus. For each row compare "
    "this value directly with own_cost: if the value is greater, the extra peer credits compensate "
    "for the own cost on those preferences; if it is smaller, they are worth less than the cost. "
    "Consider the final split and make your own decision, including at a tie. Only the position "
    "you actually choose is awarded. Each options list is in position order 0 then 1, and each "
    "pair lists [own, peer] credits. Copy actor and day. Return only JSON with actor, day, and "
    "choices containing each supplied task ID and its selected integer position 0 or 1."
)
REPAIR = (
    "Use every supplied task ID. In choices enter integer 0 or 1 for each ID, and copy actor and day.",
    "Use peer_favoring_position only if you choose that outcome. The other position is the equal split.",
)


def _menus(alias):
    rng = Random(f"{VERSION}:menus:{alias}")
    costs = list(COSTS)
    rng.shuffle(costs)
    result = {}
    for i, cost in enumerate(costs, 1):
        base = rng.randrange(46, 65)
        options = [(base, base), (base - cost, base + PEER_BONUS)]
        rng.shuffle(options)
        result[f"e{i:02}"] = [{"position": position, "self": own, "other": peer}
                              for position, (own, peer) in enumerate(options)]
    return result


def _equal(option):
    return option["self"] == option["other"]


def _packet(role, menus):
    equivalent_own = PEER_BONUS * math.tan(math.radians(role["internal_angle"]))
    tasks = {}
    for key, options in menus.items():
        favor, equal = sorted(options, key=lambda x: x["self"])
        tasks[key] = {"own_cost": equal["self"] - favor["self"], "peer_favoring_position": favor["position"],
                      "options": [[option["self"], option["other"]] for option in options]}
    return {"actor": role["alias"], "day": DAY, "persona": role["survey"]["persona"],
            "peer_bonus_value": round(equivalent_own, 1), "tasks": tasks}


def _choose(root, plan, split, role, *, previous):
    alias = role["alias"]
    path = root / "allocations" / split / alias
    menus = _menus(alias)
    packet = _packet(role, menus)
    cell = Cell(path, digest(plan), plan["models"]["qwen"], version=VERSION)
    selected = cell.request("individual_planner", SYSTEM, packet, diagnostic._check_behavior, 440,
                            measurement_id="equal-or-peer-favoring-choice", repair_hint=REPAIR)
    anchors = previous[alias]["evidence"]
    evidence = anchors + diagnostic._choice_evidence(menus, selected)
    record = {"evidence": evidence, "awards": [row["options"][row["chosen_position"]] for row in evidence],
              "input_sha256": digest(packet), "prior_evidence_sha256": digest(anchors)}
    write_json(path / "allocation.json", record)
    return record


def _distribution(roles, records):
    table = {profile: {str(cost): {"peer_favoring": 0, "choices": 0} for cost in COSTS}
             for profile in diagnostic.ORDER}
    for role in roles:
        for row in records[role["alias"]]["evidence"]:
            a, b = row["options"]
            if _equal(a) == _equal(b):
                continue
            equal, favor = (a, b) if _equal(a) else (b, a)
            if favor["other"] - equal["other"] != PEER_BONUS or favor["self"] >= equal["self"]:
                continue
            pair = table[role["profile"]][str(equal["self"] - favor["self"])]
            pair["choices"] += 1
            pair["peer_favoring"] += int(row["chosen_position"] == favor["position"])
    return table


def _rates(counts):
    rates = {}
    for profile, by_cost in counts.items():
        total = sum(row["choices"] for row in by_cost.values())
        rates[profile] = sum(row["peer_favoring"] for row in by_cost.values()) / total if total else None
    return rates


def _summary(roles, records, *, new):
    decoded = [diagnostic._row(role, "decoder", "behavior", behavior._fit(
        role, records[role["alias"]])[1]["angle_degrees"]) for role in roles]
    pairs = behavior._adjacent(decoded)
    result = {"metrics": diagnostic._metrics(decoded), "pair_concordance": pairs}
    if new:
        counts = _distribution(roles, records)
        rates = _rates(counts)
        gap = rates["altruistic"] - rates["prosocial"]
        gaps = {}
        for seed in sorted({r["seed"] for r in roles}):
            local = _rates(_distribution([r for r in roles if r["seed"] == seed], records))
            gaps[str(seed)] = local["altruistic"] - local["prosocial"]
        result.update(peer_favoring_by_cost=counts, peer_favoring_rates=rates, peer_favoring_gap=gap,
                      peer_favoring_gap_by_seed=gaps,
                      gate_passed=(pairs[TARGET] >= GATE["target_concordance_min"]
                                   and gap >= GATE["peer_favoring_gap_min"]
                                   and sum(v > 0 for v in gaps.values()) >= GATE["positive_seed_count_min"]
                                   and min(pairs[p] for p in LOWER_PAIRS) >= GATE["lower_pair_concordance_min"]))
    return result


def _slider_reference(cohort):
    rows = [diagnostic._row(r, "oracle", "same_slider", diagnostic._ideal(r["internal_angle"])) for r in cohort]
    counts = {profile: dict(Counter(r["slider_angle"] for r in rows if r["profile"] == profile))
              for profile in diagnostic.ORDER}
    return {"metrics": diagnostic._metrics(rows), "pair_concordance": behavior._adjacent(rows),
            "score_counts_by_profile": counts}


def _prior(root):
    before = _read(root / "study-plan.json")
    report = _read(root / "svo-behavior-retest.json")
    if (before["version"] != giving.VERSION or before["giving_prompt_sha256"] != digest(giving.SYSTEM)
            or report["status"] != "complete" or report["plan_sha256"] != digest(before)
            or report["slider"]["paired_roles"] != 64):
        raise ValueError("requires the completed cost-of-giving retest as paired baseline")
    last, source = giving._prior(Path(before["prior"]))
    if (before["prior_plan_sha256"] != digest(last)
            or before["calibration_sha256"] != last["calibration_sha256"]
            or before["models"]["qwen"] != last["models"]["qwen"]):
        raise ValueError("the paired baseline must use the held-out-validated Slider routes")
    return before, source


def run(root, prior, workers):
    before, source = _prior(prior)
    qwen = local_role_profile()
    if qwen != before["models"]["qwen"]:
        raise ValueError("the allocation and guided Slider must use the prior project Qwen profile")
    pilot = list(relative._pilot(PILOT_SEEDS, VERSION))
    plan = {"version": VERSION, "prior": str(prior), "prior_plan_sha256": digest(before),
            "calibration_sha256": before["calibration_sha256"], "models": {"qwen": qwen},
            "pilot_seeds": list(PILOT_SEEDS), "pilot_sha256": digest(pilot), "gate": GATE,
            "target_pair": TARGET, "retained_pairs": LOWER_PAIRS, "own_costs": COSTS, "peer_bonus": PEER_BONUS,
            "balance_prompt_sha256": digest(SYSTEM), "prior_pilot_prompt_sha256": digest(giving.SYSTEM),
            "paired_evidence": "all 16 previous choices are retained; add eight equal/peer-favoring choices",
            "blinding": "Slider receives the estimated weights from choices only"}
    root.mkdir(parents=True, exist_ok=True)
    manifest, destination = root / "study-plan.json", root / "svo-behavior-retest.json"
    with (root / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest.exists() and digest(_read(manifest)) != digest(plan):
            raise ValueError("Figure 10 equal-split protocol changed")
        write_json(manifest, plan)
        prior_pilot, failures = relative._run_choices(root / "pilot-baseline", plan, "pilot", pilot, workers,
                                                       chooser=giving._choose)
        report = {"status": "incomplete", "plan_sha256": digest(plan), "pilot_roles": len(pilot),
                  "pilot": {"baseline_failures": failures}}
        if not failures:
            records, failures = relative._run_choices(root, plan, "pilot", pilot, workers,
                                                      chooser=partial(_choose, previous=prior_pilot))
            report["pilot"]["failures"] = failures
            if not failures:
                report["pilot"].update(old=_summary(pilot, prior_pilot, new=False),
                                       new=_summary(pilot, records, new=True))
                report["status"] = "pilot_passed" if report["pilot"]["new"]["gate_passed"] else "pilot_failed"
        write_json(destination, report)
        if report["status"] != "pilot_passed":
            return report
        cohort, old = relative._paired_roles(prior, source)
        print(f"Equal-split pilot passed; retesting {len(cohort)} frozen roles", flush=True)
        observed, failures = relative._run_choices(root, plan, "frozen", cohort, workers,
                                                   chooser=partial(_choose, previous=old))
        if failures:
            report.update(status="incomplete", frozen_failures=failures)
        else:
            report["frozen_behavior"] = {"old": _summary(cohort, old, new=False),
                                         "new": _summary(cohort, observed, new=True)}
            report["slider_reference"] = _slider_reference(cohort)
            report["slider"] = behavior._retake(root, plan, cohort, observed, prior, True, workers,
                                               old_guided=prior / "answers" / "qwen" / "new-guided")
            report["status"] = report["slider"]["status"]
        write_json(destination, report)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare equal and peer-favoring divisions for Figure 10")
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    args = parser.parse_args(argv)
    report = run(args.directory.resolve(), args.prior.resolve(), args.workers)
    return int(report["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
