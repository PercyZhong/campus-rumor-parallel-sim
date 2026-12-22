"""Test a high-angle extension to the Figure 10 Slider with fixed choice evidence."""

import argparse
import csv
import fcntl
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from random import Random
from statistics import fmean

from . import edumirror_svo_balance as balance
from . import edumirror_svo_behavior as behavior
from . import edumirror_svo_calibration as calibration
from . import edumirror_svo_diagnostic as diagnostic
from . import edumirror_svo_relative as relative
from .edumirror_individual import Cell, IncompleteCell
from .edumirror_svo_timing import DAY, _read
from .llm_roles import digest, local_role_profile, write_json
from .models import _json_object_prefix
from .svo_measurement import score_slider, slider_form
from .svo_study import PROFILES

VERSION = "edumirror-svo-slider-extension-v2"
HOLDOUT_SEED = 1399
HOLDOUT_PER_PROFILE = 12
PEER_GAIN = 20
COSTS = (-6, -5, -4, -2, 1, 4, 7, 10, 14, 18, 22, 25, 27, 29, 30, 31, 32, 34, 36, 38)
BLOCK_SIZE = 10
GATE = {"top_pair_min": 0.80, "top_pair_gain_min": 0.08, "top_pair_gain_fraction_near_ceiling": 0.5,
        "top_tie_fraction_of_baseline_max": 0.5,
        "max_lower_pair_loss": 0.08, "max_correlation_loss": 0.02, "mae_change_ci_upper_below": 0}
SUPPLEMENT = (
    "Answer these allocation choices for a fictional actor using the preference estimated from "
    "their past choices. Each independent item contains a peer-gain option with exactly 20 more "
    "peer credits. Position 0 or 1 is listed in peer_gain_position. own_cost is the signed "
    "number of own credits lost by switching to that option. Negative cost means you gain own "
    "credits too. peer_gain_value_in_own_credits is the estimated value of the entire extra 20 "
    "peer credits in own-credit units. Use this comparison for each item: if that value is "
    "greater than own_cost, choose peer_gain_position; if it is less, choose the opposite "
    "position. For exact equality, choose the option with higher own credits, then the smaller "
    "position. For example, a value of 27.5 exceeds a cost of 27 but is below a cost of 29. "
    "An option shows [own, peer] credits. Copy actor and day. Return only JSON with actor, day, "
    "and choices containing one integer position (0 or 1) for each supplied item ID."
)
REPAIR = (
    "Copy actor and day. Include every provided item ID, with each value an integer position, 0 or 1.",
    "If the peer gain is worth less than its own cost, use the position opposite to peer_gain_position.",
)


def _held_out(seed=HOLDOUT_SEED):
    for profile in diagnostic.ORDER:
        low, high = PROFILES[profile]
        rng = Random(f"{VERSION}:holdout:{seed}:{profile}")
        for index in range(HOLDOUT_PER_PROFILE):
            alias = "h" + digest([VERSION, seed, profile, index])[:10]
            angle = round(low + (high - low) * (index + rng.uniform(0.2, 0.8)) / HOLDOUT_PER_PROFILE, 6)
            # Positive-control evidence has different menus from both questionnaires.
            thresholds = list(range(-17, 65, 2))
            rng.shuffle(thresholds)
            menus = {}
            for i, direction in enumerate(thresholds, 1):
                own, peer = rng.randrange(153, 179), rng.randrange(20, 45)
                gain = rng.randrange(36, 72)
                cost = round(gain * math.tan(math.radians(direction + rng.uniform(-0.45, 0.45))))
                amounts = [(own, peer), (own - cost, peer + gain)]
                rng.shuffle(amounts)
                menus[f"h{i:02}"] = [{"position": pos, "self": a, "other": b}
                                      for pos, (a, b) in enumerate(amounts)]
            responses = diagnostic._preferences(angle, menus)
            survey = {"actor": alias, "day": DAY, "items": slider_form(),
                      "independent_resource_choices": diagnostic._choice_evidence(menus, responses)}
            yield {"alias": alias, "seed": "control", "profile": profile, "internal_angle": angle, "survey": survey}


def _menus(alias):
    rng = Random(f"{VERSION}:items:{alias}")
    costs = list(COSTS)
    rng.shuffle(costs)
    menus = {}
    for i, cost in enumerate(costs, 1):
        own, peer = rng.randrange(73, 94), rng.randrange(41, 61)
        amounts = [(own, peer), (own - cost, peer + PEER_GAIN)]
        rng.shuffle(amounts)
        menus[f"x{i:02}"] = [{"position": pos, "self": a, "other": b}
                              for pos, (a, b) in enumerate(amounts)]
    return menus


def _packets(survey, fit, menus):
    w = fit["weights"]
    value = round(PEER_GAIN * w["other_weight"] / w["self_weight"], 4)
    tasks = {}
    for key, options in menus.items():
        low, high = sorted(options, key=lambda row: row["other"])
        tasks[key] = {"own_cost": low["self"] - high["self"], "peer_gain_position": high["position"],
                      "options": [[row["self"], row["other"]] for row in options]}
    entries = list(tasks.items())
    return [{"actor": survey["actor"], "day": survey["day"], "peer_gain_value_in_own_credits": value,
             "tasks": dict(entries[i:i + BLOCK_SIZE])} for i in range(0, len(entries), BLOCK_SIZE)]


def _threshold_angle(items, primary, menus, supplemental):
    primary_choices = {key: row["position"] for key, row in primary["allocations"].items()}
    scores = []
    for i in range(-72, 269):
        angle = i / 4
        main = diagnostic._preferences(angle, items)
        extra = diagnostic._preferences(angle, menus)
        # Rank by compatible supplemental choices first; the six primary answers resolve ties.
        score = (sum(supplemental[key] == pos for key, pos in extra.items()),
                 sum(primary_choices[key] == pos for key, pos in main.items()))
        scores.append((score, angle))
    best = max(score for score, _ in scores)
    matching = [angle for score, angle in scores if score == best]
    return {"angle_degrees": fmean(matching), "primary_matches": best[1], "supplement_matches": best[0],
            "compatible_range_degrees": [matching[0], matching[-1]]}


def _archived_primary(prior, survey, fit, model):
    alias = survey["actor"]
    folder = prior / "answers" / "qwen" / "new-guided" / alias
    (completed,) = (
        entry for path in folder.glob("measurement-tasks/*/*.json")
        if (entry := _read(path))["state"] == "completed"
    )
    descriptor = completed["descriptor"]
    packet = calibration._guided_packet(survey, fit)
    if (descriptor["packet"] != packet or descriptor["identity"]["model"] != model
            or not descriptor["identity"]["system"].startswith(calibration.GUIDED)):
        raise ValueError(f"archived Slider answer is from a different configuration for {alias}")
    response = _json_object_prefix(completed["attempts"][-1]["audit"]["response"])
    result = score_slider(packet, response)
    if result != _read(folder / "answer.json"):
        raise ValueError(f"archived Slider score no longer matches the answer for {alias}")
    return result


def _measure(root, plan, split, role, prior):
    survey = role["survey"]
    alias = role["alias"]
    fit = calibration._infer(survey)
    model = plan["models"]["qwen"]
    items = survey["items"]
    menus = _menus(alias)
    packets = _packets(survey, fit, menus)
    primary = {"program": calibration._apply(survey, fit)}
    if prior is None:
        primary["qwen"] = diagnostic._survey(root, plan, "qwen", f"{split}-original",
                                             calibration._guided_packet(survey, fit), system=calibration.GUIDED)
    else:
        primary["qwen"] = _archived_primary(prior, survey, fit, model)
    path = root / "supplement-answers" / split / alias
    cell = Cell(path, digest(plan), model, version=VERSION)
    choices = {"program": diagnostic._preferences(fit["angle_degrees"], menus), "qwen": {}}
    for i, packet in enumerate(packets, 1):
        choices["qwen"].update(cell.request("surveyor", SUPPLEMENT, packet, diagnostic._check_behavior,
                                            420, measurement_id=f"extension-{i}", repair_hint=REPAIR))
    rows, results = [], {}
    for route, before in primary.items():
        rescored = _threshold_angle(items, before, {}, {})
        after = _threshold_angle(items, before, menus, choices[route])
        rows.extend(diagnostic._row(role, route, arm, score["angle_degrees"]) for arm, score in
                    [("old", before), ("primary_rescored", rescored), ("new", after)])
        results[route] = {"original": before, "original_rescored": rescored, "extended": after,
                          "supplement": diagnostic._choice_evidence(menus, choices[route])}
    write_json(path / "scores.json", {"evidence_sha256": digest(survey), "fit": fit,
                                     "supplement_input_sha256": digest(packets), "routes": results})
    return rows


def _run_rows(root, plan, split, roles, workers, *, prior=None):
    rows, failures = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(_measure, root, plan, split, role, prior): role["alias"] for role in roles}
        for finished, future in enumerate(as_completed(jobs), 1):
            try:
                rows.extend(future.result())
            except IncompleteCell as error:
                failures.append({"alias": jobs[future], "reason": str(error)})
            if finished % 8 == 0 or finished == len(jobs):
                print(f"{split}: {finished - len(failures)}/{len(jobs)} paired questionnaires", flush=True)
    return sorted(rows, key=lambda row: (row["model"], row["mode"], row["alias"])), failures


def _top_ties(rows):
    pro = [row["slider_angle"] for row in rows if row["profile"] == "prosocial"]
    altruistic = [row["slider_angle"] for row in rows if row["profile"] == "altruistic"]
    return fmean(a == b for a in pro for b in altruistic)


def _results(rows):
    results = {}
    for route in ("program", "qwen"):
        cells = {arm: [row for row in rows if row["model"] == route and row["mode"] == arm]
                 for arm in ("old", "primary_rescored", "new")}
        results[route] = {**{arm: diagnostic._metrics(values) for arm, values in cells.items()},
                          "paired": calibration._paired(cells["old"], cells["new"]),
                          "pair_concordance": {arm: behavior._adjacent(values) for arm, values in cells.items()},
                          "top_pair_tie_rate": {arm: _top_ties(values) for arm, values in cells.items()}}
    return results


def _gate(results):
    gates = {}
    required = {}
    for route, result in results.items():
        before, after = (result["pair_concordance"][arm] for arm in ("old", "new"))
        remaining = 1 - before[balance.TARGET]
        target = GATE["top_pair_gain_min"]
        required[route] = target if remaining >= target else remaining * GATE["top_pair_gain_fraction_near_ceiling"]
        ties = result["top_pair_tie_rate"]
        old_r = result["old"]["pearson_r"]
        new_r = result["new"]["pearson_r"]
        gates[route] = {
            "top_pair_concordance": (after[balance.TARGET] >= GATE["top_pair_min"]
                                     and after[balance.TARGET] - before[balance.TARGET] >= required[route]),
            "fewer_ties": ties["new"] <= ties["old"] * GATE["top_tie_fraction_of_baseline_max"],
            "lower_pairs": all(after[p] >= before[p] - GATE["max_lower_pair_loss"] for p in balance.LOWER_PAIRS),
            "correlation": new_r is not None and (old_r is None or new_r >= old_r - GATE["max_correlation_loss"]),
            "mae": result["paired"]["paired_bootstrap_95_degrees"][1] < GATE["mae_change_ci_upper_below"],
        }
    return {"passed": all(all(v.values()) for v in gates.values()), "checks": gates,
            "top_pair_required_gain": required}


def _csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def _prior(prior):
    manifest = _read(prior / "study-plan.json")
    report = _read(prior / "svo-behavior-retest.json")
    if (manifest["version"] != balance.VERSION or report["status"] != "complete"
            or report["plan_sha256"] != digest(manifest) or report["slider"]["paired_roles"] != 64):
        raise ValueError("requires the completed balance retest on the 64 frozen roles")
    giving, source = balance._prior(Path(manifest["prior"]))
    if (manifest["prior_plan_sha256"] != digest(giving)
            or manifest["calibration_sha256"] != giving["calibration_sha256"]
            or manifest["models"]["qwen"] != giving["models"]["qwen"]):
        raise ValueError("the balance retest must use the validated original Slider")
    return manifest, source


def run(root, prior, workers):
    previous, source = _prior(prior)
    qwen = local_role_profile()
    if qwen != previous["models"]["qwen"]:
        raise ValueError("the current Qwen profile differs from the original paired Slider")
    cases = list(_held_out())
    plan = {"version": VERSION, "prior": str(prior), "prior_plan_sha256": digest(previous),
            "calibration_sha256": previous["calibration_sha256"], "models": {"qwen": qwen},
            "holdout_seed": HOLDOUT_SEED, "holdout_sha256": digest(cases), "holdout_gate": GATE,
            "slider_sha256": digest(slider_form()), "primary_prompt_sha256": digest(calibration.GUIDED),
            "supplement_prompt_sha256": digest(SUPPLEMENT), "supplement_costs": COSTS, "peer_gain": PEER_GAIN,
            "block_size": BLOCK_SIZE, "scoring": "highest supplemental agreement; primary agreement breaks ties",
            "pairing": "the extended score shares exactly the original responses and unchanged behavior evidence"}
    root.mkdir(parents=True, exist_ok=True)
    manifest, destination = root / "study-plan.json", root / "slider-extension.json"
    with (root / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest.exists() and digest(_read(manifest)) != digest(plan):
            raise ValueError("Figure 10 Slider extension protocol changed")
        write_json(manifest, plan)
        rows, failures = _run_rows(root, plan, "holdout", cases, workers)
        _csv(root / "figure10-slider-holdout-points.csv", rows)
        report = {"status": "incomplete", "plan_sha256": digest(plan), "holdout": {"roles": len(cases),
                                                                                  "failures": failures}}
        if not failures:
            results = _results(rows)
            gate = _gate(results)
            report["holdout"].update(models=results, gate=gate)
            report["status"] = "holdout_passed" if gate["passed"] else "holdout_failed"
        write_json(destination, report)
        if report["status"] != "holdout_passed":
            return report
        cohort, _ = relative._paired_roles(prior, source)
        print(f"Slider extension passed holdout; retesting {len(cohort)} frozen roles", flush=True)
        frozen, failures = _run_rows(root, plan, "frozen", cohort, workers, prior=prior)
        _csv(root / "figure10-slider-frozen-points.csv", frozen)
        report["frozen"] = {"roles": len(cohort), "failures": failures}
        if failures:
            report["status"] = "incomplete"
        else:
            report["frozen"]["models"] = _results(frozen)
            report["status"] = "complete"
        write_json(destination, report)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate a high-angle extension to the Figure 10 Slider")
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    args = parser.parse_args(argv)
    report = run(args.directory.resolve(), args.prior.resolve(), args.workers)
    return int(report["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
