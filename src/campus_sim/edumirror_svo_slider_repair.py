"""Diagnose and repair the Figure 10 individualistic angle estimates."""

import argparse
import fcntl
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from random import Random
from statistics import fmean

from . import edumirror_svo_balance as balance
from . import edumirror_svo_behavior as behavior
from . import edumirror_svo_calibration as calibration
from . import edumirror_svo_diagnostic as diagnostic
from . import edumirror_svo_giving as giving
from . import edumirror_svo_relative as relative
from . import edumirror_svo_slider_extension as extension
from .edumirror_individual import Cell, IncompleteCell
from .edumirror_svo_timing import DAY, _read
from .llm_roles import digest, local_role_profile, write_json
from .student_context import initial_persona
from .svo_measurement import slider_form
from .svo_study import PROFILES

VERSION = "edumirror-svo-slider-repair-v1"
DEVELOPMENT_SEED = 1493
HOLDOUT_SEED = 1511
PER_PROFILE = 12
GROUPS = ("relative", "giving", "balance")
INDIVIDUALISTIC = "individualistic"
GATE = {"individualistic_mae_reduction_min": 0.20, "individualistic_mae_gain_degrees_min": 1.0,
        "max_overall_mae_increase": 0.0, "max_pearson_loss": 0.02, "high_pair_min": 0.85,
        "max_high_pair_loss": 0.06, "max_lower_pair_loss": 0.08}
CUTOFF = (
    "Answer the twenty binary allocation questions for this fictional actor. Items are sorted by "
    "the signed personal cost of taking the option that gives the peer 20 extra credits. "
    "peer_gain_value and own_cost use the same units, hundredths of an own credit. Their signs "
    "matter. Prefer the peer-gain choice when own_cost is less than peer_gain_value; at exact "
    "equality choose the option that keeps more own credits. The questions describe one ordered "
    "cutoff: all lower eligible costs are accepted, higher ones rejected. Return the highest "
    "accepted own_cost from the list, or null if none are accepted. Each allocation pair is "
    "[own, peer]. Copy actor and day. Return only JSON with actor, day, and highest_accepted_cost."
)
CUTOFF_REPAIR = (
    "highest_accepted_cost must be an exact listed integer own_cost, or null. Copy actor and day.",
    "Use signed numerical order. For example, -500 is less than -430, and -400 is greater.",
)


def _roles(seed):
    for profile in diagnostic.ORDER:
        rng = Random(f"{VERSION}:{seed}:{profile}")
        low, high = PROFILES[profile]
        for i in range(PER_PROFILE):
            alias = "k" + digest([VERSION, seed, profile, i])[:10]
            angle = round(low + (high - low) * (i + rng.uniform(0.15, 0.85)) / PER_PROFILE, 6)
            persona = initial_persona(seed, f"s{rng.randrange(500):03d}")["persona_description"]
            survey = {"actor": alias, "day": DAY, "persona": [persona],
                      "own_recent_study_outcomes": [], "items": slider_form()}
            yield {"alias": alias, "seed": "control", "profile": profile, "internal_angle": angle, "survey": survey}


def _simulate(root, plan, split, roles, workers):
    anchors, failures = relative._run_choices(root / "anchors", plan, split, roles, workers, chooser=giving._choose)
    if failures:
        return {}, failures
    return relative._run_choices(root, plan, split, roles, workers,
                                 chooser=partial(balance._choose, previous=anchors))


def _controls(root, seed, workers):
    roles = list(_roles(seed))
    plan = {"version": VERSION, "seed": seed, "roles_sha256": digest(roles),
            "models": {"qwen": local_role_profile()},
            "behavior_prompts_sha256": digest([relative.SYSTEM, giving.SYSTEM, balance.SYSTEM])}
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "study-plan.json"
    with (root / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest.exists() and _read(manifest) != plan:
            raise ValueError("synthetic calibration cohort changed")
        write_json(manifest, plan)
        records, failures = _simulate(root, plan, "calibration", roles, workers)
        write_json(root / "behavior-status.json", {"roles": len(roles), "failures": failures,
                                                   "records_sha256": digest(records) if not failures else None})
    return int(bool(failures))


def _read_controls(directory, seed, qwen):
    roles = list(_roles(seed))
    manifest = _read(directory / "study-plan.json")
    status = _read(directory / "behavior-status.json")
    if (manifest["version"] != VERSION or manifest["seed"] != seed or manifest["roles_sha256"] != digest(roles)
            or manifest["models"]["qwen"] != qwen or status["roles"] != len(roles) or status["failures"]):
        raise ValueError("incomplete or mismatched synthetic-control choices")
    records = {r["alias"]: _read(directory / "allocations" / "calibration" / r["alias"] / "allocation.json")
               for r in roles}
    if status["records_sha256"] != digest(records):
        raise ValueError("synthetic-control choices changed")
    for role in roles:
        role["survey"], _ = behavior._fit(role, records[role["alias"]])
    return roles


def _signature(evidence):
    by_frame = {name: {} for name in GROUPS}
    for row in evidence:
        low, high = sorted(row["options"], key=lambda option: option["other"])
        cost = low["self"] - high["self"]
        bonus = high["other"] - low["other"]
        if bonus <= 0:
            raise ValueError("calibrated evidence requires a positive peer gain")
        frame = "relative" if cost < 0 else "balance" if low["self"] == low["other"] else "giving"
        key = (cost, bonus)
        values = by_frame[frame]
        if key in values:
            raise ValueError("duplicate tradeoff in a calibrated behavior frame")
        values[key] = int(row["chosen_position"] == high["position"])
    if any(len(values) != 8 for values in by_frame.values()):
        raise ValueError("the calibrated estimator requires all three frozen behavior frames")
    return [[values[key] for key in sorted(values)] for values in by_frame.values()]


def _distances(sample, exemplars):
    return [
        [(sum(a != b for a, b in zip(block, known, strict=True)), abs(sum(block) - sum(known)))
         for block, known in zip(sample, case["choices"], strict=True)]
        for case in exemplars
    ]


def _estimate(legacy, distances, exemplars, settings):
    distances = [sum(weight * (hamming + settings["count_weight"] * count_gap)
                     for weight, (hamming, count_gap) in zip(settings["frame_weights"], delta, strict=True))
                 for delta in distances]
    nearest = min(distances)
    weights = [math.exp((nearest - delta) / settings["temperature"]) for delta in distances]
    mean = sum(weight * case["angle"] for weight, case in zip(weights, exemplars, strict=True)) / sum(weights)
    mix = settings["legacy_weight"]
    return round(mean * (1 - mix) + legacy * mix, 6)


def _development(roles):
    examples = [{"choices": _signature(r["survey"]["independent_resource_choices"]), "angle": r["internal_angle"]}
                for r in roles]
    old = [calibration._infer(r["survey"])["angle_degrees"] for r in roles]
    training = [examples[:i] + examples[i + 1:] for i in range(len(roles))]
    distances = [_distances(example["choices"], known) for example, known in zip(examples, training, strict=True)]
    best = None
    for frame_weights in ((1, 1, 1), (1.5, 1, 1), (1, 1.5, 1), (1, 1, 1.5)):
        for count_weight in (0.5, 1, 2):
            for temperature in (0.7, 1.4, 2.8):
                for legacy_weight in (0, 0.15, 0.30):
                    settings = {"frame_weights": frame_weights, "count_weight": count_weight,
                                "temperature": temperature, "legacy_weight": legacy_weight}
                    angles = [_estimate(legacy, delta, known, settings) for legacy, delta, known in
                              zip(old, distances, training, strict=True)]
                    rows = [diagnostic._row(role, "calibration", "loo", angle) for role, angle in
                            zip(roles, angles, strict=True)]
                    pairs = behavior._adjacent(rows)
                    errors = _mae_by_profile(rows)
                    loss = (fmean(errors.values()) + errors[INDIVIDUALISTIC] / 4
                            + 25 * max(0, 0.90 - pairs[balance.TARGET])
                            + 15 * sum(max(0, 0.75 - pairs[k]) for k in balance.LOWER_PAIRS))
                    if best is None or loss < best[0]:
                        best = (loss, settings, errors, pairs)
    loss, settings, mae, pairs = best
    return {"settings": settings, "examples": examples,
            "leave_one_out": {"loss": loss, "mae_by_profile": mae, "pair_concordance": pairs}}


def _mae_by_profile(rows):
    return {profile: fmean(abs(r["slider_minus_internal"]) for r in rows if r["profile"] == profile)
            for profile in diagnostic.ORDER}


def _settings_angle(survey, legacy, trained):
    examples = trained["examples"]
    signature = _signature(survey["independent_resource_choices"])
    return _estimate(legacy, _distances(signature, examples), examples, trained["settings"])


def _cutoff_packet(survey, angle, menus):
    items = []
    mapping = {}
    for key, options in menus.items():
        low, high = sorted(options, key=lambda option: option["other"])
        cost = 100 * (low["self"] - high["self"])
        items.append({"own_cost": cost, "without_peer_gain": [low["self"], low["other"]],
                      "with_peer_gain": [high["self"], high["other"]]})
        mapping[cost] = (key, low["position"], high["position"])
    items.sort(key=lambda row: row["own_cost"])
    value = round(100 * extension.PEER_GAIN * math.tan(math.radians(angle)))
    return {"actor": survey["actor"], "day": survey["day"], "peer_gain_value": value, "items": items}, mapping


def _check_cutoff(packet, reply):
    cost = reply.get("highest_accepted_cost")
    if (set(reply) != {"actor", "day", "highest_accepted_cost"} or reply["actor"] != packet["actor"]
            or reply["day"] != packet["day"]
            or (cost is not None and (type(cost) is not int or cost not in {row["own_cost"] for row in packet["items"]}))):
        raise ValueError("cutoff must be a listed signed cost or null")
    # Cell requires a non-None result even when no options were accepted.
    return {"highest_accepted_cost": cost}


def _expand_cutoff(mapping, cutoff):
    return {key: high if cutoff is not None and cost <= cutoff else low
            for cost, (key, low, high) in mapping.items()}


def _saved_choices(menus, data):
    if len(menus) != len(data) or list(menus.values()) != [r["options"] for r in data]:
        raise ValueError("archived questionnaire options changed")
    return {key: row["chosen_position"] for key, row in zip(menus, data, strict=True)}


def _prior(archive):
    plan = _read(archive / "study-plan.json")
    report = _read(archive / "slider-extension.json")
    if (plan["version"] != extension.VERSION or report["status"] != "complete"
            or report["plan_sha256"] != digest(plan) or report["frozen"]["roles"] != 64
            or plan["supplement_prompt_sha256"] != digest(extension.SUPPLEMENT)):
        raise ValueError("requires the completed Slider extension retest")
    balance_root = Path(plan["prior"])
    balance_plan, source = extension._prior(balance_root)
    if digest(balance_plan) != plan["prior_plan_sha256"] or balance_plan["models"] != plan["models"]:
        raise ValueError("frozen behavior provenance changed")
    return plan, balance_root, source


def _diagnostic_record(role, saved):
    survey = role["survey"]
    if saved["evidence_sha256"] != digest(survey) or saved["fit"] != calibration._infer(survey):
        raise ValueError(f"prior choices or preferences changed for {role['alias']}")
    input_angle = saved["fit"]["angle_degrees"]
    menus = extension._menus(role["alias"])
    qwen = saved["routes"]["qwen"]
    observed = _saved_choices(menus, qwen["supplement"])
    exact = diagnostic._preferences(input_angle, menus)
    exact_truth = diagnostic._preferences(role["internal_angle"], menus)
    items = survey["items"]
    primary = qwen["original"]
    return {
        "original_six": primary["angle_degrees"], "old": qwen["extended"]["angle_degrees"],
        "old_preference": input_angle,
        "old_preference_exact_answers": extension._threshold_angle(items, primary, menus, exact)["angle_degrees"],
        "known_preference_exact_answers": extension._threshold_angle(items, primary, menus, exact_truth)["angle_degrees"],
        "supplement_disagreements": sum(observed[key] != pos for key, pos in exact.items()),
    }


def _diagnose(archive, cohort):
    rows = []
    mismatches = defaultdict(list)
    for role in cohort:
        scores = _read(archive / "supplement-answers" / "frozen" / role["alias"] / "scores.json")
        diag = _diagnostic_record(role, scores)
        mismatches[role["profile"]].append(diag.pop("supplement_disagreements"))
        rows.extend(diagnostic._row(role, "qwen", stage, angle) for stage, angle in diag.items())
    stages = sorted({row["mode"] for row in rows})
    return rows, {"mae_by_stage": {stage: _mae_by_profile([r for r in rows if r["mode"] == stage]) for stage in stages},
                  "mean_disagreeing_items": {p: fmean(v) for p, v in mismatches.items()},
                  "items_per_role": len(extension.COSTS)}


def _measure(root, plan, trained, split, role, archive):
    survey = role["survey"]
    alias = role["alias"]
    if archive is None:
        extension._measure(root / "baseline", plan, split, role, None)
        folder = root / "baseline" / "supplement-answers" / split / alias
    else:
        folder = archive / "supplement-answers" / split / alias
    saved = _read(folder / "scores.json")
    stage = _diagnostic_record(role, saved)
    disagreements = stage.pop("supplement_disagreements")
    angle = _settings_angle(survey, stage["old_preference"], trained)
    menus = extension._menus(alias)
    packet, mapping = _cutoff_packet(survey, angle, menus)
    path = root / "questionnaires" / split / alias
    cell = Cell(path, digest(plan), plan["models"]["qwen"], version=VERSION)
    cutoff = cell.request("surveyor", CUTOFF, packet, _check_cutoff, 300,
                          measurement_id="ordered-supplement", repair_hint=CUTOFF_REPAIR)
    choices = _expand_cutoff(mapping, cutoff["highest_accepted_cost"])
    exact = diagnostic._preferences(angle, menus)
    original = saved["routes"]["qwen"]["original"]
    measured = extension._threshold_angle(survey["items"], original, menus, choices)
    exact_score = extension._threshold_angle(survey["items"], original, menus, exact)
    stage.update(new_preference=angle, new_preference_exact_answers=exact_score["angle_degrees"],
                 new=measured["angle_degrees"])
    record = {"evidence_sha256": digest(survey), "baseline_scores_sha256": digest(saved),
              "input_sha256": digest(packet), "cutoff": cutoff, "stages": stage, "new_score": measured,
              "response_evidence": diagnostic._choice_evidence(menus, choices),
              "old_supplement_disagreements": disagreements,
              "new_supplement_disagreements": sum(choices[key] != pos for key, pos in exact.items())}
    write_json(path / "repair-scores.json", record)
    return [diagnostic._row(role, "qwen", mode, value) for mode, value in stage.items()]


def _measurement_split(root, plan, trained, split, roles, workers, *, archive=None):
    rows, failures = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_measure, root, plan, trained, split, r, archive): r["alias"] for r in roles}
        for i, f in enumerate(as_completed(futures), 1):
            try:
                rows.extend(f.result())
            except IncompleteCell as error:
                failures.append({"alias": futures[f], "reason": str(error)})
            if i % 8 == 0 or i == len(futures):
                print(f"{split}: {i - len(failures)}/{len(futures)} paired repairs", flush=True)
    return sorted(rows, key=lambda r: (r["mode"], r["alias"])), failures


def _results(rows):
    cells = {stage: [r for r in rows if r["mode"] == stage] for stage in sorted({r["mode"] for r in rows})}
    before, after = cells["old"], cells["new"]
    individual = [[r for r in sample if r["profile"] == INDIVIDUALISTIC] for sample in (before, after)]
    return {"metrics": {stage: diagnostic._metrics(v) for stage, v in cells.items()},
            "mae_by_profile": {stage: _mae_by_profile(v) for stage, v in cells.items()},
            "pair_concordance": {stage: behavior._adjacent(v) for stage, v in cells.items()},
            "top_pair_tie_rate": {stage: extension._top_ties(v) for stage, v in cells.items()},
            "paired": {"overall": calibration._paired(before, after), "individualistic": calibration._paired(*individual)}}


def _gate(result):
    before, after = (result["pair_concordance"][mode] for mode in ("old", "new"))
    old_r, new_r = (result["metrics"][mode]["pearson_r"] for mode in ("old", "new"))
    mae_before, mae_after = (result["mae_by_profile"][mode][INDIVIDUALISTIC] for mode in ("old", "new"))
    controls = {
        "individualistic_mae": (mae_before - mae_after >= GATE["individualistic_mae_gain_degrees_min"]
                                and mae_after <= mae_before * (1 - GATE["individualistic_mae_reduction_min"])),
        "overall_mae": result["paired"]["overall"]["delta_mae_degrees"] <= GATE["max_overall_mae_increase"],
        "correlation": new_r is not None and (old_r is None or new_r >= old_r - GATE["max_pearson_loss"]),
        "high_pair": after[balance.TARGET] >= max(GATE["high_pair_min"], before[balance.TARGET] - GATE["max_high_pair_loss"]),
        "lower_pairs": all(after[p] >= before[p] - GATE["max_lower_pair_loss"] for p in balance.LOWER_PAIRS),
    }
    return {"passed": all(controls.values()), "checks": controls}


def run(root, archive, workers):
    previous, balance_root, source = _prior(archive)
    qwen = local_role_profile()
    if qwen != previous["models"]["qwen"]:
        raise ValueError("the Qwen profile differs from the prior retest")
    cohort, _ = relative._paired_roles(balance_root, source)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".repair.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        diagnosis, diagnosis_report = _diagnose(archive, cohort)
        extension._csv(root / "figure10-error-diagnosis.csv", diagnosis)
        write_json(root / "error-diagnosis.json", diagnosis_report)

        development = root / "development"
        status = development / "behavior-status.json"
        if (not status.exists() or _read(status)["failures"]) and _controls(development, DEVELOPMENT_SEED, workers):
            return {"status": "development_incomplete"}
        cases = _read_controls(development, DEVELOPMENT_SEED, qwen)
        trained = _development(cases)
        write_json(root / "calibrator.json", trained)
        plan = {"version": VERSION, "prior": str(archive), "prior_plan_sha256": digest(previous),
                "models": {"qwen": qwen}, "development_sha256": digest(cases),
                "calibrator_sha256": digest(trained), "holdout_seed": HOLDOUT_SEED,
                "holdout_design_sha256": digest(list(_roles(HOLDOUT_SEED))), "holdout_gate": GATE,
                "cohort_sha256": digest(cohort), "supplement_prompt_sha256": digest(CUTOFF),
                "survey_inputs": "unchanged behavior evidence; the model receives only an estimated tradeoff and menus"}
        manifest = root / "study-plan.json"
        if manifest.exists() and digest(_read(manifest)) != digest(plan):
            raise ValueError("Figure 10 repair protocol changed")
        write_json(manifest, plan)
        final = root / "slider-repair.json"
        report = {"status": "incomplete", "plan_sha256": digest(plan), "diagnosis": diagnosis_report,
                  "development": {"roles": len(cases), "selection": trained["leave_one_out"],
                                  "settings": trained["settings"]}}
        holdout = root / "holdout"
        if _controls(holdout, HOLDOUT_SEED, workers):
            report["holdout"] = {"behavior_failures": _read(holdout / "behavior-status.json")["failures"]}
            write_json(final, report)
            return report
        validation = _read_controls(holdout, HOLDOUT_SEED, qwen)
        rows, failures = _measurement_split(root, plan, trained, "holdout", validation, workers)
        extension._csv(root / "figure10-slider-holdout-points.csv", rows)
        report["holdout"] = {"roles": len(validation), "failures": failures}
        if not failures:
            results = _results(rows)
            gate = _gate(results)
            report["holdout"].update(results=results, gate=gate)
            report["status"] = "holdout_passed" if gate["passed"] else "holdout_failed"
        write_json(final, report)
        if report["status"] != "holdout_passed":
            return report
        print(f"Slider repair passed holdout; retesting {len(cohort)} frozen roles", flush=True)
        rows, failures = _measurement_split(root, plan, trained, "frozen", cohort, workers, archive=archive)
        extension._csv(root / "figure10-slider-frozen-points.csv", rows)
        report["frozen"] = {"roles": len(cohort), "failures": failures}
        if failures:
            report["status"] = "incomplete"
        else:
            report["frozen"]["results"] = _results(rows)
            report["status"] = "complete"
        write_json(final, report)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Repair the Figure 10 individualistic preference estimates")
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path, nargs="?")
    parser.add_argument("--collect", choices=("development", "holdout"))
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    args = parser.parse_args(argv)
    if args.collect:
        seed = DEVELOPMENT_SEED if args.collect == "development" else HOLDOUT_SEED
        return _controls(args.directory.resolve(), seed, args.workers)
    if args.prior is None:
        parser.error("provide the completed Slider extension directory")
    report = run(args.directory.resolve(), args.prior.resolve(), args.workers)
    return int(report["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
