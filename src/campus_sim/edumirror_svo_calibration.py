"""Validate a revealed-preference Slider pipeline before retesting the frozen cohort."""

import argparse
import csv
import fcntl
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

from . import edumirror_svo_diagnostic as diagnostic
from .edumirror_cross_models import OLLAMA_ORIGIN, _generator_profile
from .edumirror_individual import IncompleteCell
from .edumirror_svo_timing import DAY, _read
from .llm_roles import digest, local_role_profile, write_json
from .models import _json_object_prefix
from .svo_measurement import SURVEYOR_SYSTEM, score_slider, slider_form
from .svo_study import PROFILES

VERSION = "edumirror-svo-measurement-calibration-v1"
HELD_TRADEOFFS = ((-6, 22), (-4, 19), (-2, 17), (1, 17), (3, 19), (5, 15),
                  (8, 17), (12, 19), (15, 15), (16, 11), (18, 11), (21, 12))
GUIDED = (
    "Answer the six Slider allocation questions for this fictional actor using their preferences "
    "estimated from earlier observed choices. The supplied self_weight and other_weight describe "
    "their trade-off. For each q item, compute self_weight * self + other_weight * other for each "
    "listed option and select the option with the highest value. A negative weight is intentional. "
    "Break exact ties by higher self points, then by smaller position. Use the weights as supplied. "
    "Return only JSON {actor,day,choices:{item_id:position}}, with one position per q item. Copy actor and day."
)


def _held_out():
    for profile in diagnostic.ORDER:
        low, high = PROFILES[profile]
        rng = Random(f"{VERSION}:holdout:{profile}")
        for i in range(6):
            angle = round(low + (high - low) * (i + rng.uniform(0.2, 0.8)) / 6, 6)
            alias = "p" + digest([VERSION, "held-case", profile, i])[:8]
            orders = list(HELD_TRADEOFFS)
            rng.shuffle(orders)
            menus = {}
            for index, (cost, gain) in enumerate(orders, 1):
                own, other = rng.randrange(26, 53), rng.randrange(9, 28)
                options = [(own, other), (own - cost, other + gain)]
                rng.shuffle(options)
                menus[f"a{index:02}"] = [{"position": n, "self": x, "other": y}
                                         for n, (x, y) in enumerate(options)]
            selected = diagnostic._preferences(angle, menus)
            survey = {"actor": alias, "day": DAY,
                      "persona": ["A fictional student participating in independent resource exercises."],
                      "own_recent_study_outcomes": [], "items": slider_form(),
                      "independent_resource_choices": diagnostic._choice_evidence(menus, selected)}
            yield {"seed": "control", "alias": alias, "profile": profile,
                   "internal_angle": angle, "survey": survey}


def _infer(packet):
    evidence = packet["independent_resource_choices"]
    tasks = {str(i): row["options"] for i, row in enumerate(evidence)}
    choices = {str(i): row["chosen_position"] for i, row in enumerate(evidence)}
    derived = diagnostic._decode(tasks, choices)
    angle = math.radians(derived["angle_degrees"])
    weights = {"self_weight": round(math.cos(angle), 9), "other_weight": round(math.sin(angle), 9)}
    return {**derived, "weights": weights}


def _apply(packet, fit):
    weights = fit["weights"]
    choices = {key: max(options, key=lambda row: (
        round(weights["self_weight"] * row["self"] + weights["other_weight"] * row["other"], 8),
        row["self"], -row["position"]))["position"] for key, options in packet["items"].items()}
    return score_slider(packet, {"actor": packet["actor"], "day": packet["day"], "choices": choices})


def _guided_packet(packet, fit):
    return {"actor": packet["actor"], "day": packet["day"],
            "estimated_preference": fit["weights"], "items": packet["items"]}


def _case_audit(root, split, actor, fit, score):
    write_json(root / "preferences" / split / f'{actor["alias"]}.json',
               {"fit": fit, "slider": score, "evidence_sha256": digest(actor["survey"])})


def _archived_answer(archive, model, profile, actor):
    folder = archive / "answers" / model / "augmented" / actor["alias"]
    tasks = [_read(path) for path in folder.glob("measurement-tasks/*/*.json")]
    task, = (item for item in tasks if item["state"] == "completed")
    descriptor = task["descriptor"]
    if descriptor["packet"] != actor["survey"] or descriptor["identity"]["model"] != profile:
        raise ValueError("archived direct response did not use the same actor evidence")
    response = _json_object_prefix(task["attempts"][-1]["audit"]["response"])
    score = score_slider(actor["survey"], response)
    if score != _read(folder / "answer.json"):
        raise ValueError("archived direct response score disagrees with its original choices")
    return score


def _rows(root, plan, split, cases, workers, *, archived=None, guided=diagnostic.MODELS):
    rows, failures, futures = [], [], {}
    with ThreadPoolExecutor(max_workers=workers) as qwen, ThreadPoolExecutor(max_workers=workers) as llama:
        pools = {"qwen": qwen, "llama": llama}
        for actor in cases:
            packet = actor["survey"]
            fit = _infer(packet)
            score = _apply(packet, fit)
            _case_audit(root, split, actor, fit, score)
            rows.append(diagnostic._row(actor, "program", "extracted", score["angle_degrees"]))
            for model, pool in pools.items():
                if archived is None:
                    f = pool.submit(diagnostic._survey, root, plan, model, f"{split}-direct", packet)
                    futures[f] = actor, model, "direct"
                else:
                    direct = _archived_answer(archived, model, plan["models"][model], actor)
                    rows.append(diagnostic._row(actor, model, "direct", direct["angle_degrees"]))
                if model in guided:
                    f = pool.submit(diagnostic._survey, root, plan, model, f"{split}-guided",
                                    _guided_packet(packet, fit), system=GUIDED)
                    futures[f] = actor, model, "guided"
        for index, f in enumerate(as_completed(futures), 1):
            actor, model, method = futures[f]
            try:
                rating = f.result()
            except IncompleteCell as error:
                failures.append({"actor": actor["alias"], "model": model, "method": method, "reason": str(error)})
            else:
                rows.append(diagnostic._row(actor, model, method, rating["angle_degrees"]))
            if index % 16 == 0 or index == len(futures):
                print(f"{split}: {index - len(failures)}/{len(futures)} model responses", flush=True)
    return sorted(rows, key=lambda row: (row["model"], row["mode"], row["alias"])), failures


def _paired(before, after):
    previous = {r["alias"]: r for r in before}
    groups = defaultdict(list)
    clusters = all(row["seed"] != "control" for row in after)
    for row in after:
        error = abs(row["slider_minus_internal"]) - abs(previous[row["alias"]]["slider_minus_internal"])
        groups[row["seed"] if clusters else row["profile"]].append(error)
    rng = Random(f"{VERSION}:paired")
    if clusters:
        means = [fmean(values) for values in groups.values()]
        draws = [fmean(rng.choices(means, k=len(means))) for _ in range(5000)]
        delta = fmean(means)
    else:
        draws = [fmean(e for values in groups.values() for e in rng.choices(values, k=len(values)))
                 for _ in range(5000)]
        delta = fmean(e for values in groups.values() for e in values)
    cuts = quantiles(draws, n=40, method="inclusive")
    return {"delta_mae_degrees": delta, "paired_bootstrap_95_degrees": [cuts[0], cuts[-1]],
            "resampling_unit": "population seed" if clusters else "synthetic case within profile"}


def _summarize(rows, failures):
    report = {"status": "complete" if not failures else "incomplete", "failures": failures}
    if failures:
        return report
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"], row["mode"]].append(row)
    metrics = {f"{m}_{mode}": diagnostic._metrics(g) for (m, mode), g in groups.items()}
    comparisons = {}
    for model in diagnostic.MODELS:
        for m, mode in [("program", "extracted"), (model, "guided")]:
            if (m, mode) not in groups:
                continue
            name = f"{model}_direct_to_{m}_{mode}"
            comparisons[name] = _paired(groups[model, "direct"], groups[m, mode])
    return {**report, "metrics": metrics, "paired": comparisons}


def _improved(report, model, candidate):
    if report["status"] != "complete":
        return False
    metric = report["metrics"][candidate]
    direct = report["metrics"][f"{model}_direct"]
    change = report["paired"][f"{model}_direct_to_{candidate}"]
    r, original_r = metric["pearson_r"], direct["pearson_r"]
    return (change["paired_bootstrap_95_degrees"][1] < 0
            and r is not None and (original_r is None or r > original_r)
            and metric["cross_profile_concordance"] > direct["cross_profile_concordance"])


def _frozen_cases(source, archive):
    cohort, provenance = diagnostic._cohort(source)
    old_plan = _read(archive / "study-plan.json")
    report = _read(archive / "svo-diagnostic.json")
    if (report["status"] != "complete" or report["plan_sha256"] != digest(old_plan)
            or old_plan["archive"] != provenance or old_plan["cohort_sha256"] != digest(cohort)):
        raise ValueError("requires the audited Figure 10 diagnostic on these exact frozen roles")
    for role in cohort:
        recorded = _read(archive / "allocations" / role["alias"] / "allocation.json")
        role["survey"] = {**role["survey"], "independent_resource_choices": recorded["evidence"]}
    return cohort


def run(root, source, archive, workers):
    development = list(diagnostic._controls())
    holdout = list(_held_out())
    alternate = _generator_profile(OLLAMA_ORIGIN, "llama3:latest", 0.1)
    models = {"qwen": local_role_profile(), "llama": alternate["profile"]}
    old_plan = _read(archive / "study-plan.json")
    if old_plan["models"] != models or old_plan["llama_installation"] != alternate:
        raise ValueError("archived direct Surveyor models no longer match the current endpoints")
    plan = {"version": VERSION, "models": models, "llama_installation": alternate,
            "development_sha256": digest(development), "holdout_sha256": digest(holdout),
            "slider_sha256": digest(slider_form()), "prompt_sha256": digest([SURVEYOR_SYSTEM, GUIDED]),
            "llama_transport_sha256": digest([diagnostic.LLAMA_CONTEXT, diagnostic.LLAMA_OUTPUT]),
            "previous_diagnostic_sha256": digest(old_plan), "archive": str(archive), "source": str(source),
            "preference_fit": "maximum revealed-choice agreement under linear self/other utility",
            "gate": "holdout paired MAE interval below zero plus higher correlation and profile concordance",
            "controls": "known-angle linear utility, different actors and payoff menus in holdout"}
    root.mkdir(parents=True, exist_ok=True)
    path = root / "study-plan.json"
    with (root / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists() and _read(path) != plan:
            raise ValueError("Figure 10 measurement calibration protocol changed")
        write_json(path, plan)
        report = {"plan_sha256": digest(plan), "status": "incomplete"}
        all_rows = []
        for split, cases in (("development", development), ("holdout", holdout)):
            rows, failures = _rows(root, plan, split, cases, workers)
            all_rows.extend({"split": split, **row} for row in rows)
            report[split] = _summarize(rows, failures)
            write_json(root / "svo-measurement-calibration.json", report)
            if failures:
                return report
        check = report["holdout"]
        verified = {m: _improved(check, m, "program_extracted") for m in diagnostic.MODELS}
        guided = tuple(m for m in diagnostic.MODELS if _improved(check, m, f"{m}_guided"))
        report["holdout_gate"] = {"program_passed": all(verified.values()),
                                  "program_vs_direct": verified, "guided_models_passed": guided}
        write_json(root / "svo-measurement-calibration.json", report)
        if all(verified.values()):
            cohort = _frozen_cases(source, archive)
            print(f"Holdout passed; retesting {len(cohort)} frozen roles", flush=True)
            rows, failures = _rows(root, plan, "frozen", cohort, workers, archived=archive, guided=guided)
            all_rows.extend({"split": "frozen", **row} for row in rows)
            report["frozen"] = _summarize(rows, failures)
            report["status"] = report["frozen"]["status"]
        else:
            report["status"] = "holdout_failed"
        with (root / "figure10-calibration-points.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
        write_json(root / "svo-measurement-calibration.json", report)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate and retest a staged Figure 10 Slider measurement")
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    args = parser.parse_args(argv)
    result = run(args.directory.resolve(), args.source.resolve(), args.archive.resolve(), args.workers)
    return int(result["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
