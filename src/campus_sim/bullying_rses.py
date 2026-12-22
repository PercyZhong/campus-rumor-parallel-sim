"""Paired RSES replication from committed school-bullying runs."""

import argparse
import asyncio
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import StatisticsError, correlation, fmean, linear_regression

from .domain import Config
from .llm_roles import write_json
from .measurement_repeat import compare_reports
from .school_bullying import VALUE_KEYS, VALUE_VERSION
from .surveyor import preview_surveys, save_surveys, survey_run

VERSION = "edumirror-bullying-rses-v1"
SEEDS = tuple(range(11, 133, 11))
DAYS = 6
ROUNDS = ("bullying-rses-r01", "bullying-rses-r02")
PRIVATE_FIELDS = {"self_esteem", *VALUE_KEYS, "psychological_effect", "delta_value_0_10"}
CASE_CONFIGURATION = {"start": 1, "end": DAYS, "n_students": 5, "n_staff": 1, "class_size": 5,
                      "condition": "baseline", "scenario": "school_bullying",
                      "bullying_teacher_strategy": "none", "bullying_value_study": True}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _expected_plan():
    return {"version": VERSION, "days": DAYS, "seeds": list(SEEDS), "rounds": list(ROUNDS),
            "runs": [{"name": f"seed-{seed}", "config": {**CASE_CONFIGURATION, "seed": seed}}
                     for seed in SEEDS]}


def _plan(root):
    plan = _read(root / "study-plan.json")
    if plan != _expected_plan():
        raise ValueError("study plan does not match the frozen bullying RSES protocol")
    return plan


def _case(run, config):
    status = _read(run / "runner-status.json")
    manifest = _read(run / "runner.json")["contract"]
    actual = manifest["configuration"]["plugins"]["campus"]
    summary = _read(run / "summary.json")
    study = summary["school_bullying"]["value_study"]
    if (status["status"] != "completed" or status["complete_step"] != DAYS
            or summary["complete_steps"] != DAYS or status["run_id"] != summary["run_id"]
            or Config.parse(actual) != Config.parse(config)
            or manifest["release"].get("bullying_value_protocol") != VALUE_VERSION
            or study["protocol"] != VALUE_VERSION or len(study["targets"]) != 1):
        raise ValueError("completed case disagrees with the frozen study plan")
    actor, values = next(iter(study["targets"].items()))
    return actor, values


def prepare(root):
    from society0.kernel.runner import run_plan

    from .analysis import export
    from .plan import build

    root.mkdir(parents=True, exist_ok=True)
    path = root / "study-plan.json"
    if not path.exists():
        with path.open("x", encoding="utf-8") as stream:
            json.dump(_expected_plan(), stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    plan = _plan(root)
    for item in plan["runs"]:
        run, config = root / item["name"], item["config"]
        if not (run / "runner-status.json").exists():
            asyncio.run(run_plan(run, build(config)))
        if (_read(run / "runner-status.json")["status"] == "completed"
                and not all((run / name).is_file() for name in (
                    "summary.json", "events.jsonl", "role_snapshots.jsonl", "role_snapshots.meta.json"))):
            export(run)
        _case(run, config)
    _execution_cases(root, plan)
    return {"cases": len(plan["runs"]), "plan": str(path)}


def _execution_cases(root, plan):
    cases = []
    releases = []
    for item in plan["runs"]:
        run, config = root / item["name"], item["config"]
        releases.append(_read(run / "runner.json")["contract"]["release"])
        actor, values = _case(run, config)
        cases.append((config["seed"], run, actor, values))
    if any(release != releases[0] for release in releases[1:]):
        raise ValueError("study runs require one code and prompt version")
    return cases


def _contains_private(value):
    if isinstance(value, dict):
        return bool(PRIVATE_FIELDS.intersection(value)) or any(
            _contains_private(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_private(item) for item in value)
    return False


def _measure_case(case):
    seed, run, actor, values = case
    paths = []
    calls = 0
    for tag in ROUNDS:
        selection = {"actors": [actor], "days": [0, DAYS], "measurement_id": tag}
        report = None
        for _ in range(2):
            expected = preview_surveys(run, **selection)
            if expected["selected_packets"] != 2 or not expected["snapshots_available"]:
                raise ValueError("expected two committed frozen snapshots for the case")
            report = survey_run(run, **selection, max_calls=6)
            calls += report["measurement_model"]["calls"]
            if report["scope"]["source_hashes"] != expected["source_hashes"]:
                raise ValueError("frozen evidence changed during measurement")
            if any(_contains_private(audit["input"]) for audit in report["audit"]):
                raise ValueError("the Surveyor received private value states")
            path = save_surveys(run, report)
            if report["status"] != "needs_review":
                break
        paths.append(path)
    return {"seed": seed, "run": run.name, "actor": actor, "reports": paths, "calls": calls,
            **values}


def _case_scores(row):
    paths = row["reports"]
    measurements = compare_reports(paths)
    if [item["measurement_id"] for item in measurements["measurements"]] != list(ROUNDS):
        raise ValueError("unexpected measurement rounds in the case")
    if measurements["contract"]["run_dir"] != str(paths[0].parents[1].resolve()):
        raise ValueError("measurement case path disagrees with its source")
    actor = row["actor"]
    paired = {item["actor"]: item for item in measurements["initial_final_deltas"]}[actor]
    values = paired["values"]
    scores = [report["score"]["total"] for path in paths for report in _read(path)["results"]]
    if len(scores) != 4 or len(values) != len(ROUNDS):
        raise ValueError("case must have two pre/post measurement rounds")
    return {"delta_rses_by_round": values,
            "delta_rses_mean": fmean(values) if paired["n_complete"] == len(ROUNDS) else None,
            "delta_rses_repeat_range": paired["range"],
            "n_complete_questionnaires": sum(score is not None for score in scores),
            "report_statuses": [item["status"] for item in measurements["measurements"]],
            "item_exact_agreement": measurements["pairwise"][0]["exact_agreement_rate"]}


def association(rows, state_key, survey_key):
    pairs = [(row[state_key], row[survey_key]) for row in rows
             if row["incident_days"] and row[survey_key] is not None]
    result = {"n_cases": len(pairs), "pearson_r": None, "slope": None, "intercept": None}
    if len(pairs) >= 3:
        state, survey = zip(*pairs, strict=True)
        try:
            slope, intercept = linear_regression(state, survey)
            result.update(slope=slope, intercept=intercept)
            result["pearson_r"] = correlation(state, survey)
        except StatisticsError:
            pass
    return result


def measure(root, workers):
    plan = _plan(root)
    cases = _execution_cases(root, plan)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        measured = list(pool.map(_measure_case, cases))
    rows = []
    for case in measured:
        values = _case_scores(case)
        rows.append({**case, **values, "reports": [str(path.relative_to(root)) for path in case["reports"]]})
    for index, _tag in enumerate(ROUNDS):
        for row in rows:
            row[f"delta_rses_round_{index + 1}"] = row["delta_rses_by_round"][index]
    primary = [row for row in rows if row["incident_days"] and row["delta_rses_mean"] is not None]
    status = "needs_review" if any("needs_review" in row["report_statuses"] for row in rows) else "complete"
    result = {"version": VERSION, "status": status, "cases": rows, "n_planned_cases": len(cases),
              "n_exposed_cases": sum(bool(row["incident_days"]) for row in rows),
              "n_questionnaires_requested": len(cases) * len(ROUNDS) * 2,
              "n_questionnaires_complete": sum(row["n_complete_questionnaires"] for row in rows),
              "n_cases_with_both_pairs": sum(row["delta_rses_mean"] is not None for row in rows),
              "current_requests": sum(row["calls"] for row in rows),
              "primary": association(rows, "delta_value_0_10", "delta_rses_mean"),
              "legacy_self_esteem": association(rows, "legacy_delta_self_esteem_0_10", "delta_rses_mean"),
              "per_round": [association(rows, "delta_value_0_10", f"delta_rses_round_{i + 1}")
                            for i in range(len(ROUNDS))],
              "mean_internal_change": fmean(row["delta_value_0_10"] for row in primary) if primary else None,
              "mean_rses_change": fmean(row["delta_rses_mean"] for row in primary) if primary else None,
              "mean_absolute_repeat_difference": fmean(
                  row["delta_rses_repeat_range"] for row in primary) if primary else None,
              "rses_delta_direction": {label: sum(test(row["delta_rses_mean"]) for row in primary)
                  for label, test in (("negative", lambda value: value < 0),
                                      ("zero", lambda value: value == 0),
                                      ("positive", lambda value: value > 0))},
              "method": {"unit": "one synthetic target per population seed", "pre_day": 0,
                         "post_day": DAYS, "independent_rounds": list(ROUNDS),
                         "primary_sample": "observed bullying and both pre/post measurement pairs",
                         "rses_scale": [0, 30], "source_paper_rses_scale": [10, 40],
                         "value_scale_for_change": [0, 10], "imputation": "none"}}
    output = root / "rses-validation.json"
    write_json(output, result)
    fields = ("seed", "actor", "delta_value_0_10", "delta_rses_mean",
              "delta_rses_round_1", "delta_rses_round_2", "delta_rses_repeat_range")
    points = [{"seed": row["seed"], "actor": row["actor"], "incident_count": len(row["incident_days"]),
               **{key: row[key] for key in fields if key not in {"seed", "actor"}}} for row in primary]
    with (root / "figure15-points.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*fields, "incident_count"])
        writer.writeheader()
        writer.writerows(points)
    return {"report": str(output), "status": status, "primary": result["primary"],
            "calls": result["current_requests"], "questionnaires": result["n_questionnaires_complete"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description="校内欺凌前后 RSES 冻结配对复现")
    parser.add_argument("command", choices=("prepare", "measure"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args(argv)
    root = args.directory.resolve()
    result = prepare(root) if args.command == "prepare" else measure(root, args.workers)
    print(json.dumps(result, ensure_ascii=False))
    return 1 if result.get("status") == "needs_review" else 0


if __name__ == "__main__":
    raise SystemExit(main())
