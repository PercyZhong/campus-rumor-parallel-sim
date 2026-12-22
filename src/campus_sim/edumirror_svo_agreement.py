"""Recalculate EduMirror Figure 10 from archived SVO trajectories and Slider forms."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import StatisticsError, correlation, fmean, stdev

from .analysis_agent import batch_evidence
from .llm_roles import write_json
from .svo_measurement import score_slider, slider_form

SCENARIOS = ("study_group", "class_collaboration", "leadership_election")
VERSION = "edumirror-svo-angle-agreement-v1"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _collect(path, scenario):
    batch = path.parent.parent
    plan_path = batch / "resolved-plan.json"
    plan, measurement = _read(plan_path), _read(path)
    if measurement["status"] != "complete" or plan["comparison_axis"] != "svo_mode":
        raise ValueError("agreement requires a complete SVO simulation and measurement")
    batch_evidence(batch, plan_path)
    rows = []
    form = slider_form()
    for case in plan["runs"]:
        config, name = case["config"], case["name"]
        if (config.get("svo_setting") or "study_group") != scenario:
            raise ValueError("the measurement belongs to another SVO scenario")
        if config["svo_mode"] != "dynamic":
            continue
        summary = _read(batch / name / "summary.json")
        actors = summary["svo_study"]["actors"]
        surveys = measurement["runs"][name]["slider"]
        if len(surveys) != len(actors) or {survey["actor"] for survey in surveys} != set(actors):
            raise ValueError("Slider coverage differs from the committed dynamic SVO group")
        for survey in surveys:
            actor, scored = survey["actor"], survey["result"]
            state = actors[actor]["final"]
            positions = {item: allocation["position"] for item, allocation in scored["allocations"].items()}
            packet = {"actor": actor, "day": config["end"], "items": form}
            recomputed = score_slider(packet, {"actor": actor, "day": config["end"], "choices": positions})
            internal, angle = state["angle"], recomputed["angle_degrees"]
            delta = angle - internal
            if (survey["status"] != "completed" or recomputed != scored or internal != survey["internal_final_angle"]
                    or survey["assigned_profile"] != state["assigned_profile"]
                    or not math.isclose(delta, survey["slider_minus_internal"], abs_tol=1e-6)):
                raise ValueError("Slider score or internal angle does not match the frozen records")
            rows.append({"scenario": scenario, "seed": config["seed"], "repetition": case.get("repetition", 1),
                         "run": name, "actor": actor, "profile": state["assigned_profile"],
                         "day": config["end"], "internal_angle": internal, "slider_angle": angle,
                         "slider_minus_internal": round(delta, 6)})
    if not rows:
        raise ValueError("the report contains no paired dynamic SVO measurements")
    return rows


def agreement(rows):
    x, y = [[row[key] for row in rows] for key in ("internal_angle", "slider_angle")]
    differences = [row["slider_minus_internal"] for row in rows]
    try:
        pearson = correlation(x, y)
    except StatisticsError:
        pearson = None
    return {"pairs": len(rows), "population_seeds": sorted({row["seed"] for row in rows}),
            "pearson_r": pearson, "mean_bias_degrees": fmean(differences),
            "mean_absolute_error_degrees": fmean(map(abs, differences)),
            "root_mean_square_error_degrees": math.sqrt(fmean(delta ** 2 for delta in differences)),
            "internal_angle_range": [min(x), max(x)], "slider_angle_range": [min(y), max(y)],
            "internal_angle_sd": stdev(x) if len(x) > 1 else None,
            "slider_angle_sd": stdev(y) if len(y) > 1 else None}


def analyze(root, paths):
    root.mkdir(parents=True, exist_ok=True)
    rows, sources = [], {}
    for scenario, path in zip(SCENARIOS, paths, strict=True):
        rows.extend(_collect(path, scenario))
        sources[scenario] = {"report": str(path.resolve()),
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    with (root / "figure10-points.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {"version": VERSION, "status": "complete", "sources": sources, "overall": agreement(rows),
              "scenarios": {scenario: agreement([row for row in rows if row["scenario"] == scenario])
                            for scenario in SCENARIOS},
              "protocol": {"population": "completed dynamic SVO runs", "timing": "settled last day",
                           "measurement": "post-hoc Surveyor from frozen last-day role evidence",
                           "pairing": "scenario, seed, repetition, actor and final day",
                           "interpretation": "descriptive agreement; repeated actors share population seeds"}}
    write_json(root / "svo-angle-agreement.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Recompute the Figure 10 SVO angle agreement")
    parser.add_argument("directory", type=Path)
    parser.add_argument("study_group", type=Path)
    parser.add_argument("class_collaboration", type=Path)
    parser.add_argument("leadership_election", type=Path)
    args = parser.parse_args(argv)
    result = analyze(args.directory, [args.study_group, args.class_collaboration, args.leadership_election])
    print(json.dumps(result["overall"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
