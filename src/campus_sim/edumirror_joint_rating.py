"""Blindly interleave the raw and normalized views of the same trajectories."""

import argparse
import csv
import fcntl
import itertools
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from random import Random
from statistics import fmean, stdev

from .edumirror_benchmark import METHODS, RATER, _ratings_response
from .edumirror_individual import Cell, IncompleteCell
from .edumirror_style import (
    PRIMARY_BASELINES,
    _load,
    _pair_results,
    _ranking,
    _read,
    _validate_cell,
)
from .llm_roles import digest, local_role_profile, write_json

VERSION = "edumirror-joint-style-rating-v1"
STYLES = ("raw", "normalized")
REPAIR = "Return exactly the supplied comparison IDs once each, with winner A, B or tie and brief evidence."


def _sources(originals, normalized):
    original, raw, history = _load(originals)
    report, style_plan = (_read(normalized / name) for name in ("style-robustness.json", "study-plan.json"))
    if (report["status"] != "complete" or report["normalized_traces"] != len(raw)
            or report["plan_sha256"] != digest(style_plan) or style_plan["source_plan_sha256"] != digest(original)
            or style_plan["source_trace_sha256"] != digest([raw[key] for key in sorted(raw)])):
        raise ValueError("normalized records do not match the original 306 traces")
    edits, second_history = {}, {}
    for key, trace in raw.items():
        scene, seed, method = key
        path = normalized / scene / f"seed-{seed}"
        item = _read(path / method / "style-normalized.json")
        revised = item["public_trace"]
        if (item["plan_sha256"] != digest(style_plan) or item["source_sha256"] != digest(trace)
                or (item["scene"], item["seed"], item["method"]) != key or
                len(revised) != len(trace) or any(
                    {k: v for k, v in a.items() if k != "speech"} != {k: v for k, v in b.items() if k != "speech"}
                    for a, b in zip(trace, revised, strict=True))):
            raise ValueError("style variants changed a committed action, result or turn")
        edits[key] = revised
        if (scene, seed) not in second_history:
            scores = _read(path / "judgments" / "ratings.json")
            _validate_cell(scores, scene, seed, digest(style_plan))
            second_history[scene, seed] = scores
    return original, {"raw": raw, "normalized": edits}, {"raw": history, "normalized": second_history}, style_plan


def _rate_cell(root, fingerprint, model, scene, seed, variants, repeat_order):
    key = scene["key"]
    path = root / key / f"seed-{seed}"
    cell = Cell(path, fingerprint, model, max_calls=155, version=VERSION)
    pairs = list(itertools.combinations(METHODS, 2))
    slots = [(style, reverse, False) for style in STYLES for reverse in (False, True)]
    if repeat_order is not None:
        slots += [(style, repeat_order, True) for style in STYLES]
    ratings = {style: [] for style in STYLES}
    repeated = {style: [] for style in STYLES}
    random = Random(f"{VERSION}:{key}:{seed}")
    for start in range(0, len(pairs), 3):
        scheduled = slots.copy()
        random.shuffle(scheduled)
        for style, reverse, repeat in scheduled:
            subset = pairs[start:start + 3]
            ordered = [pair[::-1] if reverse else pair for pair in subset]
            traces = variants[style]
            packet = {"context": scene["context"], "participant_role": scene["actor"], "comparisons": [
                {"id": f"pair-{i}", "A": traces[left], "B": traces[right]}
                for i, (left, right) in enumerate(ordered, start)]}
            tag = f"{style}-{'reverse' if reverse else 'forward'}-{'repeat' if repeat else 'primary'}"
            scored = cell.request("pairwise_rater", RATER, packet, _ratings_response, 1200,
                                  measurement_id=tag, repair_hint=REPAIR)
            target = repeated if repeat else ratings
            for offset, (left, right) in enumerate(ordered, start):
                result = scored[f"pair-{offset}"]
                target[style].append({"A": left, "B": right, "winner": result["winner"],
                                      "evidence": result["evidence"], "reverse": reverse})
    result = {"scenario": key, "seed": seed, "plan_sha256": fingerprint,
              "primary": ratings, "repeated": repeated, "repeat_order": repeat_order}
    for style, rows in ratings.items():
        _validate_cell({**result, "ratings": rows}, key, seed, fingerprint)
        if repeat_order is not None and len(repeated[style]) != 15:
            raise ValueError("incomplete same-order repetition")
    write_json(path / "joint-ratings.json", result)
    return result


def _label(row):
    return "tie" if row["winner"] == "tie" else row[row["winner"]]


def _agreement(pairs):
    pairs = list(pairs)
    if not pairs:
        return {"n": 0, "exact_agreement": None, "opposite_winner": None, "mean_absolute_score_change": None}
    return {"n": len(pairs), "exact_agreement": fmean(a == b for a, b in pairs),
            "opposite_winner": fmean(a != b and "tie" not in (a, b) for a, b in pairs),
            "mean_absolute_score_change": fmean(0 if a == b else 0.5 if "tie" in (a, b) else 1
                                                for a, b in pairs)}


def _matched(left, right):
    first = {(row["A"], row["B"]): _label(row) for row in left}
    return [(first[row["A"], row["B"]], _label(row)) for row in right]


def _reverse(rows):
    first = {(row["A"], row["B"]): _label(row) for row in rows if not row["reverse"]}
    return [(first[row["B"], row["A"]], _label(row)) for row in rows if row["reverse"]]


def _style_summary(cells, history):
    results = {}
    for style in STYLES:
        matrix = _pair_results([{"ratings": cell["primary"][style]} for cell in cells])
        results[style] = {
            "matrix": matrix, "ranking": _ranking(matrix),
            "same_order_repeat": _agreement(pair for c in cells
                                            for pair in _matched(c["primary"][style], c["repeated"][style])),
            "order_swap": _agreement(pair for c in cells for pair in _reverse(c["primary"][style])),
            "rerate_vs_archive": _agreement(pair for c in cells for pair in _matched(
                c["primary"][style], history[style][c["scenario"], c["seed"]]["ratings"])),
        }
    return results


def _paired_effect(cells):
    result = {}
    for method in PRIMARY_BASELINES:
        differences = []
        for cell in cells:
            values = {}
            for style in STYLES:
                relevant = [row for row in cell["primary"][style]
                            if {row["A"], row["B"]} == {"value_driven", method}]
                values[style] = fmean({"value_driven": 1, "tie": 0.5, method: 0}[_label(row)] for row in relevant)
            differences.append(values["normalized"] - values["raw"])
        result[method] = {"n_cells": len(differences), "mean_gain": fmean(differences) if differences else None,
                          "sd": stdev(differences) if len(differences) > 1 else None,
                          "higher": sum(x > 0 for x in differences), "lower": sum(x < 0 for x in differences)}
    return result


def run(root, originals, normalized, workers, limit):
    original, variants, history, style_plan = _sources(originals, normalized)
    model = local_role_profile()
    plan = {"version": VERSION, "model": model, "originals": str(originals), "normalized": str(normalized),
            "original_source_sha256": digest(original), "normalized_source_sha256": digest(style_plan),
            "input_sha256": {style: digest([records[key] for key in sorted(records)])
                             for style, records in variants.items()},
            "prompt_sha256": digest(RATER),
            "protocol": {"blinding": "same evaluator and rubric; variant and order interleaved across requests",
                         "same_order_repeat": "one population seed per scene, alternating presentation order",
                         "primary_units": "one scene/seed cell; reversed presentations belong to the same pair"}}
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "study-plan.json"
        if path.exists() and _read(path) != plan:
            raise ValueError("joint rating corpus or model protocol changed after capture")
        if not path.exists():
            write_json(path, plan)
        fingerprint = digest(plan)
        seeds = original["seeds"]
        cells, failures = [], []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {}
            for i, scene in enumerate(original["scenarios"][:limit]):
                for seed in seeds:
                    key = scene["key"]
                    inputs = {style: {method: variants[style][key, seed, method] for method in METHODS}
                              for style in STYLES}
                    repeat_order = bool(i % 2) if seed == seeds[i % len(seeds)] else None
                    job = pool.submit(_rate_cell, root, fingerprint, model, scene, seed, inputs, repeat_order)
                    jobs[job] = (key, seed)
            for i, future in enumerate(as_completed(jobs), 1):
                try:
                    cells.append(future.result())
                except IncompleteCell as error:
                    failures.append({"cell": list(jobs[future]), "reason": str(error)})
                if i % 3 == 0 or i == len(jobs):
                    print(f"Joint blind rating: {len(cells)}/{len(jobs)} cells complete", flush=True)
        cells.sort(key=lambda row: (row["scenario"], row["seed"]))
        by_style = _style_summary(cells, history)
        report = {"version": VERSION, "status": "complete" if len(cells) == len(jobs) and not failures else "incomplete",
                  "plan_sha256": fingerprint, "comparisons": len(cells), "expected_comparisons": len(jobs),
                  "primary_judgments": sum(len(c["primary"][s]) for c in cells for s in STYLES),
                  "repeated_judgments": sum(len(c["repeated"][s]) for c in cells for s in STYLES),
                  "wording_change": _agreement(pair for c in cells for pair in _matched(
                      c["primary"]["raw"], c["primary"]["normalized"])),
                  "by_style": by_style, "paired_style_effect": _paired_effect(cells), "failures": failures}
        with (root / "joint-style-points.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("baseline", "style", "wins", "losses", "ties", "decisive_win_rate", "half_tie_win_rate"))
            for method in PRIMARY_BASELINES:
                for style in STYLES:
                    row = by_style[style]["matrix"]["value_driven"][method]
                    writer.writerow((method, style, *row.values()))
        write_json(root / "joint-style-rating.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Interleave original and normalized trajectory ratings")
    parser.add_argument("directory", type=Path)
    parser.add_argument("originals", type=Path)
    parser.add_argument("normalized", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--settings", type=int, choices=range(1, 18), default=17)
    args = parser.parse_args(argv)
    result = run(args.directory.resolve(), args.originals.resolve(), args.normalized.resolve(),
                 args.workers, args.settings)
    return int(result["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
