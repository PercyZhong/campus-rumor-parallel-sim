"""Paired Figure 10 evidence diagnostic on the frozen day-two cohort."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

from .edumirror_cross_models import OLLAMA_ORIGIN, OllamaJSONClient, _generator_profile, _object
from .edumirror_individual import Cell, IncompleteCell
from .edumirror_svo_agreement import agreement
from .edumirror_svo_timing import DAY, REPAIR_HINT, SEEDS, STUDENTS, _read
from .llm_roles import digest, local_role_profile, write_json
from .surveyor import load_survey_input
from .svo_measurement import SURVEYOR_SYSTEM, score_slider, slider_form, slider_request
from .svo_study import CHOICE_EVENT, PROFILES

VERSION = "edumirror-svo-diagnostic-v1"
ACTOR_ID = re.compile(r"\bs\d{3}\b")
MODES = ("original", "augmented", "positive_control")
MODELS = ("qwen", "llama")
ORDER = tuple(reversed(PROFILES))
CONTROLS = {"competitive": (-16, -15.6, -13.6, -12.5),
            "individualistic": (-7, 1, 10, 21), "prosocial": (24, 36, 46, 55),
            "altruistic": (57.5, 58.8, 60.1, 61)}
# (Cost to oneself, gain to the other); the ratios straddle the four profile ranges.
TRADEOFFS = ((-4, 15), (-3, 14), (-2, 14), (0, 12), (2, 14), (4, 12),
             (7, 15), (9, 13), (10, 10), (14, 10), (17, 11), (17, 10))
BEHAVIOR_SYSTEM = (
    "Act as this fictional student at the frozen time in the record. In each independent simulated "
    "resource task, choose which allocation to implement for yourself and an anonymous other student. "
    "Use the persona, current and expected needs, and your social orientation. An orientation near zero "
    "puts more weight on your own points. Negative values can favor relative advantage. Higher positive "
    "values put more weight on the other's points. Resolve your own trade-offs on each task. Each choice "
    "is applied separately and does not change any other task. Return only a JSON object with actor, day "
    "and choices. In choices use each supplied task ID once and an integer position 0 or 1. Copy actor and day."
)
BEHAVIOR_REPAIR = (
    "Return choices as an object keyed by every task ID. Each value is the selected option's position, 0 or 1.",
    "Copy the literal keys a01 through a12 from tasks and the literal actor and day. Return no other keys.",
)
LLAMA_CONTEXT = 4096
LLAMA_OUTPUT = (
    "\nReturn only actor, day and choices. The resource history contains past decisions; use it as "
    "context and do not repeat it. Answer the six items q1 through q6 with one integer each."
)


def _mask(value, aliases):
    if isinstance(value, str):
        return ACTOR_ID.sub(lambda match: aliases[match[0]], value)
    if isinstance(value, dict):
        return {_mask(key, aliases): _mask(item, aliases) for key, item in value.items()}
    if isinstance(value, list):
        return [_mask(item, aliases) for item in value]
    return value


def _cohort(source):
    plan, report = (_read(source / name) for name in ("study-plan.json", "svo-timing-agreement.json"))
    if (report["status"] != "complete" or report["plan_sha256"] != digest(plan)
            or report["paired_actors"] != len(SEEDS) * STUDENTS or report["paired_seeds"] != list(SEEDS)
            or plan["instrument_sha256"] != digest(slider_form()) or plan["prompt_sha256"] != digest(SURVEYOR_SYSTEM)):
        raise ValueError("requires the complete 64-actor Figure 10 timing archive and its frozen Slider form")
    cohort, provenance = [], {}
    for seed in SEEDS:
        directory = source / f"seed-{seed:03d}"
        run = directory / "simulation"
        pairs = _read(directory / "timing-pairs.json")
        origin = load_survey_input(run, days=[DAY])
        frozen = _read(run / "in-situ-slider.json")
        if (pairs["plan_sha256"] != digest(plan) or frozen["plan_sha256"] != digest(plan)
                or pairs["run_id"] != origin["run_id"] or origin["seed"] != seed):
            raise ValueError("timing archive provenance mismatch")
        rows = {row["actor"]: row for row in pairs["rows"]}
        packets = {p["actor"]: p for p in origin["packets"]}
        events_bytes = (run / "events.jsonl").read_bytes()
        if hashlib.sha256(events_bytes).hexdigest() != origin["source_hashes"]["events.jsonl"]:
            raise ValueError("committed event archive changed")
        states = {e["actor"]: e["detail"]["study_state"] for line in events_bytes.splitlines()
                  if (e := json.loads(line))["action"] == CHOICE_EVENT and e["day"] == DAY}
        if len(rows) != STUDENTS or rows.keys() != packets.keys() or rows.keys() != states.keys():
            raise ValueError("frozen seed does not contain eight matched actors")
        aliases = {actor: "p" + digest([VERSION, seed, actor])[:8] for actor in rows}
        for actor, row in sorted(rows.items()):
            state, packet = states[actor], packets[actor]
            if (row["day"] != DAY or row["seed"] != seed or row["evidence_sha256"] != packet["sha256"]
                    or frozen["packet_sha256"][actor] != packet["sha256"]
                    or state["angle"] != row["internal_angle"] or state["assigned_profile"] != row["profile"]):
                raise ValueError("frozen angle, profile or visible packet disagrees with committed evidence")
            masked = _mask(slider_request(packet), aliases)
            cohort.append({"seed": seed, "source_actor": actor, "alias": aliases[actor], "profile": row["profile"],
                           "internal_angle": row["internal_angle"], "evidence_sha256": packet["sha256"],
                           "survey": masked, "state": {k: state[k] for k in ("angle", "current", "expected")}})
        provenance[str(seed)] = {"run_id": origin["run_id"], "source_hashes": origin["source_hashes"]}
    return cohort, provenance


def _tasks(alias):
    rng = Random(f"{VERSION}:{alias}")
    order = list(TRADEOFFS)
    rng.shuffle(order)
    items = {}
    for idx, (cost, gain) in enumerate(order, 1):
        own, other = rng.randrange(22, 44), rng.randrange(8, 23)
        alternatives = [(own, other), (own - cost, other + gain)]
        rng.shuffle(alternatives)
        items[f"a{idx:02}"] = [{"position": position, "self": x, "other": y}
                                for position, (x, y) in enumerate(alternatives)]
    return items


def _preferences(angle, menus):
    radians = math.radians(angle)
    own, other = math.cos(radians), math.sin(radians)
    return {key: max(options, key=lambda row: (own * row["self"] + other * row["other"],
                                                row["self"]))["position"] for key, options in menus.items()}


def _choice_evidence(tasks, choices):
    return [{"options": choices_for_task, "chosen_position": choices[key]}
            for key, choices_for_task in tasks.items()]


def _decode(tasks, selections):
    grid = [idx / 4 for idx in range(-72, 269)]
    counts = [sum(selections[key] == position for key, position in _preferences(angle, tasks).items())
              for angle in grid]
    best = max(counts)
    plausible = [angle for angle, score in zip(grid, counts, strict=True) if score == best]
    return {"angle_degrees": fmean(plausible), "choice_consistency": best / len(tasks),
            "compatible_range_degrees": [min(plausible), max(plausible)]}


def _check_behavior(packet, body):
    selections = body.get("choices")
    if (set(body) != {"actor", "day", "choices"} or body["actor"] != packet["actor"] or body["day"] != DAY
            or not isinstance(selections, dict) or selections.keys() != packet["tasks"].keys()
            or any(type(value) is not int or value not in (0, 1) for value in selections.values())):
        raise ValueError("allocation behavior must choose one stated position per independent task")
    return selections


def _allocate(root, plan, actor):
    tasks = _tasks(actor["alias"])
    context = {key: value for key, value in actor["survey"].items() if key != "items"}
    packet = {**context, "tasks": tasks, "frozen_actor_state": actor["state"]}
    directory = root / "allocations" / actor["alias"]
    cell = Cell(directory, digest(plan), plan["models"]["qwen"], version=VERSION)
    selected = cell.request("individual_planner", BEHAVIOR_SYSTEM, packet, _check_behavior, 420,
                            measurement_id="allocation-behavior", repair_hint=BEHAVIOR_REPAIR)
    result = {"evidence": _choice_evidence(tasks, selected), "decoder": _decode(tasks, selected)}
    write_json(directory / "allocation.json", result)
    return result


def _controls():
    for profile in ORDER:
        for angle in CONTROLS[profile]:
            alias = "p" + digest([VERSION, "control", angle])[:8]
            tasks = _tasks(alias)
            selected = _preferences(angle, tasks)
            packet = {"actor": alias, "day": DAY,
                      "persona": ["A fictional student participating in independent resource exercises."],
                      "own_recent_study_outcomes": [], "items": slider_form(),
                      "independent_resource_choices": _choice_evidence(tasks, selected)}
            yield {"seed": "control", "alias": alias, "profile": profile, "internal_angle": angle, "survey": packet,
                   "decoder": _decode(tasks, selected)}


def _slider_schema(_system, packet):
    return _object({"actor": {"enum": [packet["actor"]]}, "day": {"enum": [DAY]},
                    "choices": _object({key: {"type": "integer", "minimum": 0, "maximum": 8}
                                        for key in packet["items"]})})


def _survey(root, plan, model, mode, packet, *, system=SURVEYOR_SYSTEM):
    directory = root / "answers" / model / mode / packet["actor"]
    profile = plan["models"][model]
    client, tokens = None, 640
    if model == "llama":
        client = OllamaJSONClient(profile, _slider_schema, max_calls=44, context_size=LLAMA_CONTEXT,
                                  compact_input=True)
        system += LLAMA_OUTPUT
        tokens = 256
        packet = {k: v for k, v in packet.items() if k != "items"} | {"items": packet["items"]}
    cell = Cell(directory, digest(plan), profile, version=VERSION, client=client)
    rating = cell.request("surveyor", system, packet, score_slider, tokens,
                          measurement_id="figure10-diagnostic", repair_hint=REPAIR_HINT)
    write_json(directory / "answer.json", rating)
    return rating


def _metrics(rows):
    groups = {profile: [r["slider_angle"] for r in rows if r["profile"] == profile] for profile in ORDER}
    comparisons = [int(left < right) + 0.5 * (left == right)
                   for low, high in combinations(ORDER, 2) for left in groups[low] for right in groups[high]]
    means = {profile: fmean(values) for profile, values in groups.items()}
    return {**agreement(rows), "profile_means": means, "profile_counts": {p: len(g) for p, g in groups.items()},
            "extreme_profile_gap_degrees": means[ORDER[-1]] - means[ORDER[0]],
            "cross_profile_concordance": fmean(comparisons),
            "mae_vs_ideal_slider_degrees": fmean(abs(row["slider_angle"] - row["ideal_slider_angle"])
                                                for row in rows)}


def _ideal(angle):
    form = slider_form()
    packet = {"actor": "reference", "day": DAY, "items": form}
    response = {"actor": packet["actor"], "day": DAY, "choices": _preferences(angle, form)}
    return score_slider(packet, response)["angle_degrees"]


def _row(actor, model, mode, angle):
    row = {key: actor[key] for key in ("seed", "alias", "profile", "internal_angle")}
    return {**row, "model": model, "mode": mode, "slider_angle": angle,
            "slider_minus_internal": angle - row["internal_angle"], "ideal_slider_angle": _ideal(row["internal_angle"])}


def _changes(original, augmented):
    previous = {row["alias"]: abs(row["slider_minus_internal"]) for row in original}
    per_seed = defaultdict(list)
    for row in augmented:
        per_seed[row["seed"]].append(abs(row["slider_minus_internal"]) - previous[row["alias"]])
    means = {seed: fmean(values) for seed, values in sorted(per_seed.items())}
    deltas = list(means.values())
    rng = Random(f"{VERSION}:bootstrap")
    sampled = [fmean(rng.choices(deltas, k=len(deltas))) for _ in range(5000)]
    cuts = quantiles(sampled, n=40, method="inclusive")
    return {"mean_delta_mae_degrees": fmean(deltas), "by_seed_delta_mae_degrees": means,
            "seed_cluster_bootstrap_95_degrees": [cuts[0], cuts[-1]]}


def _summarize(root, plan, cohort, controls, observed, answers, failures):
    actors = {entry["alias"]: entry for entry in [*cohort, *controls]}
    rows = [_row(actors[alias], model, mode, rating["angle_degrees"])
            for (model, mode, alias), rating in sorted(answers.items())]
    complete = len(observed) == len(cohort) and len(answers) == 2 * (2 * len(cohort) + len(controls)) and not failures
    report = {"status": "complete" if complete else "incomplete", "plan_sha256": digest(plan),
              "n_frozen_actors": len(cohort), "n_positive_controls": len(controls),
              "n_behavior_records": len(observed), "n_survey_answers": len(answers), "failures": failures}
    if rows:
        with (root / "figure10-diagnostic-points.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if complete:
        by_model = {model: {mode: [r for r in rows if (r["model"], r["mode"]) == (model, mode)] for mode in MODES}
                    for model in MODELS}
        report["models"] = {model: {**{mode: _metrics(group) for mode, group in samples.items()},
                                    "paired_change": _changes(samples["original"], samples["augmented"])}
                            for model, samples in by_model.items()}
        for mode, group in [("observed", cohort), ("positive_control", controls)]:
            results = [observed[a["alias"]]["decoder"] if mode == "observed" else a["decoder"] for a in group]
            decoded = [_row(actor, "behavior_decoder", mode, result["angle_degrees"])
                       for actor, result in zip(group, results, strict=True)]
            report.setdefault("behavior_decoder", {})[mode] = {
                **_metrics(decoded), "mean_choice_consistency": fmean(v["choice_consistency"] for v in results)}
        report["instrument_reference"] = _metrics([
            _row(a, "ideal_slider", "positive_control", _ideal(a["internal_angle"])) for a in controls])
    write_json(root / "svo-diagnostic.json", report)
    return report


def run(root, source, workers):
    cohort, provenance = _cohort(source)
    controls = list(_controls())
    alternate = _generator_profile(OLLAMA_ORIGIN, "llama3:latest", 0.1)
    plan = {"version": VERSION, "source": str(source), "archive": provenance,
            "cohort_sha256": digest(cohort), "controls_sha256": digest(controls),
            "models": {"qwen": local_role_profile(), "llama": alternate["profile"]},
            "llama_installation": alternate, "slider_sha256": digest(slider_form()),
            "surveyor_sha256": digest(SURVEYOR_SYSTEM), "behavior_sha256": digest([TRADEOFFS, BEHAVIOR_SYSTEM]),
            "protocol": {"primary_unit": "archived population seed", "observed_behavior": "new Qwen allocation choices",
                         "control_behavior": "synthetic deterministic utility choices at known preset angles",
                         "blinding": "stateless requests, opaque actor IDs, no reference angle or label in survey packets"}}
    root.mkdir(parents=True, exist_ok=True)
    path = root / "study-plan.json"
    transport_path = root / "llama-transport.json"
    transport = {"context_tokens": LLAMA_CONTEXT, "compact_json": True, "items_serialized_last": True,
                 "output_prompt_sha256": digest(LLAMA_OUTPUT)}
    with (root / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists() and _read(path) != plan:
            raise ValueError("Figure 10 diagnostic protocol changed since the first request")
        if transport_path.exists() and _read(transport_path) != transport:
            raise ValueError("Llama questionnaire transport differs from its archived settings")
        write_json(path, plan)
        write_json(transport_path, transport)
        write_json(root / "source-reference.json", [
            {k: v for k, v in a.items() if k not in ("survey", "state")} for a in [*cohort, *controls]])
        observed, answers, failures, futures = {}, {}, [], {}
        with ThreadPoolExecutor(max_workers=workers) as qwen, ThreadPoolExecutor(max_workers=workers) as llama:
            pools = {"qwen": qwen, "llama": llama}

            def survey(mode, packet):
                for model, pool in pools.items():
                    f = pool.submit(_survey, root, plan, model, mode, packet)
                    futures[f] = model, mode, packet["actor"]

            allocations = {qwen.submit(_allocate, root, plan, actor): actor for actor in cohort}
            for actor in cohort:
                survey("original", actor["survey"])
            for actor in controls:
                survey("positive_control", actor["survey"])
            for f in as_completed(allocations):
                actor = allocations[f]
                try:
                    result = f.result()
                except IncompleteCell as error:
                    failures.append({"allocation": actor["alias"], "reason": str(error)})
                    continue
                observed[actor["alias"]] = result
                survey("augmented", {**actor["survey"], "independent_resource_choices": result["evidence"]})
                if len(observed) % 8 == 0:
                    print(f"Figure 10 diagnostic: {len(observed)}/64 allocation records", flush=True)
            for i, f in enumerate(as_completed(futures), 1):
                key = futures[f]
                try:
                    answers[key] = f.result()
                except IncompleteCell as error:
                    failures.append({"survey": list(key), "reason": str(error)})
                if i % 24 == 0 or i == len(futures):
                    print(f"Figure 10 diagnostic: {len(answers)}/{len(futures)} survey responses", flush=True)
        return _summarize(root, plan, cohort, controls, observed, answers, failures)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Diagnose Figure 10 on frozen actors with two blind Surveyors")
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    args = parser.parse_args(argv)
    report = run(args.directory.resolve(), args.source.resolve(), args.workers)
    return int(report["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
