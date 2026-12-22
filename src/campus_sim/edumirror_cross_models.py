"""Repeat the matched EduMirror corpus with a second local generator and a fixed judge."""

import argparse
import csv
import fcntl
import ipaddress
import json
import urllib.request
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from urllib.parse import urlsplit

from .edumirror_benchmark import (
    BASELINES,
    BENCHMARK_PLANNER,
    BENCHMARK_UPDATE,
    COMMON,
    DESIRE_UPDATE,
    DESIRES,
    METHODS,
    RATER,
    _frozen_plan,
    _run_trace,
)
from .edumirror_individual import IncompleteCell
from .edumirror_joint_rating import STYLES, _rate_cell, _sources
from .edumirror_style import PRIMARY_BASELINES, _normalization_case, _pair_results, _ranking, _read
from .llm_roles import digest, local_role_profile, write_json
from .models import ModelClient, _post, validate_base_url

VERSION = "edumirror-cross-model-local-v3"
OLLAMA_ORIGIN = "http://127.0.0.1:11434/v1"
TEXT = {"type": "string", "minLength": 1}
DELTA = {"type": "number", "minimum": -2, "maximum": 2}


def _object(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _three(items):
    return {"type": "array", "items": items, "minItems": 3, "maxItems": 3}


def _output_schema(method, system, packet):
    if system.startswith(BENCHMARK_PLANNER):
        action = {"enum": list(packet["available_actions"])}
        return _object({"candidates": _three(_object({
            "action": action, "response": {**TEXT, "maxLength": 110},
            "score": {"type": "integer", "minimum": 1, "maximum": 10},
        }))})
    if system.startswith(BENCHMARK_UPDATE):
        return _object({"changes": _object(dict.fromkeys(packet["active_needs"], DELTA))})
    if system.startswith(DESIRE_UPDATE):
        return _object({"changes": _object(dict.fromkeys(DESIRES, DELTA))})
    if not system.startswith(COMMON + "\n" + BASELINES[method]):
        raise ValueError("unexpected prompt for the alternate generator")
    action = {"enum": list(packet["options"])}
    statement = {**TEXT, "maxLength": 110}
    if method == "babyagi":
        return _object({"queue": {**_three(action), "uniqueItems": True}, "statement": statement})
    extra = {"react": ("rationale", {**TEXT, "maxLength": 190}),
              "llmob": ("plan", {**TEXT, "maxLength": 190}),
              "jag_concordia": ("commitment", {**TEXT, "maxLength": 190}),
              "d2a": ("expected_effects", _object(dict.fromkeys(DESIRES, DELTA)))}
    field, schema = extra[method]
    return _object({"action": action, "statement": statement, field: schema})


class OllamaJSONClient(ModelClient):
    def __init__(self, generator, output_schema, *, max_calls=80, context_size=None, compact_input=False):
        super().__init__(**generator, api_key="ollama-loopback", max_calls=max_calls, request_timeout=180)
        self.output_schema = output_schema
        self.context_size = context_size
        self.compact_input = compact_input

    def _request(self, system, user, max_tokens):
        self._reserve_call()
        packet = json.loads(user)
        schema = self.output_schema(system, packet)
        output_contract = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        formatting = ("\nOutput format only. Use the literal keys and types in this JSON schema, "
                      "with no additional prose. Repeated action keys within a list are invalid.\n"
                      + output_contract)
        if self.compact_input:
            user = json.dumps(packet, ensure_ascii=False, separators=(",", ":"))
        options = {"temperature": self.temperature, "num_predict": max_tokens}
        if self.context_size is not None:
            options["num_ctx"] = self.context_size
        response = _post(self.base_url.removesuffix("/v1") + "/api/chat", {}, {
            "model": self.model, "stream": False, "format": "json",
            "messages": [{"role": "system", "content": system + formatting},
                         {"role": "user", "content": user}],
            "options": options,
        }, timeout=self.request_timeout)
        return response["message"]["content"], {
            "prompt_tokens": response.get("prompt_eval_count", 0),
            "completion_tokens": response.get("eval_count", 0), "request_calls": 1,
        }


class _OllamaGenerator(OllamaJSONClient):
    def __init__(self, generator, method):
        super().__init__(generator, lambda system, packet: _output_schema(method, system, packet))


def _generator_profile(base_url, model, temperature):
    validate_base_url(base_url)
    parsed = urlsplit(base_url)
    host = parsed.hostname
    if host != "localhost" and not ipaddress.ip_address(host).is_loopback:
        raise ValueError("the alternate generator must be on a loopback Ollama endpoint")
    origin = base_url.rstrip("/").removesuffix("/v1")
    with urllib.request.urlopen(origin + "/api/tags", timeout=15) as response:
        tags = json.load(response)["models"]
    with urllib.request.urlopen(origin + "/api/version", timeout=15) as response:
        service_version = json.load(response)["version"]
    record = next((entry for entry in tags if entry["name"] == model), None)
    if record is None:
        raise ValueError("alternate generator is not installed on the local endpoint")
    return {"profile": {"provider": "local", "model": model, "temperature": temperature,
                        "base_url": base_url.rstrip("/"), "enable_thinking": None},
            "weights_sha256": record["digest"], "details": record["details"], "ollama_version": service_version}


def _load_joint(root):
    plan, report = (_read(root / name) for name in ("study-plan.json", "joint-style-rating.json"))
    if (report["status"] != "complete" or report["comparisons"] != 51 or report["plan_sha256"] != digest(plan)
            or plan["prompt_sha256"] != digest(RATER) or plan["model"] != local_role_profile()):
        raise ValueError("the first-stage archive must be complete and use this same evaluator")
    original, variants, _history, _style = _sources(Path(plan["originals"]), Path(plan["normalized"]))
    if (plan["original_source_sha256"] != digest(original) or plan["input_sha256"] !=
            {style: digest([records[key] for key in sorted(records)]) for style, records in variants.items()}):
        raise ValueError("the first-stage inputs changed after judging")
    if original["prompts_sha256"] != _frozen_plan()["prompts_sha256"]:
        raise ValueError("generator prompts differ from the archived primary benchmark")
    return plan, original


def _generate(root, plan_hash, generator, scene, seed, method):
    client = _OllamaGenerator(generator, method)
    return _run_trace(root, plan_hash, generator, scene, seed, method, client=client, repair_formats=True)


def _by_generator(cells):
    result = {}
    for mode in STYLES:
        matrix = _pair_results([{"ratings": cell["primary"][mode]} for cell in cells])
        result[mode] = {"matrix": matrix, "ranking": _ranking(matrix)}
    return result


def _summarize(root, joint, plan, generated, normalized, rated, failures, expected):
    indices = [(entry["scenario"], entry["seed"]) for entry in rated]
    qwen = [_read(joint / scene / f"seed-{seed}" / "joint-ratings.json") for scene, seed in indices]
    if any(row["plan_sha256"] != plan["joint_sha256"] for row in qwen):
        raise ValueError("fixed-rater comparison encountered another Qwen rating protocol")
    control, alternate = _by_generator(qwen), _by_generator(rated)
    comparisons = []
    for method in PRIMARY_BASELINES:
        row = {"baseline": method}
        for style in STYLES:
            before, after = (result[style]["matrix"]["value_driven"][method] for result in (control, alternate))
            row[style] = {"original": before, "alternate": after,
                          "alternate_minus_original": (
                              after["half_tie_win_rate"] - before["half_tie_win_rate"] if indices else None)}
        comparisons.append(row)
    report = {"version": VERSION, "status": "complete" if len(rated) == expected and not failures else "incomplete",
              "plan_sha256": digest(plan), "generated": len(generated),
              "normalized": len(normalized), "expected_trajectories": len(METHODS) * expected,
              "matched_cells": len(rated), "expected_cells": expected,
              "judge_decisions": sum(len(c["primary"][style]) for c in rated for style in STYLES),
              "models": {"original": plan["original_generator"], "alternate": plan["alternate_generator"],
                         "fixed_evaluator": plan["fixed_evaluator"]},
              "original": control, "alternate": alternate, "table5_baselines": comparisons, "failures": failures}
    with (root / "cross-model-points.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("baseline", "style", "generator", "wins", "losses", "ties",
                         "decisive_win_rate", "half_tie_win_rate"))
        for row in comparisons:
            for style in STYLES:
                for model in ("original", "alternate"):
                    writer.writerow((row["baseline"], style, model, *row[style][model].values()))
    write_json(root / "cross-model-robustness.json", report)
    return report


def run(root, joint, model, endpoint, workers, ratings_workers, limit, attempts):
    joint_plan, original = _load_joint(joint)
    generator = _generator_profile(endpoint, model, original["model"]["temperature"])
    if generator["profile"]["model"] == original["model"]["model"]:
        raise ValueError("the second generation model must be different")
    plan = {"version": VERSION, "joint": str(joint), "joint_sha256": digest(joint_plan),
            "original_plan_sha256": digest(original), "generator_prompts_sha256": original["prompts_sha256"],
            "original_generator": original["model"], "alternate_generator": generator,
            "alternate_output": "Ollama JSON mode with explicit schemas for the existing output contracts",
            "fixed_evaluator": joint_plan["model"], "normalization_protocol": "same Qwen rewrite and fidelity review",
            "comparison_protocol": "same scenario/seed and executable choices, both styles, both presentation orders"}
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "study-plan.json"
        if path.exists() and _read(path) != plan:
            raise ValueError("cross-model experiment differs from the frozen protocol")
        if not path.exists():
            write_json(path, plan)
        fingerprint = digest(plan)
        scenarios, seeds = original["scenarios"][:limit], original["seeds"]
        generated, normalized, rated, failures = {}, {}, [], []
        with (ThreadPoolExecutor(max_workers=workers) as agents,
              ThreadPoolExecutor(max_workers=ratings_workers) as evaluators):
            active = {}
            for scene in scenarios:
                for seed in seeds:
                    for method in METHODS:
                        future = agents.submit(_generate, root / "generation", fingerprint, generator["profile"],
                                               scene, seed, method)
                        active[future] = ("generation", scene, seed, method)
            normalization_counts = Counter()
            while active:
                completed, _ = wait(active, return_when=FIRST_COMPLETED)
                for task in completed:
                    stage, scene, seed, method = active.pop(task)
                    key = (scene["key"], seed, method)
                    try:
                        result = task.result()
                    except IncompleteCell as error:
                        failures.append({stage: list(key), "reason": str(error)})
                        continue
                    if stage == "generation":
                        generated[key] = result
                        revision = evaluators.submit(_normalization_case, root / "normalized", fingerprint,
                                                     plan["fixed_evaluator"], scene, seed, method,
                                                     result["public_trace"], attempts)
                        active[revision] = ("normalization", scene, seed, method)
                    elif stage == "normalization":
                        normalized[key] = result
                        group = key[:2]
                        normalization_counts[group] += 1
                        if normalization_counts[group] == len(METHODS):
                            inputs = {style: {m: corpus[*group, m]["public_trace"] for m in METHODS}
                                      for style, corpus in zip(STYLES, (generated, normalized), strict=True)}
                            rating = evaluators.submit(_rate_cell, root / "judgments", fingerprint,
                                                       plan["fixed_evaluator"], scene, seed, inputs, None)
                            active[rating] = ("rating", scene, seed, None)
                    else:
                        rated.append(result)
                    if len(generated) + len(normalized) + len(rated) == 1 or (
                        len(generated) + len(normalized) + len(rated)
                    ) % 12 == 0 or not active:
                        print(f"Alternate model: {len(generated)} generated, {len(normalized)} normalized, "
                              f"{len(rated)} cells judged, {len(failures)} failed", flush=True)
        rated.sort(key=lambda row: (row["scenario"], row["seed"]))
        return _summarize(root, joint, plan, generated, normalized, rated, failures, len(scenarios) * len(seeds))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Repeat all matched simulation cells with a second generator")
    parser.add_argument("directory", type=Path)
    parser.add_argument("joint", type=Path)
    parser.add_argument("--model", default="llama3:latest")
    parser.add_argument("--ollama-url", default=OLLAMA_ORIGIN)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=8)
    parser.add_argument("--ratings-workers", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--settings", type=int, choices=range(1, 18), default=17)
    parser.add_argument("--revision-attempts", type=int, choices=range(1, 13), default=6)
    args = parser.parse_args(argv)
    report = run(args.directory.resolve(), args.joint.resolve(), args.model, args.ollama_url,
                 args.workers, args.ratings_workers, args.settings, args.revision_attempts)
    return int(report["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
