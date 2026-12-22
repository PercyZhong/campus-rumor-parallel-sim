"""Read-only GM views and bounded Web configuration helpers."""

import csv
import json
from itertools import product

from .analysis_agent import batch_evidence
from .comparison import completed_gm_conditions, freeze_plan
from .domain import Config
from .paired_experiments import analyze_pairs


def configure_gm(raw, data):
    mode = data.get("game_master", "off")
    calls = data.get("gm_max_calls", 0)
    if type(calls) is not int or not 0 <= calls <= 1000:
        raise ValueError("GM call limit must be an integer between 0 and 1000")
    raw.update(game_master=mode, gm_max_calls=calls,
               gm_max_output_tokens=data.get("gm_max_output_tokens", 2048),
               gm_request_timeout=data.get("gm_request_timeout", 180))
    config = Config.parse(raw)
    for key in ("game_master", "gm_model_id", "gm_base_url", "gm_enable_thinking",
                "gm_max_calls", "gm_max_output_tokens", "gm_request_timeout"):
        raw[key] = getattr(config, key)


def gm_plan(project, data, build_config, api_key):
    seeds = data.get("seeds")
    if (not isinstance(seeds, list) or not 1 <= len(seeds) <= 10
            or any(type(seed) is not int or not 0 <= seed <= 999999 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("provide 1 to 10 distinct integer seeds between 0 and 999999")
    runs = []
    for seed in seeds:
        enabled = build_config(project, {**data, "seed": seed, "game_master": "llm"},
                               api_key=api_key)
        for mode in ("off", "llm"):
            config = dict(enabled)
            if mode == "off":
                config.update(game_master="off", gm_max_calls=0, gm_model_id=None,
                              gm_base_url=None, gm_enable_thinking=None)
            runs.append({"name": f"gm-{mode}-seed{seed}", "config": config})
    return freeze_plan({"comparison_axis": "game_master", "conditions": ["off", "llm"],
                        "seeds": seeds, "runs": runs})


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _decisions(path):
    with (path / "events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["action"] == "model_decision":
                detail = event.get("detail", {})
                yield {"actor": event["actor"], "day": event["day"],
                       "period": detail.get("period", "day"),
                       "action": detail.get("action"),
                       "gm_observation_ids": detail.get("gm_observation_ids", [])}


def read_gm_day(path, day=1, actor=None):
    summary = _json(path / "summary.json")
    if type(day) is not int or not 1 <= day <= summary["complete_steps"]:
        raise ValueError("day outside completed observation window")
    if summary.get("game_master", {}).get("mode", "off") == "off":
        return {"mode": "off", "day": day, "events": [], "decisions": []}
    captured = _json(path / "runner.json")["contract"]["configuration"]["plugins"]["campus"]
    checked = completed_gm_conditions(path, captured, summary)
    records = [json.loads(line) for line in
               (path / "game-master-days.jsonl").read_text(encoding="utf-8").splitlines()]
    events = next(record["events"] for record in records if record["day"] == day)
    events = [event for event in events if actor is None or actor in event["recipients"]]
    visible = {event["id"] for event in events}
    decisions = [decision for decision in _decisions(path)
                 if decision["day"] == day and (actor is None or decision["actor"] == actor)]
    for decision in decisions:
        if not set(decision["gm_observation_ids"]) <= visible:
            raise ValueError("decision references an undelivered GM observation")
        if any(decision["actor"] not in event["recipients"] for event in events
               if event["id"] in decision["gm_observation_ids"]):
            raise ValueError("decision GM recipient mismatch")
    return {"mode": "llm", "day": day, "events": events, "decisions": decisions,
            "verified": checked, "days": summary["complete_steps"]}


def read_gm_comparison(path):
    plan_path = path / "resolved-plan.json"
    plan = _json(plan_path)
    if plan.get("comparison_axis") != "game_master":
        raise ValueError("not a GM comparison")
    evidence = batch_evidence(path, plan_path)
    pairs = []
    for seed, repetition in product(plan["seeds"], range(1, plan.get("repetitions", 1) + 1)):
        paths = {item["config"]["game_master"]: path / item["name"]
                 for item in plan["runs"] if item["config"]["seed"] == seed
                 and item.get("repetition", 1) == repetition}
        if _json(paths["off"] / "initial_state.json") != _json(paths["llm"] / "initial_state.json"):
            raise ValueError("GM comparison initial states differ")
        choices = {mode: {(d["actor"], d["day"], d["period"]): d
                          for d in _decisions(run)} for mode, run in paths.items()}
        if choices["off"].keys() != choices["llm"].keys():
            raise ValueError("GM comparison decision slots differ")
        changed = [{"actor": key[0], "day": key[1], "period": key[2],
                    "off": choices["off"][key]["action"],
                    "llm": choices["llm"][key]["action"]}
                   for key in sorted(choices["off"])
                   if choices["off"][key]["action"] != choices["llm"][key]["action"]]
        days = {}
        for mode, run in paths.items():
            with (run / "daily_metrics.csv").open(encoding="utf-8", newline="") as stream:
                days[mode] = list(csv.DictReader(stream))
        pairs.append({"seed": seed, "repetition": repetition, "compared": len(choices["off"]),
                      "changed": len(changed), "examples": changed[:100], "daily": days,
                      "runs": {mode: run.name for mode, run in paths.items()}})
    metrics = []
    for item in evidence["evidence"]:
        if "相对 off" not in item["label"]:
            continue
        value = item["value"]
        if "mean_difference" in value:
            value = {"mean": value["mean_difference"],
                     "by_seed": {row["seed"]: row["mean_difference"] for row in value["by_seed"]}}
        metrics.append({**item, "value": value})
    if not metrics:
        by_name = {item["name"]: _json(path / item["name"] / "summary.json") for item in plan["runs"]}
        statistics = analyze_pairs({**plan, "reference_condition": "off"}, by_name)
        metrics = [{"label": f"llm 相对 off：{metric['label']}配对差",
                    "value": {"mean": metric["mean_difference"],
                              "by_seed": {row["seed"]: row["mean_difference"] for row in metric["by_seed"]}}}
                   for metric in statistics["comparisons"][0]["metrics"]]
    return {"metadata": evidence["metadata"], "pairs": pairs, "metrics": metrics}
