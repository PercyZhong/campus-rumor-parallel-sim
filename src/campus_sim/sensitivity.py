"""One-parameter sensitivity of paired intervention contrasts."""

import argparse
import copy
import json
from pathlib import Path

from .analysis_agent import batch_evidence
from .comparison import effective_configuration, freeze_plan, level
from .domain import MECHANISM_LIMITS, MECHANISM_SCENARIOS, Config, mechanism_parameters
from .llm_roles import digest

VERSION = "mechanism-sensitivity-v1"
LABELS = {"support_stress_relief": "接受辅导支持后的压力减量",
          "rest_stress_relief": "休息后的压力减量",
          "peer_connection_gain": "同伴交流发起方的联结增益系数",
          "discipline_restorative_trust_gain": "接受修复约定后的师生信任增益系数",
          "discipline_warning_trust_loss": "收到书面警告后的师生信任损失比例",
          "integrity_education_effect_scale": "诚信教育课的直接效果倍率",
          "network_profile": "校园关系网络结构"}
REQUIRED_ARMS = {
    "discipline_restorative_trust_gain": {"restorative_plan"},
    "discipline_warning_trust_loss": {"written_warning"},
    "integrity_education_effect_scale": {"integrity_education", "education_practice"},
}
EFFECT_NOTES = {
    "support_stress_relief": "取 0 时，接受辅导支持当下的直接压力减量为零。服务流程及日末恢复照常运行。",
    "rest_stress_relief": "取 0 时，休息当下的直接压力减量为零。休息的其他状态更新照常运行。",
    "peer_connection_gain": "取 0 时，按该系数计算的直接联结增益为零。同伴互动和其他状态更新照常运行。",
    "discipline_restorative_trust_gain": "取 0 时，接受修复约定当下的直接信任增益为零。会谈、约定和随访照常进行。",
    "discipline_warning_trust_loss": "取 0 时，收到书面警告当下的直接信任损失为零。警告仍进入后续行为决策。",
    "integrity_education_effect_scale": "取 0 时，完成诚信教育课对规则清晰度及合规求助熟悉度的直接增益为零。课程出席、微练习及其准备度和求助增益照常运行。",
    "network_profile": "网络对照固定心理初始状态、人设、班级划分和记忆规则，仅改变联系结构。",
}


def _validate_study(plan, parameter):
    axis = plan.get("comparison_axis", "policy")
    if len(plan["conditions"]) < 2 or axis == "game_master":
        raise ValueError("sensitivity requires an intervention or exposure comparison")
    scenario = MECHANISM_SCENARIOS.get(parameter)
    if scenario and (axis != scenario or any(item["config"]["scenario"] != scenario
                                              for item in plan["runs"])):
        raise ValueError(f"sensitivity parameter {parameter} requires the {scenario} scenario and comparison axis")
    if scenario and REQUIRED_ARMS[parameter].isdisjoint(plan["conditions"]):
        arms = ", ".join(sorted(REQUIRED_ARMS[parameter]))
        raise ValueError(f"sensitivity parameter {parameter} requires a relevant comparison arm: {arms}")


def make_plans(plan, parameter, values):
    if parameter not in MECHANISM_LIMITS:
        raise ValueError("unknown sensitivity parameter")
    limit = MECHANISM_LIMITS[parameter]
    if (not isinstance(values, list) or not 2 <= len(values) <= 5
            or any(type(value) not in (int, float) or not 0 <= value <= limit for value in values)
            or len(set(values)) != len(values)):
        raise ValueError(f"choose 2 to 5 distinct finite parameter values in [0,{limit:g}]")
    base = freeze_plan(plan)
    _validate_study(base, parameter)
    if len(base["runs"]) * len(values) > 200:
        raise ValueError("sensitivity study must contain at most 200 runs")
    current = mechanism_parameters(Config.parse(base["runs"][0]["config"]))[parameter]
    if current not in values:
        raise ValueError("include the original parameter value in the sensitivity values")
    plans = []
    for value in values:
        variant = copy.deepcopy(base)
        for item in variant["runs"]:
            parameters = mechanism_parameters(Config.parse(item["config"]))
            item["config"]["mechanism_parameters"] = {**parameters, parameter: value}
        plans.append({"value": value, "plan": freeze_plan(variant)})
    return plans


def _controlled(plan, parameter):
    design = {key: plan.get(key) for key in (
        "comparison_axis", "conditions", "seeds", "repetitions", "reference_condition", "model_revision")}
    design["configurations"] = {}
    values = set()
    for item in plan["runs"]:
        config = effective_configuration(item["config"])
        if parameter == "network_profile":
            from .network import DEFAULTS

            network = {**DEFAULTS, **config.pop("network_config", {})}
            structure = {key: network.pop(key) for key in ("topology", "dorm_size", "club_count", "cross_class_friends")}
            values.add(json.dumps(structure, sort_keys=True))
            config["network_config"] = network
        else:
            parameters = mechanism_parameters(Config(**config))
            values.add(parameters.pop(parameter))
            config["mechanism_parameters"] = parameters
        identity = (level(config, plan.get("comparison_axis", "policy")),
                    config["seed"], item.get("repetition", 1))
        design["configurations"][identity] = config
    if len(values) != 1:
        raise ValueError("each batch must use one common mechanism setting")
    return design, values.pop()


def compare_batches(paths, parameter):
    if parameter not in LABELS or not 2 <= len(paths) <= 5:
        raise ValueError("choose one supported parameter and 2 to 5 completed batches")
    variants, control, versions, initials = [], None, None, {}
    for path in map(Path, paths):
        plan_path = path / "resolved-plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        checked_plan = freeze_plan(plan)
        _validate_study(checked_plan, parameter)
        design, value = _controlled(checked_plan, parameter)
        if control is not None and design != control:
            raise ValueError("sensitivity batches changed another configuration or population seed")
        control = design
        packet = batch_evidence(path, plan_path, include_pairs=True)
        if versions is not None and versions != packet["metadata"]["captured_versions"]:
            raise ValueError("sensitivity code or prompt versions differ")
        versions = packet["metadata"]["captured_versions"]
        if versions is None:
            raise ValueError("sensitivity requires captured code versions")
        hashes, initial_hashes = {}, {}
        for item in plan["runs"]:
            run = path / item["name"]
            initial = json.loads((run / "initial_state.json").read_text(encoding="utf-8"))
            seed = item["config"]["seed"]
            matched_initial = copy.deepcopy(initial)
            if parameter == "network_profile":
                matched_initial.pop("edges", None)
                for actor in matched_initial.get("actors", []):
                    actor.pop("dorm_id", None)
                    actor.pop("club_id", None)
            if seed in initials and initials[seed] != matched_initial:
                raise ValueError("sensitivity initial populations differ")
            initials[seed] = matched_initial
            initial_hashes[item["name"]] = digest(initial)
            hashes[item["name"]] = digest(json.loads((run / "summary.json").read_text(encoding="utf-8")))
        variants.append({"batch": path.name, "value": value, "plan_sha256": digest(plan),
                         "summary_hashes": hashes, "initial_state_hashes": initial_hashes,
                         "statistics": packet["paired_analysis"]})
    if len({variant["value"] for variant in variants}) != len(variants):
        raise ValueError("sensitivity parameter values must differ between batches")
    variants.sort(key=lambda item: item["value"])
    rows = []
    reference = variants[0]["statistics"]["reference_condition"]
    for comparison in variants[0]["statistics"]["comparisons"]:
        contrast_reference = comparison.get("reference_condition", reference)
        for metric in comparison["metrics"]:
            estimates = []
            for variant in variants:
                arm = next(row for row in variant["statistics"]["comparisons"]
                           if row["condition"] == comparison["condition"]
                           and row.get("reference_condition", reference) == contrast_reference)
                result = next(row for row in arm["metrics"] if row["key"] == metric["key"])
                estimates.append({"value": variant["value"], "batch": variant["batch"],
                                  **{key: result[key] for key in ("mean_difference", "confidence_interval",
                                      "n_valid_pairs", "n_valid_seeds", "by_seed")}})
            means = [row["mean_difference"] for row in estimates]
            complete = all(value is not None for value in means)
            signs = {0 if abs(value) <= 1e-12 else 1 if value > 0 else -1
                     for value in means if value is not None}
            rows.append({"condition": comparison["condition"], "reference_condition": contrast_reference,
                         "metric": metric["key"],
                         "label": metric["label"], "estimates": estimates,
                         "direction_consistent": len(signs) == 1 if complete else None,
                         "difference_range": [min(means), max(means)] if complete else None})
    return {"version": VERSION, "parameter": parameter, "label": LABELS[parameter],
            "reference_condition": reference,
            "captured_versions": versions,
            "variants": variants, "metrics": rows,
            "comparison_kind": "network_structure" if parameter == "network_profile" else "mechanism_coefficient",
            "notes": ["每个参数值内部计算相同政策条件的配对差，再比较配对差随参数的变化。",
                      "方向一致仅描述当前参数网格。LLM 与 GM 采样波动需结合种子区间和重复统计解释。",
                      EFFECT_NOTES[parameter]]}


def main(argv=None):
    parser = argparse.ArgumentParser(description="生成机制敏感性计划，或核验已完成批次")
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("plan")
    create.add_argument("plan")
    create.add_argument("--parameter", choices=LABELS, required=True)
    create.add_argument("--values", type=float, nargs="+", required=True)
    create.add_argument("--output", type=Path, required=True)
    compare = sub.add_parser("compare")
    compare.add_argument("batches", nargs="+")
    compare.add_argument("--parameter", choices=LABELS, required=True)
    compare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        variants = make_plans(json.loads(Path(args.plan).read_text(encoding="utf-8")), args.parameter, args.values)
        args.output.mkdir(parents=True, exist_ok=False)
        for number, variant in enumerate(variants, 1):
            (args.output / f"variant-{number:02d}.json").write_text(
                json.dumps(variant["plan"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"plans": len(variants), "parameter": args.parameter, "values": args.values}))
    else:
        report = compare_batches(args.batches, args.parameter)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        print(json.dumps({"report": str(args.output), "variants": len(report["variants"])}))


if __name__ == "__main__":
    main()
