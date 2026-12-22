"""Explicit GM comparison boundaries, checked before execution and before analysis."""

import copy
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from .domain import Config, policy_components
from .game_master import FRAMEWORK_VERSION, PROMPT_VERSION, SYSTEM, summarize_records
from .gm_grounding import GROUNDING_VERSION
from .llm_roles import digest
from .models import GM_CONTEXT_VERSION, validate_base_url
from .repeat_plan import reference_condition, repetition_count, validate_revision
from .support_reminder import AXIS as REMINDER_AXIS
from .support_reminder import CONDITIONS as REMINDER_CONDITIONS
from .svo_study import AXIS as SVO_AXIS
from .svo_study import CONDITIONS as SVO_CONDITIONS
from .transfer_longitudinal import AXIS as LONGITUDINAL_AXIS
from .transfer_longitudinal import WELCOME_CONDITIONS

VERSION = "gm-comparison-conditions-v1"
GM_FIELDS = ("game_master", "gm_model_id", "gm_base_url", "gm_enable_thinking", "gm_max_calls",
             "gm_max_output_tokens", "gm_request_timeout")
# Output limit and timeout remain identical even in the inactive control arm.
GM_AXIS_DIFFERENCES = frozenset({"game_master", "gm_model_id", "gm_base_url", "gm_enable_thinking", "gm_max_calls"})
AXIS_FIELDS = {"policy": "condition", "bullying_teacher": "bullying_teacher_strategy",
               "family_pressure": "family_pressure_level", "romantic_rejection": "romantic_rejection_probability",
               "school_refusal": "school_refusal_strategy", "peer_pressure": "peer_pressure_level",
               "rumor_spread": "rumor_spread_level", "game_master": "game_master",
               "transfer_integration": "transfer_integration_strategy",
               "intergroup_bias": "intergroup_bias_strategy", "discipline": "discipline_strategy",
               "academic_integrity": "academic_integrity_strategy", REMINDER_AXIS: REMINDER_AXIS,
               LONGITUDINAL_AXIS: "transfer_integration_strategy", SVO_AXIS: SVO_AXIS}


def level(config, axis):
    if axis not in AXIS_FIELDS:
        raise ValueError("invalid comparison axis")
    value = config.get(AXIS_FIELDS[axis], "off" if axis == "game_master" else None)
    if axis == "game_master" and isinstance(value, dict):
        value = value.get("mode")
    return f"{value:.2f}" if axis in {"family_pressure", "romantic_rejection", "peer_pressure", "rumor_spread"} else value


def _canonical(config):
    if set(config) - set(Config.__dataclass_fields__) - {"release", "class_support_enabled"}:
        raise ValueError("unknown comparison configuration keys")
    return {**asdict(Config()), **{k: copy.deepcopy(v) for k, v in config.items()
                                 if k not in {"release", "class_support_enabled"}}}


def gm_conditions(config):
    canonical = _canonical(config)
    result = {key: canonical[key] for key in GM_FIELDS}
    mode = result["game_master"]
    if type(mode) is not str or mode not in {"off", "llm"}:
        raise ValueError("invalid GM comparison mode")
    if (type(result["gm_max_calls"]) is not int or result["gm_max_calls"] < 0
            or type(result["gm_max_output_tokens"]) is not int or not 512 <= result["gm_max_output_tokens"] <= 8192
            or type(result["gm_request_timeout"]) not in (int, float) or not 1 <= result["gm_request_timeout"] <= 600
            or (result["gm_enable_thinking"] is not None and type(result["gm_enable_thinking"]) is not bool)):
        raise ValueError("invalid frozen GM comparison settings")
    if mode == "llm":
        if (canonical["driver"] != "llm" or not isinstance(result["gm_model_id"], str)
                or not result["gm_model_id"].strip() or not isinstance(result["gm_base_url"], str)
                or not result["gm_base_url"].strip()):
            raise ValueError("GM comparison requires frozen model settings and an LLM action driver")
        validate_base_url(result["gm_base_url"])
        if result["gm_max_calls"] < canonical["end"]:
            raise ValueError("GM comparison budget cannot cover every day")
    elif any(result[key] is not None for key in ("gm_model_id", "gm_base_url", "gm_enable_thinking")) or result["gm_max_calls"] != 0:
        raise ValueError("disabled GM cannot carry active GM model settings")
    return result


def effective_configuration(config):
    result = _canonical(config)
    result["policy_components"] = policy_components(Config(**result))
    return result


def _non_gm_conditions(config):
    result = effective_configuration(config)
    for key in GM_AXIS_DIFFERENCES | {"seed"}:
        result.pop(key, None)
    return result


def validate_plan(plan):
    axis = plan.get("comparison_axis", "policy")
    if axis not in AXIS_FIELDS:
        raise ValueError("invalid comparison axis")
    repetitions = repetition_count(plan)
    validate_revision(plan.get("model_revision"))
    conditions, seeds, runs = plan.get("conditions"), plan.get("seeds"), plan.get("runs")
    if (not isinstance(conditions, (list, tuple)) or not conditions
            or any(not isinstance(c, str) for c in conditions) or len(set(conditions)) != len(conditions)
            or not isinstance(seeds, (list, tuple)) or not seeds
            or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds)
            or not isinstance(runs, list) or len(runs) != len(conditions) * len(seeds) * repetitions or len(runs) > 200):
        raise ValueError("invalid batch plan")
    reference_condition(plan)
    if axis == "game_master" and set(conditions) != {"off", "llm"}:
        raise ValueError("GM comparison requires exactly off and llm conditions")
    if axis == REMINDER_AXIS and (set(conditions) != set(REMINDER_CONDITIONS)
                                  or reference_condition(plan) != "none"):
        raise ValueError("support reminder requires all three conditions with none as reference")
    if axis == LONGITUDINAL_AXIS and (set(conditions) != set(WELCOME_CONDITIONS)
                                       or reference_condition(plan) != "orientation"):
        raise ValueError("longitudinal transfer requires orientation as the reference and peer_mentor as the intervention")
    if axis == SVO_AXIS and (set(conditions) != set(SVO_CONDITIONS)
                             or reference_condition(plan) != "direct"):
        raise ValueError("SVO comparison requires direct, dynamic and ablated, with direct as reference")
    seen, names, base, active = set(), set(), None, None
    specialized_drivers = {item["config"].get("specialized_driver", "rule") for item in runs}
    if len(specialized_drivers) != 1:
        raise ValueError("comparisons require identical specialized action drivers")
    non_gm = None
    controlled_base = None
    per_condition = {}
    for item in runs:
        config, name = item["config"], item["name"]
        if axis in {REMINDER_AXIS, SVO_AXIS}:
            Config.parse(config)
        if axis == LONGITUDINAL_AXIS and not Config.parse(config).transfer_longitudinal:
            raise ValueError("longitudinal transfer comparison requires the same stage schedule in both arms")
        if not isinstance(name, str) or not name or name in names or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("batch run names must be distinct relative paths")
        names.add(name)
        repetition = item.get("repetition", 1)
        if type(repetition) is not int or not 1 <= repetition <= repetitions:
            raise ValueError("run repetition is outside the declared range")
        identity = (level(config, axis), config["seed"], repetition)
        if identity in seen:
            raise ValueError("duplicate batch comparison pair")
        seen.add(identity)
        gm = gm_conditions(config)
        if axis == "game_master":
            if config.get("driver", "rule") != "llm":
                raise ValueError("GM comparison must keep the LLM action driver in both arms")
            current = _non_gm_conditions(config)
            if non_gm is not None and non_gm != current:
                raise ValueError("GM comparison changed non-GM conditions")
            non_gm = current
            if gm["game_master"] == "llm":
                if active is not None and active != gm:
                    raise ValueError("GM enabled settings differ across seeds")
                active = gm
        elif base is not None and base != gm:
            raise ValueError("ordinary comparisons require identical GM conditions")
        else:
            base = gm
        exact = effective_configuration(config)
        exact.pop("seed")
        condition = level(config, axis)
        if condition in per_condition and exact != per_condition[condition]:
            raise ValueError("repeated runs require identical configurations within each condition")
        per_condition[condition] = exact
        if axis != "game_master":
            controlled = copy.deepcopy(exact)
            controlled.pop(AXIS_FIELDS[axis])
            if axis == "policy":
                controlled["policy_components"].pop("information_delivery")
                controlled["policy_components"].pop("access")
            if controlled_base is not None and controlled != controlled_base:
                raise ValueError("planned configuration changed conditions outside its declared axis")
            controlled_base = controlled
    if seen != {(condition, seed, repetition) for condition in conditions for seed in seeds
                for repetition in range(1, repetitions + 1)}:
        raise ValueError("batch plan must contain every condition and seed exactly once")
    return {"version": VERSION, "axis": axis,
            "allowed_gm_differences": sorted(GM_AXIS_DIFFERENCES) if axis == "game_master" else [],
            "gm_conditions": active if axis == "game_master" else base,
            "non_gm_conditions": non_gm if axis == "game_master" else None,
            "interpretation": "GM generations may differ; the simulation seed does not fix LLM sampling"}


def freeze_plan(plan):
    # Only execution fields are persisted; do not copy request credentials or UI extras.
    result = {key: copy.deepcopy(plan[key]) for key in (
        "comparison_axis", "conditions", "seeds", "runs", "gm_protocol", "repetitions",
        "reference_condition", "model_revision") if key in plan}
    frozen_runs = []
    for item in result["runs"]:
        raw = item["config"]
        config = {**asdict(Config.parse(raw)), **({"release": raw["release"]} if "release" in raw else {})}
        if config[REMINDER_AXIS] is None:
            config.pop(REMINDER_AXIS)
            config.pop("support_reminder_limit")
        if not config[LONGITUDINAL_AXIS]:
            config.pop(LONGITUDINAL_AXIS)
        if config[SVO_AXIS] is None:
            config.pop(SVO_AXIS)
        if config["svo_setting"] is None:
            config.pop("svo_setting")
        if not config["bullying_value_study"]:
            config.pop("bullying_value_study")
        frozen_runs.append({"name": item["name"], "config": config,
                            **({"repetition": item["repetition"]} if "repetition" in item else {})})
    result["runs"] = frozen_runs
    if any(item["config"]["game_master"] == "llm" for item in result["runs"]):
        protocol = {"framework_version": FRAMEWORK_VERSION, "prompt_version": PROMPT_VERSION,
                    "grounding_version": GROUNDING_VERSION, "system_sha256": digest(SYSTEM),
                    "context_version": GM_CONTEXT_VERSION}
        if "gm_protocol" in result and result["gm_protocol"] != protocol:
            raise ValueError("planned GM protocol differs from the running code")
        result["gm_protocol"] = protocol
    validate_plan(result)
    return result


def longitudinal_transfer_comparison(plan, summaries):
    """Align continuous-run results by the population seed and repetition in the validated plan."""
    pairs = {}
    for run in plan["runs"]:
        config, name = run["config"], run["name"]
        key = (config["seed"], run.get("repetition", 1))
        strategy = config["transfer_integration_strategy"]
        pairs.setdefault(key, {})[strategy] = {
            "run": name, "strategy": strategy, "result": summaries[name][LONGITUDINAL_AXIS]}
    return {"pairs": [{"seed": seed, "repetition": repetition,
                       "arms": [arms[strategy] for strategy in WELCOME_CONDITIONS]}
                      for (seed, repetition), arms in sorted(pairs.items())]}


def completed_gm_conditions(path, config, summary, protocol=None, *, require_manifest=False):
    """Use captured configuration and GM audit, never the current model environment."""
    path = Path(path)
    expected = gm_conditions(config)
    mode = expected["game_master"]
    exported = summary.get("game_master", {"mode": "off", "network_calls": 0})
    if exported.get("mode") != mode:
        raise ValueError("GM summary disagrees with planned configuration")
    gm_path = path / "game-master-days.jsonl"
    records = [json.loads(line) for line in gm_path.read_text(encoding="utf-8").splitlines()] if gm_path.exists() else []
    if mode == "off":
        if records or exported.get("network_calls", 0) != 0:
            raise ValueError("disabled GM has generated records or calls")
        manifest_path = path / "runner.json"
        if require_manifest or manifest_path.exists():
            if not manifest_path.exists():
                raise ValueError("GM control arm requires captured runner configuration")
            captured = json.loads(manifest_path.read_text(encoding="utf-8"))["contract"]["configuration"]["plugins"]["campus"]
            if gm_conditions(captured) != expected or (require_manifest and (
                    captured["seed"] != config["seed"] or _non_gm_conditions(captured) != _non_gm_conditions(config))):
                raise ValueError("GM run manifest disagrees with planned configuration")
        return {"configuration": expected, "protocol": None}
    if not records or not (path / "runner.json").exists():
        raise ValueError("GM comparison requires captured runner configuration and exported GM audit")
    manifest = json.loads((path / "runner.json").read_text(encoding="utf-8"))
    captured = manifest["contract"]["configuration"]["plugins"]["campus"]
    if (captured["seed"] != config["seed"] or gm_conditions(captured) != expected
            or _non_gm_conditions(captured) != _non_gm_conditions(config)):
        raise ValueError("GM run manifest disagrees with planned configuration")
    for record in records:
        if record.get("sha256") != digest({k: v for k, v in record.items() if k != "sha256"}):
            raise ValueError("GM export audit checksum mismatch")
    actual_summary = summarize_records(Config.parse(captured), records, summary["complete_steps"])
    if actual_summary != exported:
        raise ValueError("GM summary disagrees with exported audit")
    profiles = [{k: r["profile"].get(k) for k in ("framework_version", "prompt_version", "grounding_version", "system_sha256")}
                for r in records]
    release = manifest["contract"]["release"]
    actual = {**profiles[0], "context_version": release.get("gm_context_version")}
    if (any(p != profiles[0] for p in profiles) or not actual["context_version"]
            or release.get("game_master_framework") != actual["framework_version"]
            or release.get("game_master_prompt") != actual["prompt_version"]
            or (protocol is not None and protocol != actual)):
        raise ValueError("GM protocol differs between contract, plan and audited requests")
    return {"configuration": expected, "protocol": actual,
            "audit_sha256": hashlib.sha256(gm_path.read_bytes()).hexdigest(), "generated_events": actual_summary["events"]}
