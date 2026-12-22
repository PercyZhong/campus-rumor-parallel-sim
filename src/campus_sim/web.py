"""Loopback-only workbench for synthetic Society0 experiments."""

import csv
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .analysis_agent import batch_evidence, generate_report, run_evidence, save_report
from .comparison import freeze_plan
from .domain import (
    CLASS_SIZE,
    DISCIPLINE_STRATEGIES,
    INTEGRITY_STRATEGIES,
    INTERGROUP_STRATEGIES,
    TRANSFER_STRATEGIES,
    Config,
    model_call_budget,
)
from .event_view import read_events, read_timeline
from .experiment_materials import list_materials, material_path
from .intervention_protocol import describe_protocol, read_protocol
from .live_replay import read_live_replay
from .models import (
    CLAUDE_FABLE,
    DEEPSEEK_FLASH,
    OPENAI_SOL,
    PROVIDERS,
    choices,
    require_key,
    validate,
)
from .naming import run_stem
from .repeat_plan import expand_plan
from .replay import read_replay
from .support_process import read_support_process
from .support_reminder import AXIS as REMINDER_AXIS
from .support_reminder import CONDITIONS as REMINDER_CONDITIONS
from .support_reminder import REMINDER_DAY
from .transfer_longitudinal import AXIS as LONGITUDINAL_AXIS
from .transfer_longitudinal import MIN_DAYS as LONGITUDINAL_MIN_DAYS
from .transfer_longitudinal import WELCOME_CONDITIONS
from .web_gm import configure_gm, gm_plan, read_gm_comparison, read_gm_day
from .web_jobs import ExperimentJobs
from .web_measurements import MeasurementWeb

CONDITIONS = ("baseline", "outreach", "easier_access", "targeted_outreach")
SEEDS = (11, 22, 33)
MAX_STUDENTS = 100
MAX_STAFF = 10
MAX_DAYS = 30
WEB_PERIODS_PER_DAY = 3
MAX_BATCH_SEEDS = 10
RUN_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,190}\Z")
DISPLAY_TIMEZONE = timezone(timedelta(hours=8))


def run_name(condition, seed, when, sequence=1, *, config=None):
    """Use a readable local-minute name, suffixing same-minute collisions."""
    stem = run_stem(condition, seed, config or {})
    base = f"{stem}-{when.astimezone(DISPLAY_TIMEZONE):%Y%m%d%H%M}"
    return base if sequence == 1 else f"{base}-{sequence}"


def save_run_config(root, data, when):
    """Reserve a unique name atomically while saving its exact run config."""
    config_dir = root / "configs"
    config_dir.mkdir(exist_ok=True)
    for sequence in range(1, 1000):
        name = run_name(data["condition"], data["seed"], when, sequence, config=data)
        if (root / name).exists() or (root / f"{name}.status.json").exists():
            continue
        config_path = config_dir / f"{name}.json"
        try:
            with config_path.open("x", encoding="utf-8") as stream:
                json.dump(data, stream, ensure_ascii=False, indent=2)
        except FileExistsError:
            continue
        return name, config_path
    raise ValueError("too many runs started in the same minute")


def list_run_summaries(root):
    """List completed runs newest first, including older names and batch runs."""
    summary_files = list(root.glob("*/summary.json")) + list(
        root.glob("batch-*/*/summary.json"))
    runs = []
    for summary_file in summary_files:
        try:
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
            name = summary_file.parent.relative_to(root).as_posix()
            status_file = root / f"{name}.status.json"
            run_status = (json.loads(status_file.read_text(encoding="utf-8"))
                          if status_file.is_file() else {"status": "complete"})
            started_at = run_status.get("started_at", summary_file.stat().st_mtime)
            summary.pop("support_process", None)
            runs.append({"name": name, **summary,
                         "run_status": run_status["status"], "started_at": started_at})
        except (ValueError, OSError, KeyError):
            continue
    runs.sort(key=lambda item: (item["started_at"], item["name"]), reverse=True)
    return runs


def read_run_detail(run):
    """Read a run even when optional daily metric cells are blank."""
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    days = []
    try:
        with (run / "daily_metrics.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                parsed = {}
                for key, value in row.items():
                    if value in (None, ""):
                        parsed[key] = None
                    else:
                        try:
                            parsed[key] = float(value)
                        except ValueError:
                            parsed[key] = value
                days.append(parsed)
    except (OSError, csv.Error) as error:
        return {"summary": summary, "days": [], "daily_metrics_error": str(error),
                "support_process": read_support_process(run, summary),
                "intervention_protocol": read_protocol(run)}
    return {"summary": summary, "days": days,
            "support_process": read_support_process(run, summary, days),
            "intervention_protocol": read_protocol(run)}


def build_run_config(project, data, api_key=None):
    """Build a bounded, validated experiment from an existing policy template."""
    data = {"periods_per_day": WEB_PERIODS_PER_DAY, **data}
    condition = data.get("condition")
    if condition not in CONDITIONS:
        raise ValueError("invalid condition")
    fields = {
        "n_students": (2, MAX_STUDENTS), "n_staff": (1, MAX_STAFF),
        "days": (1, MAX_DAYS), "seed": (0, 999999),
        "periods_per_day": (1, 3), "capacity": (1, MAX_STAFF * 3),
        "open_every": (1, 7), "outreach_day": (1, MAX_DAYS),
    }
    values = {}
    for key, (minimum, maximum) in fields.items():
        value = data.get(key)
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"{key} must be an integer between {minimum} and {maximum}")
        values[key] = value
    if values["periods_per_day"] not in (1, 3):
        raise ValueError("periods_per_day must be 1 or 3")
    if values["capacity"] > values["n_staff"] * 3:
        raise ValueError("capacity exceeds staff slots")
    barrier = data.get("access_barrier")
    if type(barrier) not in (int, float) or not 0 <= barrier <= 1:
        raise ValueError("access_barrier must be between 0 and 1")
    raw = json.loads((project / "configs" / f"{condition}.json").read_text(encoding="utf-8"))
    if "mechanism_parameters" in data:
        raw["mechanism_parameters"] = data["mechanism_parameters"]
    if LONGITUDINAL_AXIS in data:
        raw[LONGITUDINAL_AXIS] = data[LONGITUDINAL_AXIS]
    raw.update(n_students=values["n_students"], n_staff=values["n_staff"],
               end=values["days"], seed=values["seed"],
               periods_per_day=values["periods_per_day"],
               capacity=values["capacity"], open_every=values["open_every"],
               outreach_day=values["outreach_day"], access_barrier=barrier)
    raw.update(specialized_driver=data.get("specialized_driver", "rule"),
               scenario=data.get("scenario", "support_access"),
               competition_intervention=data.get("competition_intervention", "none"),
               bullying_teacher_strategy=data.get("bullying_teacher_strategy", "none"),
               family_pressure_level=data.get("family_pressure_level", 0.5),
               romantic_rejection_probability=data.get("romantic_rejection_probability", 0.5),
               school_refusal_strategy=data.get("school_refusal_strategy", "none"),
               peer_pressure_level=data.get("peer_pressure_level", 0.5),
               rumor_spread_level=data.get("rumor_spread_level", 0.5),
               transfer_integration_strategy=data.get("transfer_integration_strategy", "orientation"),
               intergroup_bias_strategy=data.get("intergroup_bias_strategy", "same_group_contact"),
               discipline_strategy=data.get("discipline_strategy", "record_only"),
               academic_integrity_strategy=data.get("academic_integrity_strategy", "rules_only"))
    if "class_support_enabled" in data and data["class_support_enabled"] is not True:
        raise ValueError("class support is required for every run")
    components = raw.setdefault("policy_components", {})
    components.setdefault("service", {}).update(capacity=values["capacity"],
                                                  open_every=values["open_every"])
    if "information_delivery" in components:
        components["information_delivery"]["day"] = values["outreach_day"]
    raw["class_size"] = data.get("class_size", 5)
    raw["network_config"] = data.get("network_config", {})
    provider = data.get("provider")
    if provider is not None:
        validate(provider, data.get("model"), data.get("max_model_calls"))
        budget = model_call_budget(values["n_students"], values["n_staff"],
                                   values["days"], values["periods_per_day"], raw["specialized_driver"], raw["scenario"], raw["class_size"])
        if data["max_model_calls"] < budget["normal"]:
            raise ValueError(
                f"max_model_calls must be at least {budget['normal']} including peer dialogues; "
                f"recommended {budget['recommended']} with retry headroom"
            )
        if not api_key:
            require_key(provider)
        raw.update(driver="llm", model_provider=provider, model_id=data["model"],
                   max_model_calls=data["max_model_calls"],
                   model_temperature=data.get("temperature", 0.2))
    elif set(data) & {"model", "max_model_calls", "temperature"}:
        raise ValueError("model settings require provider")
    configure_gm(raw, data)
    parsed = Config.parse(raw)
    if parsed.model_provider == "local":
        raw["model_base_url"] = parsed.model_base_url
        raw["model_enable_thinking"] = parsed.model_enable_thinking
    return raw


def build_batch_plan(project, data, api_key=None):
    base = _build_batch_plan(project, data, api_key=api_key)
    reference = data.get("reference_condition")
    if reference is None and data.get("comparison_axis", "policy") == "policy":
        reference = data.get("reference_policy")
    return expand_plan(base, repetitions=data.get("repetitions", 1), reference=reference,
                       model_revision=data.get("model_revision"))


def _build_batch_plan(project, data, api_key=None):
    """Validate and expand a shared scenario into policy-by-seed runs."""
    axis = data.get("comparison_axis", "policy")
    if axis == "game_master":
        return gm_plan(project, data, build_run_config, api_key)
    if axis == REMINDER_AXIS:
        if data.get("scenario", "support_access") != "support_access":
            raise ValueError("等候提醒分支仅适用于校园支持与求助场景")
        if type(data.get("days")) is not int or data["days"] < REMINDER_DAY:
            raise ValueError("等候提醒分支至少需要 5 个模拟日")
        seeds = data.get("seeds")
        if (not isinstance(seeds, list) or not 1 <= len(seeds) <= MAX_BATCH_SEEDS
                or any(type(seed) is not int or not 0 <= seed <= 999999 for seed in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("请输入 1–10 个不重复的整数种子（0–999999）")
        limit = data.get("support_reminder_limit", 3)
        if type(limit) is not int or not 1 <= limit <= MAX_STUDENTS:
            raise ValueError("提醒名额须为 1–100 的整数")
        runs = []
        for seed in seeds:
            config = build_run_config(project, {**data, "seed": seed}, api_key=api_key)
            for strategy in REMINDER_CONDITIONS:
                runs.append({"name": f"reminder-{strategy}-seed{seed}", "config": {
                    **config, REMINDER_AXIS: strategy, "support_reminder_limit": limit}})
        return {"comparison_axis": axis, "conditions": list(REMINDER_CONDITIONS),
                "seeds": seeds, "runs": runs}
    if axis not in {"policy", "bullying_teacher", "family_pressure",
                   "romantic_rejection", "school_refusal", "peer_pressure",
                   "rumor_spread", "transfer_integration", "intergroup_bias", "discipline", "academic_integrity",
                   LONGITUDINAL_AXIS}:
        raise ValueError("invalid comparison axis")
    if axis == "rumor_spread":
        if data.get("scenario") != "rumor_spread":
            raise ValueError("rumor spread comparison requires rumor_spread scenario")
        levels = data.get("rumor_spread_levels")
        if (not isinstance(levels, list) or not 2 <= len(levels) <= 4
                or any(type(level) not in (int, float) or not 0 <= level <= 1
                       or abs(level * 100 - round(level * 100)) > 1e-8
                       for level in levels)
                or len(set(levels)) != len(levels)):
            raise ValueError("select two to four distinct rumor spread levels")
        seeds = data.get("seeds")
        if (not isinstance(seeds, list) or not 1 <= len(seeds) <= MAX_BATCH_SEEDS
                or any(type(seed) is not int or not 0 <= seed <= 999999 for seed in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("provide 1 to 10 distinct integer seeds between 0 and 999999")
        condition = data.get("condition")
        if condition not in CONDITIONS:
            raise ValueError("invalid condition")
        runs = []
        for level in levels:
            for seed in seeds:
                config = build_run_config(project, {**data, "condition": condition,
                                                    "seed": seed,
                                                    "rumor_spread_level": level}, api_key=api_key)
                runs.append({"name": run_stem(condition, seed, config), "config": config})
        return {"comparison_axis": axis, "conditions": [f"{level:.2f}" for level in levels],
                "seeds": seeds, "runs": runs}
    if axis == "peer_pressure":
        if data.get("scenario") != "peer_pressure":
            raise ValueError("peer pressure comparison requires peer_pressure scenario")
        levels = data.get("peer_pressure_levels")
        if (not isinstance(levels, list) or not 2 <= len(levels) <= 4
                or any(type(level) not in (int, float) or not 0 <= level <= 1
                       or abs(level * 100 - round(level * 100)) > 1e-8
                       for level in levels)
                or len(set(levels)) != len(levels)):
            raise ValueError("select two to four distinct peer pressure levels")
        seeds = data.get("seeds")
        if (not isinstance(seeds, list) or not 1 <= len(seeds) <= MAX_BATCH_SEEDS
                or any(type(seed) is not int or not 0 <= seed <= 999999 for seed in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("provide 1 to 10 distinct integer seeds between 0 and 999999")
        condition = data.get("condition")
        if condition not in CONDITIONS:
            raise ValueError("invalid condition")
        runs = []
        for level in levels:
            for seed in seeds:
                config = build_run_config(project, {**data, "condition": condition,
                                                    "seed": seed,
                                                    "peer_pressure_level": level}, api_key=api_key)
                runs.append({"name": run_stem(condition, seed, config), "config": config})
        return {"comparison_axis": axis, "conditions": [f"{level:.2f}" for level in levels],
                "seeds": seeds, "runs": runs}
    strategy_axes = {"school_refusal": ("none", "teacher_check_in", "teacher_peer_plan"),
                     "transfer_integration": TRANSFER_STRATEGIES, "intergroup_bias": INTERGROUP_STRATEGIES,
                     "discipline": DISCIPLINE_STRATEGIES, "academic_integrity": INTEGRITY_STRATEGIES,
                     LONGITUDINAL_AXIS: WELCOME_CONDITIONS}
    if axis in strategy_axes:
        longitudinal = axis == LONGITUDINAL_AXIS
        scenario = "transfer_integration" if longitudinal else axis
        if data.get("scenario") != scenario:
            raise ValueError(f"{axis} comparison requires the matching scenario")
        if longitudinal and (type(data.get("days")) is not int or data["days"] < LONGITUDINAL_MIN_DAYS):
            raise ValueError("跨阶段融入对照至少需要 28 个模拟日")
        strategies = list(WELCOME_CONDITIONS) if longitudinal else data.get(f"{axis}_strategies")
        allowed = strategy_axes[axis]
        if (not isinstance(strategies, list) or not 2 <= len(strategies) <= 3
                or any(type(strategy) is not str or strategy not in allowed
                       for strategy in strategies)
                or len(set(strategies)) != len(strategies)):
            raise ValueError(f"select two or three distinct {axis} strategies")
        seeds = data.get("seeds")
        if (not isinstance(seeds, list) or not 1 <= len(seeds) <= MAX_BATCH_SEEDS
                or any(type(seed) is not int or not 0 <= seed <= 999999 for seed in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("provide 1 to 10 distinct integer seeds between 0 and 999999")
        condition = data.get("condition")
        if condition not in CONDITIONS:
            raise ValueError("invalid condition")
        runs = []
        for strategy in strategies:
            for seed in seeds:
                config = build_run_config(project, {**data, "condition": condition,
                                                    "seed": seed,
                                                    f"{scenario}_strategy": strategy,
                                                    **({LONGITUDINAL_AXIS: True} if longitudinal else {})}, api_key=api_key)
                runs.append({"name": run_stem(condition, seed, config), "config": config})
        return {"comparison_axis": axis, "conditions": strategies,
                "seeds": seeds, "runs": runs}
    if axis == "romantic_rejection":
        if data.get("scenario") != "romantic_rejection":
            raise ValueError("rejection comparison requires romantic_rejection scenario")
        if data.get("specialized_driver") == "llm":
            raise ValueError("rejection probability comparison is only available for rule recipient responses")
        levels = data.get("romantic_rejection_levels")
        if (not isinstance(levels, list) or not 2 <= len(levels) <= 4
                or any(type(level) not in (int, float) or not 0 <= level <= 1
                       or abs(level * 100 - round(level * 100)) > 1e-8
                       for level in levels)
                or len(set(levels)) != len(levels)):
            raise ValueError("select two to four distinct rejection probabilities")
        seeds = data.get("seeds")
        if (not isinstance(seeds, list) or not 1 <= len(seeds) <= MAX_BATCH_SEEDS
                or any(type(seed) is not int or not 0 <= seed <= 999999 for seed in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("provide 1 to 10 distinct integer seeds between 0 and 999999")
        condition = data.get("condition")
        if condition not in CONDITIONS:
            raise ValueError("invalid condition")
        runs = []
        for level in levels:
            for seed in seeds:
                config = build_run_config(project, {**data, "condition": condition,
                                                    "seed": seed,
                                                    "romantic_rejection_probability": level},
                                          api_key=api_key)
                runs.append({"name": run_stem(condition, seed, config), "config": config})
        return {"comparison_axis": axis, "conditions": [f"{level:.2f}" for level in levels],
                "seeds": seeds, "runs": runs}
    if axis == "family_pressure":
        if data.get("scenario") != "family_economic_pressure":
            raise ValueError("pressure comparison requires family_economic_pressure scenario")
        levels = data.get("family_pressure_levels")
        if (not isinstance(levels, list) or not 2 <= len(levels) <= 4
                or any(type(level) not in (int, float) or not 0 <= level <= 1
                       or abs(level * 100 - round(level * 100)) > 1e-8
                       for level in levels)
                or len(set(levels)) != len(levels)):
            raise ValueError("select two to four distinct pressure levels with 0.01 precision")
        seeds = data.get("seeds")
        if (not isinstance(seeds, list) or not 1 <= len(seeds) <= MAX_BATCH_SEEDS
                or any(type(seed) is not int or not 0 <= seed <= 999999 for seed in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("provide 1 to 10 distinct integer seeds between 0 and 999999")
        condition = data.get("condition")
        if condition not in CONDITIONS:
            raise ValueError("invalid condition")
        runs = []
        for level in levels:
            for seed in seeds:
                config = build_run_config(project, {**data, "condition": condition,
                                                    "seed": seed,
                                                    "family_pressure_level": level},
                                          api_key=api_key)
                runs.append({"name": run_stem(condition, seed, config), "config": config})
        return {"comparison_axis": axis, "conditions": [f"{level:.2f}" for level in levels],
                "seeds": seeds, "runs": runs}
    if axis == "bullying_teacher":
        if data.get("scenario") != "school_bullying":
            raise ValueError("teacher strategy comparison requires school_bullying scenario")
        strategies = data.get("teacher_strategies")
        allowed = {"none", "private_check_in", "classroom_norms", "safety_plan"}
        if (not isinstance(strategies, list) or not 2 <= len(strategies) <= 4
                or any(type(strategy) is not str or strategy not in allowed
                       for strategy in strategies)
                or len(set(strategies)) != len(strategies)):
            raise ValueError("select two to four distinct teacher strategies")
        seeds = data.get("seeds")
        if (not isinstance(seeds, list) or not 1 <= len(seeds) <= MAX_BATCH_SEEDS
                or any(type(seed) is not int or not 0 <= seed <= 999999 for seed in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("provide 1 to 10 distinct integer seeds between 0 and 999999")
        condition = data.get("condition")
        if condition not in CONDITIONS:
            raise ValueError("invalid condition")
        runs = []
        for strategy in strategies:
            for seed in seeds:
                config = build_run_config(project, {**data, "condition": condition,
                                                    "seed": seed,
                                                    "bullying_teacher_strategy": strategy},
                                          api_key=api_key)
                runs.append({"name": run_stem(condition, seed, config), "config": config})
        return {"comparison_axis": axis, "conditions": strategies,
                "seeds": seeds, "runs": runs}
    conditions = data.get("conditions")
    seeds = data.get("seeds")
    if (not isinstance(conditions, list) or not conditions
            or len(conditions) > len(CONDITIONS)
            or any(not isinstance(condition, str) or condition not in CONDITIONS
                   for condition in conditions)
            or len(set(conditions)) != len(conditions)):
        raise ValueError("select one or more distinct policies")
    if (not isinstance(seeds, list) or not 1 <= len(seeds) <= MAX_BATCH_SEEDS
            or any(type(seed) is not int or not 0 <= seed <= 999999 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("provide 1 to 10 distinct integer seeds between 0 and 999999")
    runs = []
    for condition in conditions:
        for seed in seeds:
            config = build_run_config(project, {**data, "condition": condition, "seed": seed},
                                      api_key=api_key)
            runs.append({"name": run_stem(condition, seed, config), "config": config})
    return {"conditions": conditions, "seeds": seeds, "runs": runs}


def read_job_progress(root, name, status, *, batch=False):
    """Report completed simulation days from Society0's atomic runner status."""
    root = Path(root)
    try:
        if batch:
            plan = json.loads((root / "configs" / f"{name}.json").read_text(encoding="utf-8"))
            targets = [(root / name / item["name"], item["config"]["end"])
                       for item in plan["runs"]]
        else:
            config = json.loads((root / "configs" / f"{name}.json").read_text(encoding="utf-8"))
            targets = [(root / name, config["end"])]
    except (OSError, ValueError, KeyError, TypeError):
        targets = []

    completed = 0
    total = 0
    finished_runs = 0
    for path, days in targets:
        if type(days) is not int or days < 1:
            continue
        total += days
        try:
            progress = json.loads((path / "runner-status.json").read_text(encoding="utf-8"))
            step = progress["complete_step"]
        except (OSError, ValueError, KeyError, TypeError):
            step = 0
        if type(step) is not int or step < 0:
            step = 0
        done = min(days, step)
        completed += done
        finished_runs += done == days

    if status == "complete":
        completed = total
        finished_runs = len(targets)
    percent = min(99 if status == "running" else 100,
                  completed * 100 // total) if total else (100 if status == "complete" else 0)
    return {"percent": percent, "completed": completed, "total": total,
            "finished_runs": finished_runs, "run_count": len(targets)}


def valid_record_name(name):
    parts = name.split("/") if isinstance(name, str) else []
    return 1 <= len(parts) <= 2 and all(RUN_NAME.fullmatch(part) for part in parts)


def read_hidden_names(root):
    path = Path(root) / ".hidden-runs.json"
    try:
        names = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return set()
    return {name for name in names if valid_record_name(name)}


def hide_record_names(root, names):
    if not isinstance(names, list):
        raise TypeError("record names must be a list")
    if not 1 <= len(names) <= 1000 or any(not valid_record_name(name) for name in names):
        raise ValueError("invalid record names")
    root = Path(root)
    hidden = read_hidden_names(root) | set(names)
    path = root / ".hidden-runs.json"
    temporary = root / f".hidden-runs-{uuid.uuid4().hex}.tmp"
    try:
        temporary.write_text(json.dumps(sorted(hidden), ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return hidden


PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CampusSimulation</title><style>body{font:16px system-ui;margin:2rem auto;max-width:1050px;padding:0 1rem;background:#f5f7fb;color:#172337}h1{margin-bottom:0}small{color:#526279}.box{background:white;padding:1.2rem;border-radius:12px;margin:1rem 0;box-shadow:0 1px 4px #ccd4e0}button,select,input{font:inherit;padding:.5rem;margin:.25rem}button{background:#1756a9;color:white;border:0;border-radius:6px;cursor:pointer}table{border-collapse:collapse;width:100%}td,th{padding:.5rem;border-bottom:1px solid #dce2eb;text-align:left;vertical-align:top}pre{white-space:pre-wrap;overflow:auto}canvas{max-width:100%}.timeline-actions{line-height:1.5;min-width:220px}.timeline-list{font-size:.85rem;margin:.1rem 0;padding-left:1.3rem;max-height:220px;overflow:auto}.timeline-list li{margin-bottom:.5rem}.timeline-list pre{font-size:.8rem;max-width:390px;margin:.2rem 0;background:#f5f7fb;padding:.3rem;border-radius:4px}</style>
<style>.job-progress{margin:.6rem 0 1rem}.job-progress progress{display:block;width:min(100%,560px);height:1rem;accent-color:#1756a9}.job-progress small{display:block;margin-top:.2rem}.policy-guide{margin:.4rem 0 1rem;padding:.7rem 1rem;background:#f5f7fb;border-radius:8px}.policy-guide ul{margin:.4rem 0 0;padding-left:1.5rem}.policy-guide li{margin:.2rem 0}.timeline-period{margin:.15rem 0}.timeline-period strong{display:inline-block;min-width:3.5em}.action-guide{margin:.6rem 0;color:#526279}.action-guide ul{columns:2;margin:.4rem 0;padding-left:1.5rem}</style>
<h1>CampusSimulation</h1><small>未校准的合成校园情景；不能用于真实学生诊断、个人风险判断或政策效果预测。</small>
<div class="box"><h2>构建校园实验</h2><label>实验场景 <select id="scenario" onchange="renderScenario()"><option value="support_access">校园支持与求助</option><option value="social_competition">社交互动与竞争</option><option value="school_bullying">校园欺凌与教师干预</option><option value="family_economic_pressure">家庭经济压力下的社交决策</option><option value="romantic_rejection">恋爱兴趣与被拒绝</option><option value="school_refusal">拒学的形成过程</option><option value="peer_pressure">同伴压力与从众</option><option value="rumor_spread">流言传播</option><option value="transfer_integration">新生／转专业学生融入</option><option value="intergroup_bias">群体偏见与歧视</option><option value="discipline">校园纪律与违纪处理</option><option value="academic_integrity">作弊困境</option></select></label><label id="competitionInterventionLabel">恶性竞争干预 <select id="competitionIntervention"><option value="none">无干预</option><option value="anti_malicious">合作规范与透明选举</option></select></label><label id="bullyingStrategyLabel">教师干预方式 <select id="bullyingStrategy"><option value="none">仅观察，不干预</option><option value="private_check_in">私下关怀</option><option value="classroom_norms">班级反欺凌规范</option><option value="safety_plan">保护计划</option></select></label><p id="bullyingGuide"><small>每个至少两人的班级设置一名固定的合成受欺凌学生。教师只对当天记录的事件响应；班级规范与保护计划会降低后续三天的事件发生倾向。教师反欺凌响应按所选固定策略运行，LLM 驱动仅作用于已有日常决策。自尊、安全感和归属感均为未校准的模型变量。</small></p><p id="scenarioGuide"><small>社交场景每天记录学生合作、竞争与恶性竞争选择；第 5 天或最后一天进行班级模拟选举。干预降低恶性竞争倾向。社会价值取向、情绪和压力均为未校准的合成模型变量。</small></p><p id="familyGuide"><small>家庭经济压力强度控制合成经济暴露。每天记录学生的主动联结、社交退缩或地位竞争，并展示压力、自尊和社会比较的变化。RSES、INCOM 仅作为研究构念参照，当前没有计算真实问卷分数；场景专属选择由规则生成。</small></p><p id="romanceGuide"><small>每名符合条件的合成学生在一次预定模拟日表达兴趣；对方可接受或拒绝。被拒绝后记录积极／消极情绪、自尊及应对选择，不重复联系或自动建立关系。RS-Q、PANAS 仅是构念参照，没有实施问卷或计算量表分数。专项 LLM 模式由接收方自主回应，实际被拒绝后才进行应对决策；拒绝概率仅对规则专项有效。</small></p><label>政策条件 <select id="condition"><option value="baseline">baseline（基线）</option><option value="outreach">outreach（全体外展）</option><option value="easier_access">easier_access（降低求助门槛）</option><option value="targeted_outreach">targeted_outreach（定向外展）</option></select></label><div class="policy-guide"><strong>政策说明</strong><ul><li><code>baseline</code>：保持基线求助门槛与服务规则，不主动推送支持服务信息。</li><li><code>outreach</code>：在设置的外展投递日向全体学生发送支持服务信息。</li><li><code>easier_access</code>：降低求助门槛，让学生更容易提出求助。</li><li><code>targeted_outreach</code>：在设置的外展投递日向初始低联结组发送支持服务信息。</li></ul></div><label id="familyLevelLabel">家庭经济压力强度 <input id="familyLevel" type="number" min="0" max="1" step="0.05" value="0.5"></label><p id="schoolRefusalGuide"><small>基于前一日可观察的缺课记录，模拟社交焦虑、主动回避及其可能形成的连续缺课。教师每班每天最多向一名此前缺课的学生提供专项关怀；同伴联结邀请可被拒绝。无专项干预时，原有的常规学业关怀仍照常运行。SRAS-R、DASS-21 仅是构念参照；此处不实施问卷，也不作诊断。专项回避与干预由规则生成。</small></p><label id="romanceRateLabel">被拒绝概率 <input id="romanceRate" type="number" min="0" max="1" step="0.05" value="0.5"></label><p id="peerPressureGuide"><small>每名合成学生每天接收一次同班同伴规范信号，可选择跟风跳过自愿学习活动、拒绝或回避。冒险行为不等于正式课程缺课。压力强度为 0 时不会触发从众；负面评价担忧和自尊为模型变量，没有实施 BFNE 或 RSES 问卷。场景专项选择由规则生成。</small></p><p id="rumorGuide"><small>匿名合成流言从每个至少两人的班级中一名学生开始，沿班内同伴连接逐日传播；接触者可转发、澄清或忽略。展示传播范围与目标学生的信任、孤独感、自尊和压力变化。UCLA-8、PSS-10 仅作为研究构念参照，当前没有实施问卷或计算量表分数。</small></p><label id="integrityStrategyLabel" hidden>诚信干预方案 <select id="integrityStrategy"><option value="rules_only">常规规则说明</option><option value="integrity_education">诚信教育</option><option value="education_practice">诚信教育＋合规微练习</option></select></label><p id="integrityGuide" hidden><small>第 1 天测基线，第 3 天安排等时学习活动，第 5、9、13 天评估后续选择。结果同时展示机会作弊率、提交率和合规求助率。模拟仅记录抽象行为类别。</small></p><label id="disciplineStrategyLabel" hidden>纪律处理方案 <select id="disciplineStrategy"><option value="record_only">仅记录</option><option value="restorative_plan">修复性会谈与约定</option><option value="written_warning">私下书面警告</option></select></label><p id="disciplineGuide" hidden><small>每班第 1 天设定一次轻微插话，按种子固定个案。修复性会谈可拒绝，接受后在下次出勤复查约定。书面警告影响后续三次出勤中的行为规则。结果比较再违纪、出勤与学生对本班教师的信任。</small></p><label id="intergroupStrategyLabel" hidden>群际干预方案 <select id="intergroupStrategy"><option value="same_group_contact">常规同组交流</option><option value="cross_group_contact">平等跨组交流</option><option value="cross_group_cooperation">跨组共同任务</option></select></label><p id="intergroupGuide" hidden><small>按种子分成两个虚构活动组，至少 6 名学生。各方案在第 2、4、6、8 天安排相同数量的可拒绝活动。测量另用等价邀请，跟踪同组与跨组接纳、选择性排斥、跨组联结和归属感。</small></p><label id="transferStrategyLabel" hidden>融入方案 <select id="transferStrategy"><option value="orientation">常规迎新</option><option value="peer_mentor">同伴导师配对</option><option value="cross_class_project">跨班小组任务</option></select></label><p id="transferGuide" hidden><small>每个至少两人的班级选一名新生或转专业学生。同一种子复用同一批目标学生。建议运行至少 14 天，观察稳定联结、归属感与课程参与。两种配对方案在第 1、3、5 天提供可拒绝的邀请。</small></p><label id="rumorLevelLabel">流言传播强度 <input id="rumorLevel" type="number" min="0" max="1" step="0.05" value="0.5"></label><label id="peerPressureLevelLabel">同伴压力强度 <input id="peerPressureLevel" type="number" min="0" max="1" step="0.05" value="0.5"></label><label id="schoolRefusalStrategyLabel">拒学场景干预 <select id="schoolRefusalStrategy"><option value="none">无场景专项干预</option><option value="teacher_check_in">教师私下关怀</option><option value="teacher_peer_plan">教师关怀＋同伴联结邀请</option></select></label><label>随机种子 <input id="seed" type="number" min="0" max="999999" value="11"></label><label>学生人数 <input id="nStudents" type="number" min="2" max="100" value="40"></label><label>辅导员人数 <input id="nStaff" type="number" min="1" max="10" value="2"></label><label>运行天数 <input id="days" type="number" min="1" max="30" value="10"></label><label>每日服务名额 <input id="capacity" type="number" min="1" max="30" value="3"></label><label>服务开放间隔（天） <input id="openEvery" type="number" min="1" max="7" value="1"></label><label>基线求助门槛 <input id="barrier" type="number" min="0" max="1" step="0.01" value="0.22"></label><label>外展投递日 <input id="outreachDay" type="number" min="1" max="30" value="5"></label><p><small>上限：学生 100 人、辅导员 10 人、30 天。每日服务名额不能超过辅导员人数的 3 倍。外展投递日仅影响外展条件。</small></p><fieldset id="actionDrivers" class="wb-driver-group">
  <legend>行动驱动</legend>
  <div class="wb-driver-cards">
    <label class="wb-driver-card"><input type="radio" name="actionDriver" value="rule"><span class="wb-driver-icon" aria-hidden="true">≡</span><strong>规则驱动</strong></label>
    <label class="wb-driver-card"><input type="radio" name="actionDriver" value="local" checked><span class="wb-driver-icon" aria-hidden="true"><img src="/assets/brand-qwen.svg" alt="" width="18" height="18"></span><strong id="localDriverTitle">Qwen 3.8 27B</strong></label>
    <label class="wb-driver-card"><input type="radio" name="actionDriver" value="deepseek"><span class="wb-driver-icon" aria-hidden="true"><img src="/assets/brand-deepseek.svg" alt="" width="18" height="18"></span><strong>DeepSeek V4.1 Flash 1017</strong></label>
    <label class="wb-driver-card"><input type="radio" name="actionDriver" value="openai"><span class="wb-driver-icon" aria-hidden="true"><img src="/assets/brand-openai.svg" alt="" width="18" height="18"></span><strong>GPT-6.2 Sol</strong></label>
    <label class="wb-driver-card"><input type="radio" name="actionDriver" value="anthropic"><span class="wb-driver-icon" aria-hidden="true"><img src="/assets/brand-claude.svg" alt="" width="18" height="18"></span><strong>Claude Fable 5.2</strong></label>
  </div>
  <label id="actionCredential" hidden><span id="actionKeyLabel">运行 API 密钥</span><input id="apiKey" type="password" autocomplete="off" spellcheck="false" maxlength="512" aria-describedby="actionKeyHelp"></label>
  <p id="actionKeyHelp" class="wb-driver-help" hidden></p>
</fieldset><label>温度 <input id="temperature" type="number" min="0" max="2" step="0.1" value="0.2"></label><label>每次运行最多调用 <input id="maxCalls" type="number" min="1" value="1500"></label><p><small>LLM 模式同时用于学生行动和教师学业关怀；教师仅能从可观察的连续缺课名单中选择关怀对象及学业支持方式。辅导员的合规跟进和专业咨询信息提供也可由 LLM 选择，名额与队列仍由程序控制。心理委员专项职责仍按规则运行。调用上限须包含教师与辅导员可能产生的调用。</small></p><button onclick="launch()">启动新运行</button><p id="message"></p></div>
<div class="box"><h2>自定义对照实验</h2><p>选择政策并输入随机种子；对照中的每次运行共用上方的学生、辅导员、天数、服务和决策参数。</p><div id="batchPolicies"><label><input type="checkbox" value="baseline" checked>baseline（基线）</label><label><input type="checkbox" value="outreach" checked>outreach（全体外展）</label><label><input type="checkbox" value="easier_access" checked>easier_access（降低求助门槛）</label><label><input type="checkbox" value="targeted_outreach" checked>targeted_outreach（定向外展）</label></div><div id="bullyingBatchOptions" hidden><strong>教师策略对照</strong><p><small>使用上方的政策条件、人数、天数和驱动，按相同随机种子比较教师策略；选择至少两种。</small></p><label><input type="checkbox" value="none" checked>仅观察</label><label><input type="checkbox" value="private_check_in" checked>私下关怀</label><label><input type="checkbox" value="classroom_norms" checked>班级反欺凌规范</label><label><input type="checkbox" value="safety_plan" checked>保护计划</label><button onclick="launchBullyingBatch()">启动教师策略对照</button></div><div id="familyBatchOptions" hidden><strong>家庭经济压力强度对照</strong><p><small>固定政策与其他参数，按相同随机种子比较 2–4 种压力强度（0–1，最多两位小数）。</small></p><label>压力强度列表 <input id="familyBatchLevels" type="text" value="0,0.5,1" placeholder="例如 0,0.5,1"></label><button onclick="launchFamilyBatch()">启动压力强度对照</button></div><div id="integrityBatchOptions" hidden><strong>诚信干预对照</strong><p><small>同一种子固定任务难度、同伴规范信号和可选行为。包含常规规则说明时以其为参考。</small></p><label><input type="checkbox" value="rules_only" checked>常规规则说明</label><label><input type="checkbox" value="integrity_education" checked>诚信教育</label><label><input type="checkbox" value="education_practice" checked>诚信教育＋合规微练习</label><button onclick="launchIntegrityBatch()">启动诚信干预对照</button></div><div id="disciplineBatchOptions" hidden><strong>纪律处理对照</strong><p><small>同一种子固定个案、首次事件与初始信任。包含仅记录时以其为参考。</small></p><label><input type="checkbox" value="record_only" checked>仅记录</label><label><input type="checkbox" value="restorative_plan" checked>修复性会谈与约定</label><label><input type="checkbox" value="written_warning" checked>私下书面警告</label><button onclick="launchDisciplineBatch()">启动纪律处理对照</button></div><div id="intergroupBatchOptions" hidden><strong>群际干预对照</strong><p><small>同一种子固定两组名单、活动机会和测量对象。包含常规同组交流时以其为参考。</small></p><label><input type="checkbox" value="same_group_contact" checked>常规同组交流</label><label><input type="checkbox" value="cross_group_contact" checked>平等跨组交流</label><label><input type="checkbox" value="cross_group_cooperation" checked>跨组共同任务</label><button onclick="launchIntergroupBatch()">启动群际干预对照</button></div><div id="transferBatchOptions" hidden><strong>融入方案对照</strong><p><small>各组使用相同的校园支持政策、人口种子和运行天数。选择至少两种方案，包含常规迎新时以其为参考。</small></p><label><input type="checkbox" value="orientation" checked>常规迎新</label><label><input type="checkbox" value="peer_mentor" checked>同伴导师配对</label><label><input type="checkbox" value="cross_class_project" checked>跨班小组任务</label><button onclick="launchTransferBatch()">启动融入方案对照</button></div><div id="rumorBatchOptions" hidden><strong>流言传播强度对照</strong><p><small>固定政策、人数和运行天数，按相同随机种子比较 2–4 种传播强度（0–1）。</small></p><label>强度列表 <input id="rumorBatchLevels" type="text" value="0,0.5,1" placeholder="例如 0,0.5,1"></label><button onclick="launchRumorBatch()">启动流言强度对照</button></div><div id="peerPressureBatchOptions" hidden><strong>同伴压力强度对照</strong><p><small>固定政策和其他参数，用相同随机种子比较 2–4 种压力强度（0–1，最多两位小数）。</small></p><label>强度列表 <input id="peerPressureBatchLevels" type="text" value="0,0.5,1" placeholder="例如 0,0.5,1"></label><button onclick="launchPeerPressureBatch()">启动同伴压力对照</button></div><div id="schoolRefusalBatchOptions" hidden><strong>拒学干预策略对照</strong><p><small>固定政策、人数、天数和驱动，按相同随机种子比较 2–3 种策略。</small></p><label><input type="checkbox" value="none" checked>无场景专项干预</label><label><input type="checkbox" value="teacher_check_in" checked>教师私下关怀</label><label><input type="checkbox" value="teacher_peer_plan" checked>教师关怀＋同伴联结邀请</label><button onclick="launchSchoolRefusalBatch()">启动拒学干预对照</button></div><div id="romanceBatchOptions" hidden><strong>被拒绝概率对照</strong><p><small>固定政策与其他参数，按相同随机种子比较 2–4 种概率（0–1，最多两位小数）。</small></p><label>概率列表 <input id="romanceBatchRates" type="text" value="0,0.5,1" placeholder="例如 0,0.5,1"></label><button onclick="launchRomanceBatch()">启动拒绝概率对照</button></div><label>随机种子列表 <input id="batchSeeds" type="text" value="11,22,33" placeholder="例如 11,22,33"></label><p><small>可选 1–4 种政策、1–10 个不重复种子，每个人口种子可重复 1–5 次，最多 200 次运行。单次运行的政策和种子输入框不影响此对照。</small></p><button onclick="launchBatch()">启动自定义对照</button><p id="batchMessage"></p></div>
<div class="box"><h2>已有运行</h2><button id="refreshRuns" onclick="refresh(true)">刷新</button><small id="runsRefreshStatus" role="status"></small><button onclick="clearDisplayed()">清空显示</button><small id="hiddenCount"></small><div id="jobs"></div><table><thead><tr><th>实验</th><th>政策</th><th>规模</th><th>操作</th></tr></thead><tbody id="runs"></tbody></table><small>“删除记录”和“清空显示”会永久移除网页显示，无法在页面恢复；实验文件和日志仍保留在本地。</small></div>
<div class="box"><h2>LLM 分析报告</h2><p><small>选择用于解释结果的模型。分析模型独立于实验决策模型；密钥可在此临时输入，也可使用服务启动时的环境变量。</small></p><label>分析提供商 <select id="analysisProvider" onchange="renderAnalysisModels()"></select></label><label>分析模型 <input id="analysisModel" list="analysisSuggestions" placeholder="模型 ID"></label><datalist id="analysisSuggestions"></datalist><label>分析 API 密钥 <input id="analysisKey" type="password" autocomplete="off" spellcheck="false" placeholder="输入后以 •••• 隐藏"></label><p><small>单次分析会调用模型 API 并可能产生费用。密钥只用于本次分析，不写入报告。获取密钥和计费步骤见 README 的“实验分析 Agent”部分。</small></p><fieldset><legend>单次运行分析</legend><label>选择已完成运行 <select id="analysisRun" onchange="selectAnalysis('run')"><option value="">请选择已完成运行</option></select></label><button id="generateRunAnalysis" disabled onclick="launchAnalysis('run',document.getElementById('analysisRun').value)">生成分析报告</button><button id="existingRunAnalysis" disabled onclick="loadExistingAnalysis('run',document.getElementById('analysisRun').value)">查看最近报告</button><div id="runAnalysisReport"></div></fieldset><fieldset><legend>批次对照分析</legend><label>选择已完成批次 <select id="analysisBatch" onchange="selectAnalysis('batch')"><option value="">请选择已完成批次</option></select></label><button id="generateBatchAnalysis" disabled onclick="launchAnalysis('batch',document.getElementById('analysisBatch').value)">生成对照分析报告</button><button id="existingBatchAnalysis" disabled onclick="loadExistingAnalysis('batch',document.getElementById('analysisBatch').value)">查看最近报告</button><div id="batchAnalysisReport"></div></fieldset></div>
<div class="box"><h2>独立批处理结果</h2><p><small>这里列出各批次政策 × 种子的整体汇总，不随下方“选中运行”切换；旧批次保留原来的实验组合。</small></p><div id="batches">暂无结果。</div></div>
<div class="box"><h2>选中运行</h2><div id="detail">请选择一个运行。</div><div style="overflow-x:auto"><canvas id="chart" width="900" height="320" style="max-width:none"></canvas></div></div>
<div class="box"><h2>主体行动轨迹</h2><p>每天按辅导员、教师、学生的编号升序排列；每位主体每天占一行，行动按发生顺序连接。心理委员也是学生，兼有自己的学习生活与班级支持行动。每页 50 行。</p><label>主体 <select id="eventActor" onchange="loadEvents(0)"><option value="">全部主体</option></select></label><label>模拟日 <input id="eventDay" type="number" min="1" max="30" placeholder="全部"></label><label>行动 <select id="eventAction"><option value="">全部</option><option>attend</option><option>course_absence</option><option>rest</option><option>peer</option><option>request</option><option>accept_support</option><option>staff_shift</option><option>model_decision</option><option>outreach_information</option><option>staff_follow_up</option><option value="teacher_review">教师查看出勤</option><option value="academic_check_in">教师学业关怀</option><option value="committee_check_in">心理委员关注同学</option><option value="peer_support_offer">心理委员支持邀请</option><option value="professional_referral_offer">辅导员提供专业咨询信息</option><option value="referral_information">收到专业咨询信息</option><option value="family_pressure_exposure">家庭压力暴露</option><option value="family_social_choice">家庭压力下的社交选择</option><option value="romantic_interest">表达恋爱兴趣</option><option value="romantic_response">回应恋爱兴趣</option><option value="romantic_outcome">恋爱兴趣结果</option><option value="romantic_coping">被拒绝后的应对</option><option value="school_refusal_avoidance">上课主动回避意向</option><option value="school_refusal_intervention">教师拒学场景关怀</option><option value="school_refusal_peer_offer">同伴联结邀请</option><option value="peer_pressure_exposure">同伴压力信号</option><option value="peer_pressure_choice">同伴压力下的选择</option><option value="rumor_exposure">接触流言信号</option><option value="rumor_response">回应流言信号</option></select></label><button onclick="loadEvents(0)">筛选</button><p id="eventStatus">请选择一个运行。</p><table><thead><tr><th>日</th><th>主体</th><th>行动顺序</th><th>状态与详情</th></tr></thead><tbody id="events"></tbody></table><button onclick="previousEvents()">上一页</button><button onclick="nextEvents()">下一页</button></div>
<style>.metric-guide{margin:.8rem 0 1rem;padding:.8rem 1rem;background:#f5f7fb;border-radius:8px}.metric-guide ul{margin:.4rem 0 0;padding-left:1.4rem}.metric-guide li{margin:.3rem 0;line-height:1.5}.analysis-item{padding:.8rem;margin:.6rem 0;border-left:3px solid #1756a9;background:#f5f7fb}.analysis-item p{margin:.4rem 0}.analysis-item small{display:inline-block;overflow-wrap:anywhere}</style>
<link rel="stylesheet" href="/assets/replay.css"><script src="/assets/replay.js"></script>
<script>
const j=async (u,options)=>{const r=await fetch(u,options);if(!r.ok)throw Error(await r.text());return r.json()};
const pct=x=>x==null?'—':(100*x).toFixed(1)+'%';
const ACTION_LABELS={integrity_session:'安排学习活动',integrity_lesson:'参加学习活动',integrity_practice:'完成合规微练习',integrity_choice:'作出评估选择',discipline_enrollment:'纳入课堂行为随访',discipline_incident:'观察到课堂插话',discipline_conduct:'课堂发言行为',discipline_record:'登记课堂事件',discipline_warning:'发出私下书面警告',discipline_meeting:'邀请私下修复会谈',discipline_repair_plan:'回应修复约定',discipline_plan_review:'复查修复约定',intergroup_membership:'分配虚构活动组',intergroup_invitation:'安排双人活动邀请',intergroup_response:'回应双人活动邀请',intergroup_contact:'完成双人交流',intergroup_probe:'配对接纳测量',intergroup_contribution:'回应共同任务分工',intergroup_joint_task:'共同任务结果',transfer_arrival:'新生或转专业学生到校',transfer_orientation:'参加常规迎新',transfer_invitation:'收到融入活动邀请',transfer_response:'回应融入活动邀请',transfer_exchange:'完成融入交流',refusal_teacher_model_decision:'\u62d2\u5b66\u6559\u5e08\u6a21\u578b\u51b3\u7b56',refusal_peer_model_decision:'\u62d2\u5b66\u8054\u7ed3\u9080\u8bf7\u56de\u5e94',refusal_avoid_model_decision:'\u62d2\u5b66\u56de\u907f\u6a21\u578b\u51b3\u7b56',school_refusal_peer_invitation:'\u6536\u5230\u8054\u7ed3\u9080\u8bf7',school_refusal_course_opportunity:'\u5f53\u65e5\u8bfe\u7a0b\u673a\u4f1a',romantic_response_model_decision:'\u604b\u7231\u5174\u8da3\u56de\u5e94\u6a21\u578b\u51b3\u7b56',romantic_coping_model_decision:'\u88ab\u62d2\u7edd\u540e\u5e94\u5bf9\u6a21\u578b\u51b3\u7b56',bullying_model_decision:'欺凌教师专项模型决策',family_model_decision:'家庭经济压力专项模型决策',peer_pressure_model_decision:'同伴压力专项模型决策',rumor_model_decision:'流言专项模型决策',social_model_decision:'社交专项模型决策',attend:'上课',course_absence:'缺课',rest:'休息',peer:'同伴互动',request:'申请支持',accept_support:'接受支持',staff_shift:'辅导员值班',adviser_review:'辅导员服务复核',model_decision:'模型决策',outreach_information:'收到支持服务信息',staff_follow_up:'辅导员跟进',peer_invitation:'同伴邀请',peer_response:'同伴回应',peer_callback:'同伴回访',study_group:'学习小组',intervention_exposure:'受到政策影响',scenario_trigger:'情境触发',school_refusal_avoidance:'上课主动回避意向',school_refusal_intervention:'教师拒学场景关怀',school_refusal_peer_offer:'同伴联结邀请',peer_pressure_exposure:'同伴压力信号',peer_pressure_choice:'同伴压力下的选择',rumor_exposure:'接触流言信号',rumor_response:'回应流言信号'};
const PERIOD_LABELS={day_start:'日初',morning:'上午',afternoon:'下午',evening:'晚上',day:'当天'};
Object.assign(ACTION_LABELS,{teacher_review:'教师查看出勤',academic_check_in:'教师学业关怀',committee_check_in:'心理委员关注同学',peer_support_offer:'心理委员支持邀请',professional_referral_offer:'辅导员提供专业咨询信息',referral_information:'收到专业咨询信息'});
Object.assign(ACTION_LABELS,{social_choice:"社交选择",social_impact:"同伴社交影响",election_vote:"班级选举投票",election_result:"班级选举结果",bullying_incident:"欺凌事件",bullying_teacher_response:"教师反欺凌响应",bullying_support:"收到教师支持",family_pressure_exposure:"家庭压力暴露",family_social_choice:"家庭压力下的社交选择",romantic_interest:"表达恋爱兴趣",romantic_response:"回应恋爱兴趣",romantic_outcome:"恋爱兴趣结果",romantic_coping:"被拒绝后的应对"});
const SOCIAL_STATUS_LABELS={independent:'独立完成',authorized_help:'合规求助后提交',unauthorized_help:'违规求助后提交',not_completed:'未完成',interrupted_turn:'插话',respected_turns:'遵守发言顺序',issued:'已送达',not_met:'未达成',recorded:'已登记',contributed:'参与分工',passed:'未参与分工',incomplete:'未共同完成',observed:'已记录',declined:'已拒绝',offered:'已邀请',completed:'已完成',cooperate:'合作',compete:'竞争',undermine:'恶性竞争',supportive:'正向影响',harmful:'负向影响',cast:'已投票',connect:'主动联结',withdraw:'社交退缩',status_compete:'地位竞争',expressed:'已表达',rejected:'已拒绝',accepted:'已接受',seek_support:'尝试寻求支持',reflect:'自我反思'};
ACTION_LABELS.support_queue_reminder='收到等候提醒';
const actionLabel=code=>ACTION_LABELS[code]||code;
function groupTimelineActions(events){
  const periods=['morning','afternoon','evening'];
  const hasPeriods=events.some(event=>periods.includes(event.detail?.period));
  const groups=new Map();let current=hasPeriods?'day_start':'day';
  for(const event of events){if(periods.includes(event.detail?.period))current=event.detail.period;
    if(!groups.has(current))groups.set(current,[]);groups.get(current).push(event)}
  return (hasPeriods?['day_start',...periods]:['day']).filter(period=>period!=='day_start'||groups.has(period)).map(period=>({label:PERIOD_LABELS[period],events:groups.get(period)||[]}))
}
function initActionFilter(){
  const select=document.getElementById('eventAction');select.replaceChildren(new Option('全部',''));
  const guide=document.createElement('details');guide.className='action-guide';
  const title=document.createElement('summary');title.textContent='行动名称说明';guide.append(title);
  const list=document.createElement('ul');
  for(const [code,label] of Object.entries(ACTION_LABELS)){
    select.add(new Option(label+'（'+code+'）',code));
    const item=document.createElement('li');item.textContent=code+'：'+label;list.append(item)
  }
  guide.append(list);select.closest('label').insertAdjacentElement('afterend',guide)
}
initActionFilter();
let selectedRun=null,eventOffset=0,eventTotal=0,latestData={runs:[],jobs:[],batches:[]},selectionVersion=0;
let selectedLive=false,liveWatch=null,liveAbort=null,initialLiveSelectionDone=false;
function stopLivePolling(){if(liveWatch!==null)clearTimeout(liveWatch);liveWatch=null;if(liveAbort)liveAbort.abort();liveAbort=null;}
window.addEventListener('pagehide',()=>{selectedLive=false;selectionVersion++;stopLivePolling();CampusReplay.stop()});
let hiddenNames;
try{hiddenNames=new Set(JSON.parse(localStorage.getItem('campus-sim-hidden-runs')||'[]'))}catch{hiddenNames=new Set()}
let hiddenSynced=false;
async function persistHidden(names){let result;for(let start=0;start<names.length;start+=100){let response=await fetch('/api/hidden-runs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({names:names.slice(start,start+100)})});result=await response.json();if(!response.ok)throw Error(result.error)}return result}
let providerInfo={};
const MODEL_CLASS_SIZE=__MODEL_CLASS_SIZE__;
const WEB_PERIODS_PER_DAY=__WEB_PERIODS_PER_DAY__;
const ACTION_MODEL_IDS=__ACTION_MODEL_IDS__;
const SPECIALIZED_SCENES=new Set([
  'social_competition','peer_pressure','rumor_spread','family_economic_pressure',
  'school_bullying','romantic_rejection','school_refusal'
]);
let manualCallBudget=false;
const actionDrivers=document.getElementById('actionDrivers');
let credentialOpened=false,keyProvider;
function selectedActionProvider(){
  const value=actionDrivers.querySelector('input:checked').value;
  return value==='rule'?null:value;
}
function selectedActionModel(){
  const provider=selectedActionProvider();
  return provider==='local'?providerInfo.local?.models[0]:ACTION_MODEL_IDS[provider];
}
function selectedSpecializedDriver(){
  return selectedActionProvider()&&SPECIALIZED_SCENES.has(document.getElementById('scenario').value)?'llm':'rule';
}
function calculateModelBudget(){
  const values=['nStudents','nStaff','days'].map(id=>Number(document.getElementById(id).value));
  if(values.some(value=>!Number.isInteger(value)||value<1))return null;
  const [students,staff,days]=values,student=students*days*WEB_PERIODS_PER_DAY,teacher=Math.ceil(students/Number(document.getElementById("networkClassSize")?.value||MODEL_CLASS_SIZE))*(days-1),adviser=staff*(days-1),dialogue=students*days;
  const specialized=selectedSpecializedDriver()==='llm'?(document.getElementById('scenario').value==='school_bullying'?Math.ceil(students/Number(document.getElementById("networkClassSize")?.value||MODEL_CLASS_SIZE))*days:document.getElementById('scenario').value==='romantic_rejection'?2*students:document.getElementById('scenario').value==='school_refusal'?(2*students+Math.ceil(students/Number(document.getElementById("networkClassSize")?.value||MODEL_CLASS_SIZE)))*days:students*days):0;
  const normal=student+teacher+adviser+dialogue+specialized;return {student,teacher,adviser,dialogue,specialized,normal,recommended:normal*2}
}
const callBudgetGuide=document.createElement('p'),callBudgetText=document.createElement('small'),useSuggestedBudget=document.createElement('button');
useSuggestedBudget.textContent='采用建议上限';useSuggestedBudget.type='button';callBudgetGuide.append(callBudgetText,useSuggestedBudget);
document.getElementById('maxCalls').closest('label').insertAdjacentElement('afterend',callBudgetGuide);
function updateModelBudget(){
  const scene=document.getElementById('scenario').value;
  const active=Boolean(selectedActionProvider());
  const romanceLLM=scene==='romantic_rejection'&&selectedSpecializedDriver()==='llm';
  document.getElementById('romanceRate').disabled=romanceLLM;
  if(romanceLLM)document.getElementById('romanceRate').value='0.5';
  document.getElementById('romanceBatchOptions').hidden=scene!=='romantic_rejection'||romanceLLM;
  const budget=calculateModelBudget();callBudgetGuide.hidden=!active;if(!budget)return;
  const input=document.getElementById('maxCalls');input.min=String(budget.normal);
  if(active&&!manualCallBudget)input.value=String(budget.recommended);
  callBudgetText.textContent='每次运行：学生决策 '+budget.student+'，教师最多 '+budget.teacher+'，辅导员最多 '+budget.adviser+'，同伴对话最多 '+budget.dialogue+'，场景专项 '+budget.specialized+'；非重试调用上界 '+budget.normal+'。建议上限 '+budget.recommended+'（预留每次请求最多一次握手重试）。上限不是固定调用量，也不是 Token 数。'+(Number(input.value)<budget.normal?' 当前上限不足，请提高后再启动。':' ')
}
document.getElementById('maxCalls').addEventListener('input',()=>{manualCallBudget=true;updateModelBudget()});
for(const id of ['nStudents','nStaff','days'])document.getElementById(id).addEventListener('input',updateModelBudget);
document.getElementById('scenario').addEventListener('change',updateModelBudget);
actionDrivers.addEventListener('change',()=>{
  credentialOpened=true;
  renderModels();
  updateModelBudget();
});
actionDrivers.addEventListener('click',event=>{
  if(event.target.name==='actionDriver'&&!credentialOpened){
    credentialOpened=true;
    renderModels();
  }
});
useSuggestedBudget.onclick=()=>{manualCallBudget=false;updateModelBudget()};updateModelBudget();
async function initModels(){
  providerInfo=await j('/api/models');
  const select=document.getElementById('analysisProvider');
  for(const [name,info] of Object.entries(providerInfo)){
    select.add(new Option(name+(name==='local'?' · 本地部署':info.configured?' · 环境密钥已配置':' · 可在线输入密钥'),name));
  }
  select.value='local';
  const localName=providerInfo.local.models[0];
  document.getElementById('localDriverTitle').textContent=localName==='qwen3.8-27b'?'Qwen 3.8 27B':localName;
  renderModels();renderAnalysisModels();
}
function renderAnalysisModels(){let provider=document.getElementById('analysisProvider').value,info=providerInfo[provider],list=document.getElementById('analysisSuggestions');list.replaceChildren();if(info){for(let name of info.models)list.append(new Option('',name));document.getElementById('analysisModel').value=provider==='qwen'?'qwen3.5-plus-2026-02-15':info.models[0]}document.getElementById('analysisKey').value=''}
function renderModels(){
  const provider=selectedActionProvider(),key=document.getElementById('apiKey'),info=providerInfo[provider];
  if(keyProvider!==provider){key.value='';keyProvider=provider;}
  const showKey=Boolean(provider)&&credentialOpened;
  document.getElementById('actionCredential').hidden=!showKey;
  const help=document.getElementById('actionKeyHelp');
  help.hidden=!showKey;
  if(showKey){
    const title=actionDrivers.querySelector('input:checked').closest('label').querySelector('strong').textContent;
    document.getElementById('actionKeyLabel').textContent=title+' API 密钥';
    help.textContent=provider==='local'?'可留空以使用服务端的本地密钥。此密钥也用于本次实验的本地 GM。':
      '可留空以使用服务端的 '+(info?.key_env||'对应提供商')+'。启用 GM 时，它仍使用服务端本地模型的密钥。';
  }
  const temperature=document.getElementById('temperature');
  temperature.disabled=provider!=='local';
  temperature.closest('label').hidden=temperature.disabled;
  document.getElementById('maxCalls').disabled=!provider;
  const settings=document.getElementById('actionCallSettings');
  if(settings)settings.hidden=!provider;
}
function modelOptions(){
  const provider=selectedActionProvider();
  if(!provider)return {};
  const model=selectedActionModel();
  if(!model)throw Error('模型配置尚未读取，请稍候再试。');
  const key=document.getElementById('apiKey').value.trim(),limit=Number(document.getElementById('maxCalls').value),budget=calculateModelBudget();
  if(!budget||!Number.isInteger(limit)||limit<budget.normal)throw Error('调用上限不足或无效，请点击“采用建议上限”后启动');
  const temperature=document.getElementById('temperature');
  return {provider,model,max_model_calls:limit,
    ...(temperature.disabled?{}:{temperature:Number(temperature.value)}),...(key?{api_key:key}:{})};
}
function renderScenario(){let scenario=document.getElementById("scenario").value,social=scenario==="social_competition",bullying=scenario==="school_bullying",family=scenario==="family_economic_pressure",romance=scenario==="romantic_rejection",refusal=scenario==="school_refusal",pressure=scenario==="peer_pressure",rumor=scenario==="rumor_spread";
const transfer=scenario==="transfer_integration",intergroup=scenario==="intergroup_bias";
const discipline=scenario==="discipline",integrity=scenario==="academic_integrity";
const days=document.getElementById("days"),longerRun=transfer||intergroup||discipline||integrity;
for(const id of ["integrityStrategyLabel","integrityGuide","integrityBatchOptions"]){
  document.getElementById(id).hidden=!integrity;
}
if(!integrity)document.getElementById("integrityStrategy").value="rules_only";
for(const id of ["disciplineStrategyLabel","disciplineGuide","disciplineBatchOptions"]){
  document.getElementById(id).hidden=!discipline;
}
if(!discipline)document.getElementById("disciplineStrategy").value="record_only";
for(const id of ["intergroupStrategyLabel","intergroupGuide","intergroupBatchOptions"]){
  document.getElementById(id).hidden=!intergroup;
}
if(!intergroup)document.getElementById("intergroupStrategy").value="same_group_contact";
for(const id of ["transferStrategyLabel","transferGuide","transferBatchOptions"]){document.getElementById(id).hidden=!transfer}
if(longerRun&&days.value==="10"&&!days.dataset.edited){days.value="14";days.dataset.transferDefault="yes";days.dispatchEvent(new Event("input"))}
if(!longerRun){
  if(days.dataset.transferDefault&&days.value==="14"&&!days.dataset.edited){days.value="10";days.dispatchEvent(new Event("input"))}
  delete days.dataset.transferDefault;
}
if(!transfer)document.getElementById("transferStrategy").value="orientation";
document.getElementById("competitionInterventionLabel").hidden=!social;document.getElementById("scenarioGuide").hidden=!social;document.getElementById("bullyingStrategyLabel").hidden=!bullying;document.getElementById("bullyingGuide").hidden=!bullying;document.getElementById("bullyingBatchOptions").hidden=!bullying;document.getElementById("familyLevelLabel").hidden=!family;document.getElementById("familyGuide").hidden=!family;document.getElementById("familyBatchOptions").hidden=!family;document.getElementById("romanceRateLabel").hidden=!romance;document.getElementById("romanceGuide").hidden=!romance;document.getElementById("romanceBatchOptions").hidden=!romance;document.getElementById("schoolRefusalStrategyLabel").hidden=!refusal;document.getElementById("schoolRefusalGuide").hidden=!refusal;document.getElementById("schoolRefusalBatchOptions").hidden=!refusal;document.getElementById("peerPressureGuide").hidden=!pressure;document.getElementById("peerPressureLevelLabel").hidden=!pressure;document.getElementById("peerPressureBatchOptions").hidden=!pressure;document.getElementById("rumorGuide").hidden=!rumor;document.getElementById("rumorLevelLabel").hidden=!rumor;document.getElementById("rumorBatchOptions").hidden=!rumor;if(!social)document.getElementById("competitionIntervention").value="none";if(!bullying)document.getElementById("bullyingStrategy").value="none";if(!family)document.getElementById("familyLevel").value="0.5";if(!romance)document.getElementById("romanceRate").value="0.5";if(!refusal)document.getElementById("schoolRefusalStrategy").value="none";if(!pressure)document.getElementById("peerPressureLevel").value="0.5";if(!rumor)document.getElementById("rumorLevel").value="0.5"}document.getElementById("days").addEventListener("change",event=>{event.target.dataset.edited="yes"});
renderScenario();
function sharedOptions(){let number=id=>Number(document.getElementById(id).value);return {scenario:document.getElementById("scenario").value,competition_intervention:document.getElementById("competitionIntervention").value,bullying_teacher_strategy:document.getElementById("bullyingStrategy").value,family_pressure_level:number("familyLevel"),romantic_rejection_probability:document.getElementById("romanceRate").disabled?0.5:number("romanceRate"),school_refusal_strategy:document.getElementById("schoolRefusalStrategy").value,peer_pressure_level:number("peerPressureLevel"),rumor_spread_level:number("rumorLevel"),transfer_integration_strategy:document.getElementById("transferStrategy").value,intergroup_bias_strategy:document.getElementById("intergroupStrategy").value,discipline_strategy:document.getElementById("disciplineStrategy").value,academic_integrity_strategy:document.getElementById("integrityStrategy").value,n_students:number('nStudents'),n_staff:number('nStaff'),days:number('days'),capacity:number('capacity'),open_every:number('openEvery'),access_barrier:number('barrier'),outreach_day:number('outreachDay'),specialized_driver:selectedSpecializedDriver(),...modelOptions()}}
let batchCount=document.createElement('p');document.getElementById('batchPolicies').append(batchCount);
function updateBatchCount(){let policies=document.querySelectorAll('#batchPolicies input:checked').length,seeds=document.getElementById('batchSeeds').value.split(/[,，]/).map(x=>x.trim()).filter(Boolean).length;batchCount.textContent='当前组合：'+policies+' 政策 × '+seeds+' 种子 = '+policies*seeds+' 次运行'}
for(let box of document.querySelectorAll('#batchPolicies input'))box.addEventListener('change',updateBatchCount);
document.getElementById('batchSeeds').addEventListener('input',updateBatchCount);updateBatchCount();
function appendProgress(parent,item){let value=item.progress||{percent:0,completed:0,total:0},wrap=document.createElement('div'),bar=document.createElement('progress'),label=document.createElement('small');wrap.className='job-progress';bar.max=100;bar.value=value.percent;let detail=value.total?(item.seeds?` · 已完成 ${value.finished_runs}/${value.run_count} 次运行，${value.completed}/${value.total} 模拟天`:` · 已完成 ${value.completed}/${value.total} 模拟天`):' · 等待进度数据';if(item.status==='running'&&value.total&&value.completed===value.total)detail+=' · 结果整理中';label.textContent=value.percent+'%'+detail;wrap.append(bar,label);parent.append(wrap)}
function appendCancelControl(parent,item){
  if(item.status==='cancelling'){parent.append(document.createTextNode(' · 正在终止实验…'));return}
  if(item.status==='export_pending'){
    parent.append(document.createTextNode(item.name.startsWith('batch-')
      ? ' · 模拟日已提交，批次汇总尚未就绪。' : ' · 确认旧进程已退出后，可在 Linux 补导出结果。'));
    return;
  }
  if(item.status!=='running')return;
  if(!item.can_cancel){let note=document.createElement('small');note.textContent=' · 此任务由先前服务启动，请在 Linux 终端核对实验进程 PID 后停止。';parent.append(note);return}
  let button=document.createElement('button');button.textContent=item.name.startsWith('batch-')?'终止整个批处理':'终止实验';
  button.onclick=async()=>{
    button.disabled=true;
    try{let response=await fetch('/api/experiments/cancel',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:item.name})});let result=await response.json();if(!response.ok)throw Error(result.error);button.textContent='正在终止…';await refresh()}
    catch(error){button.disabled=false;let message=document.createElement('p');message.textContent='无法终止 '+error.message;parent.append(message)}
  };
  parent.append(button);
}
function appendJobError(parent,item){
  if(typeof item.error!=='string'||!item.error.trim())return;
  const box=document.createElement('details'),title=document.createElement('summary'),log=document.createElement('pre'),last=item.error.trim().split('\\n').at(-1);
  title.textContent=item.error.includes('model call limit reached')?'调用次数已达到上限：请采用建议上限后新建实验（展开错误详情）':'失败原因：'+last+'（展开详情）';
  log.textContent=item.error;box.append(title,log);parent.append(box)
}
let analysisWatch={run:null,batch:null};
let analysisSelection={run:'',batch:''},analysisVersion={run:0,batch:0};
function selectAnalysis(kind){
  const control=document.getElementById(kind==='run'?'analysisRun':'analysisBatch');
  analysisSelection[kind]=control.value;analysisVersion[kind]++;
  if(analysisWatch[kind])clearTimeout(analysisWatch[kind]);
  analysisTarget(kind).replaceChildren();
  const suffix=kind==='run'?'RunAnalysis':'BatchAnalysis';
  for(const prefix of ['generate','existing'])document.getElementById(prefix+suffix).disabled=!control.value;
  if(control.value)loadExistingAnalysis(kind,control.value);
}
function renderAnalysisChoices(){
  const choices={run:latestData.runs.filter(item=>!hiddenNames.has(item.name)&&(!item.run_status||item.run_status==='complete')),
    batch:latestData.batches.filter(item=>!hiddenNames.has(item.name)&&item.status==='complete'&&item.by_condition)};
  for(const kind of ['run','batch']){
    const control=document.getElementById(kind==='run'?'analysisRun':'analysisBatch');
    const names=choices[kind].map(item=>item.name);
    const previous=control.value;
    if(JSON.stringify(names)===control.dataset.names)continue;
    control.dataset.names=JSON.stringify(names);
    control.replaceChildren(new Option(names.length?'请选择已完成'+(kind==='run'?'运行':'批次'):'暂无已完成'+(kind==='run'?'运行':'批次'),''));
    for(const name of names)control.add(new Option(name,name));
    control.value=names.includes(previous)?previous:'';
    if(previous!==control.value)selectAnalysis(kind);
  }
}
function analysisTarget(kind){return document.getElementById(kind==='run'?'runAnalysisReport':'batchAnalysisReport')}
function renderAnalysis(kind,data){let host=analysisTarget(kind);host.replaceChildren();if(data.status==='running'){host.textContent='分析 Agent 正在读取证据并生成报告…';return}if(data.status==='failed'){host.textContent='分析失败：'+data.error;return}
  let report=data.result,title=document.createElement('h3');title.textContent='分析报告 · '+report.scope.name;host.append(title);
  let info=document.createElement('small');info.textContent='模型：'+report.analysis_model.provider+' / '+report.analysis_model.model+' · 提示词：'+report.prompt_version+' · 文件：'+data.report;host.append(info);
  let byId=new Map(report.evidence.map(item=>[item.id,item]));
  for(let [label,entries] of [['主要发现',report.findings],['校园启示与待验证建议',report.recommendations]]){let heading=document.createElement('h4');heading.textContent=label;host.append(heading);for(let entry of entries){let block=document.createElement('div');block.className='analysis-item';let name=document.createElement('strong');name.textContent=(entry.title||entry.action||'分析')+(entry.status==='hypothesis'?'（假设）':'');block.append(name);for(let key of (entry.title?['interpretation']:['rationale','verification'])){let p=document.createElement('p');p.textContent=entry[key];block.append(p)}for(let id of entry.evidence_ids){let item=byId.get(id);if(!item)continue;let p=document.createElement('small');p.textContent=id+' '+item.label+'：'+JSON.stringify(item.value)+'（'+item.source+'）';block.append(p,document.createElement('br'))}if(entry.review_notes.length){let p=document.createElement('small');p.textContent='复核：'+entry.review_notes.join('；');block.append(p)}host.append(block)}}
  let limits=document.createElement('h4');limits.textContent='局限';host.append(limits);for(let value of report.limitations){let p=document.createElement('p');p.textContent=value;host.append(p)}let audit=document.createElement('small');audit.textContent=report.audit_note;host.append(audit)
}
async function pollAnalysis(kind,name,version=analysisVersion[kind]){
  try{
    const data=await j('/api/analysis/'+kind+'/'+name);
    if(analysisSelection[kind]!==name||analysisVersion[kind]!==version)return;
    renderAnalysis(kind,data);
    if(data.status==='running')analysisWatch[kind]=setTimeout(()=>pollAnalysis(kind,name,version),2500);
  }catch(error){if(analysisSelection[kind]===name&&analysisVersion[kind]===version)analysisTarget(kind).textContent=error.message}
}
async function loadExistingAnalysis(kind,name){
  if(!name)return;
  const version=++analysisVersion[kind];
  if(analysisWatch[kind])clearTimeout(analysisWatch[kind]);
  analysisTarget(kind).textContent='正在读取报告…';
  try{
    const response=await fetch('/api/analysis/'+kind+'/'+name);
    if(analysisSelection[kind]!==name||analysisVersion[kind]!==version)return;
    if(response.status===404){analysisTarget(kind).textContent='尚无分析报告，可点击生成。';return}
    if(!response.ok)throw Error('读取报告失败');
    const data=await response.json();
    if(analysisSelection[kind]!==name||analysisVersion[kind]!==version)return;
    renderAnalysis(kind,data);
    if(data.status==='running')analysisWatch[kind]=setTimeout(()=>pollAnalysis(kind,name,version),2500);
  }catch(error){if(analysisSelection[kind]===name&&analysisVersion[kind]===version)analysisTarget(kind).textContent=error.message}
}
async function launchAnalysis(kind,name){
  if(!name||analysisSelection[kind]!==name)return;
  const version=++analysisVersion[kind],host=analysisTarget(kind);
  if(analysisWatch[kind])clearTimeout(analysisWatch[kind]);
  const data={kind,name,provider:document.getElementById('analysisProvider').value,model:document.getElementById('analysisModel').value,api_key:document.getElementById('analysisKey').value.trim()};
  host.textContent='正在提交分析任务…';
  try{
    const response=await fetch('/api/analysis',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}),result=await response.json();
    if(analysisSelection[kind]!==name||analysisVersion[kind]!==version)return;
    if(!response.ok)throw Error(result.error);
    document.getElementById('analysisKey').value='';
    host.textContent='分析已启动…';pollAnalysis(kind,name,version);
  }catch(error){if(analysisSelection[kind]===name&&analysisVersion[kind]===version)host.textContent='无法启动分析：'+error.message}
}
function jobStatus(status){
  return ({running:'运行中',cancelling:'正在终止',cancelled:'已终止',failed:'运行失败',
    complete:'已完成',completed:'已完成',interrupted:'已中断',export_pending:'模拟结束，待导出',untracked:'状态待核对'})[status] || status;
}
function recordsChanged(host, records){
  const fingerprint=JSON.stringify(records);
  if(host.dataset.records===fingerprint)return false;
  host.dataset.records=fingerprint;host.replaceChildren();return true;
}
function renderRuns(){
  renderAnalysisChoices();
  const data=latestData, body=document.getElementById('runs');
  const visibleRuns=data.runs.filter(x=>!hiddenNames.has(x.name));
  if(recordsChanged(body,visibleRuns)){
    for(const x of visibleRuns){
      const row=document.createElement('tr'), open=document.createElement('button'), hide=document.createElement('button');
      open.className='wb-run-link';open.textContent=x.name;open.onclick=()=>show(x.name);
      hide.textContent='隐藏';hide.setAttribute('aria-label','隐藏实验 '+x.name);hide.onclick=()=>hideRun(x.name);
      row.insertCell().append(open);row.insertCell().textContent=x.condition;
      row.insertCell().textContent=x.n_students+' 人 · '+x.complete_steps+' 天';
      row.insertCell().append(hide);body.append(row);
    }
    if(!body.children.length){const row=body.insertRow(),cell=row.insertCell();cell.colSpan=4;cell.className='wb-empty';cell.textContent='暂无运行记录';}
  }
  const listedRuns=new Set(data.runs.map(x=>x.name));
  const jobs=document.getElementById('jobs');
  const visibleJobs=data.jobs.filter(x=>!hiddenNames.has(x.name)&&!(x.status==='complete'&&listedRuns.has(x.name)));
  const reviewableJobs=['running','failed','cancelled','cancelling','interrupted','export_pending','untracked'];
  if(recordsChanged(jobs,visibleJobs))for(const x of visibleJobs){let title=document.createElement('div');title.className='wb-job-title';title.textContent=x.name+' · '+jobStatus(x.status);jobs.append(title);if(reviewableJobs.includes(x.status)){const view=document.createElement('button');view.textContent=x.status==='running'?'查看实时演变':'查看已提交日';view.onclick=()=>showLive(x.name);title.append(view)}appendCancelControl(title,x);appendJobError(jobs,x);if(reviewableJobs.includes(x.status))appendProgress(jobs,x)}
  const batches=document.getElementById('batches');
  const visibleBatches=data.batches.filter(x=>!hiddenNames.has(x.name));
  const openAggregates=new Set([...batches.querySelectorAll('.wb-aggregate[open]')].map(panel=>panel.parentElement.dataset.batch));
  if(recordsChanged(batches,visibleBatches)){
    for(const run of visibleBatches){
      const card=document.createElement('article'), heading=document.createElement('h3'), meta=document.createElement('p');
      card.className='wb-batch-record';card.dataset.batch=run.name;heading.textContent=run.name;
      const conditions=run.by_condition?Object.keys(run.by_condition):(run.conditions||[]);
      const seeds=run.seeds?.length??run.by_condition?.[conditions[0]]?.requested_rate?.n_seeds;
      const axis={bullying_teacher:'教师干预',family_pressure:'家庭压力强度',
        romantic_rejection:'拒绝概率',school_refusal:'拒学干预',peer_pressure:'同伴压力强度',
        rumor_spread:'流言强度',transfer_integration:'融入方案',transfer_longitudinal:'迎新方案',intergroup_bias:'群际干预方案',discipline:'纪律处理',academic_integrity:'诚信干预',game_master:'情境机制',support_reminder:'等候提醒'};
      meta.textContent=jobStatus(run.status)+(seeds?' · '+conditions.length+' 个'+(axis[run.comparison_axis]||'政策')+'条件 × '+seeds+' 个种子 × '+(run.repetitions||1)+' 次重复':'');
      card.append(heading,meta);
      const controls=document.createElement('div');controls.className='wb-record-actions';
      appendCancelControl(controls,run);
      const hide=document.createElement('button');hide.textContent='隐藏';hide.onclick=()=>hideRun(run.name);
      if(run.status==='complete'&&run.by_condition)controls.append(CampusWorkspace.batchReport(run.name));
      controls.append(hide);card.append(controls);
      if(run.status!=='complete'){appendJobError(card,run);appendProgress(card,run);}
      const content=document.createElement('div');content.dataset.batchDetails=run.name;card.append(content);
      if(run.status==='complete'&&run.comparison_axis==='support_reminder')CampusSupportReminder.attach(content,run.name);
      if(run.status==='complete'&&run.comparison_axis==='transfer_longitudinal')CampusTransferLongitudinal.attach(content,run.name);
      if(run.by_condition && run.comparison_axis!=='game_master'){
        const legacy=document.createElement('details'), label=document.createElement('summary');legacy.className='wb-aggregate';legacy.open=openAggregates.has(run.name);
        label.textContent='各条件的原始汇总';legacy.append(label);
        const rows=Object.entries(run.by_condition);
        const keys=[...new Set(rows.flatMap(([,metrics])=>Object.keys(metrics)))].filter(key=>rows.some(([,metrics])=>Number.isFinite(metrics[key]?.mean)));
        const names={requested_rate:'求助率',supported_rate:'获得支持率',low_connection_7d_rate:'持续低联结率',
          completed_wait_mean_days:'平均等待天数',self_esteem_mean_change:'自尊变化',safety_mean_change:'安全感变化',
          belonging_mean_change:'归属感变化',cooperation_rate:'合作率',absence_rate:'缺课率',unique_reach_rate:'流言触达率'};
        const table=document.createElement('table'), header=table.createTHead().insertRow(), body=table.createTBody();
        for(const title of ['指标',...rows.map(([condition])=>condition)]){
          const th=document.createElement('th');th.textContent=title;header.append(th);
        }
        for(const key of keys){
          const row=body.insertRow(), label=document.createElement('th');label.scope='row';label.textContent=names[key]||key;row.append(label);
          for(const [,metrics] of rows){
            const value=metrics[key]?.mean;
            row.insertCell().textContent=Number.isFinite(value)?(key.endsWith('_rate')?pct(value):value.toFixed(3)):'—';
          }
        }
        legacy.append(table);card.append(legacy);
      }
      batches.append(card);
    }
    if(!visibleBatches.length)batches.textContent='暂无对照实验。';
  }
  let hiddenCount=data.hidden_count??hiddenNames.size;
  document.getElementById('hiddenCount').textContent=hiddenCount?'已删除 '+hiddenCount+' 条显示记录':''
}
function clearFinishedLaunchMessages(){for(let [elementId,key,items] of [['message','pendingRun',latestData.jobs],['batchMessage','pendingBatch',latestData.batches]]){let message=document.getElementById(elementId),pending=message.dataset[key];if(pending&&(items.some(x=>x.name===pending&&x.status!=='running')||(key==='pendingRun'&&latestData.runs.some(x=>x.name===pending)))){message.textContent='';delete message.dataset[key]}}}
async function refresh(manual=false){
  const button=document.getElementById('refreshRuns'),feedback=document.getElementById('runsRefreshStatus');
  if(manual){button.disabled=true;feedback.textContent='正在刷新…'}
  try{
    if(!hiddenSynced&&hiddenNames.size){
      await persistHidden([...hiddenNames]);localStorage.removeItem('campus-sim-hidden-runs');hiddenNames.clear();
    }
    hiddenSynced=true;
    latestData=await j('/api/runs',{cache:'no-store',signal:AbortSignal.timeout(8000)});
    if(selectedRun&&![...latestData.runs,...latestData.jobs].some(x=>x.name===selectedRun))resetSelected();
    renderRuns();clearFinishedLaunchMessages();
    if(!initialLiveSelectionDone){
      initialLiveSelectionDone=true;const running=latestData.jobs.find(x=>x.status==='running');
      if(running&&!selectedRun&&selectionVersion===0)showLive(running.name);
    }
    if(manual)feedback.textContent='已刷新 · '+new Date().toLocaleTimeString('zh-CN',{hour12:false});
  }catch(error){
    if(manual)feedback.textContent=error.name==='TimeoutError'?'刷新超时，请重试。':'刷新失败 · '+error.message;
    else if(!button.disabled)feedback.textContent='暂时无法更新运行列表，可手动刷新。';
  }finally{if(manual)button.disabled=false}
}
function resetSelected(){
  stopLivePolling();selectedLive=false;
  selectionVersion++;CampusReplay.stop();document.getElementById('chart').parentElement.hidden=false;
  selectedRun=null;eventOffset=0;eventTotal=0;
  document.getElementById('detail').replaceChildren(CampusWorkspace.chooseRunLink());
  document.getElementById('events').replaceChildren();document.getElementById('eventStatus').textContent='请选择一个运行。';
  let canvas=document.getElementById('chart');canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height)
}
async function hideRun(name){
  try{await persistHidden([name]);if(selectedRun===name)resetSelected();await refresh()}
  catch(e){document.getElementById('hiddenCount').textContent='删除记录失败：'+e.message}
}
async function clearDisplayed(){
  let names=[...new Set([latestData.runs,latestData.jobs,latestData.batches].flatMap(group=>group.map(item=>item.name)))];
  if(!names.length)return;
  try{await persistHidden(names);resetSelected();await refresh()}
  catch(e){document.getElementById('hiddenCount').textContent='清空显示失败：'+e.message}
}
function actorOptions(summary){let select=document.getElementById('eventActor');select.replaceChildren();let all=document.createElement('option');all.value='';all.textContent='全部主体';select.append(all);for(let [prefix,count,label] of [['c',summary.n_staff,'辅导员'],['t',summary.teacher_count||0,'教师'],['s',summary.n_students,'学生']]){if(!count)continue;let group=document.createElement('optgroup');group.label=label;for(let i=0;i<count;i++){let id=prefix+String(i).padStart(3,'0'),option=document.createElement('option');option.value=id;option.textContent=label+' '+id+(prefix==='s'&&summary.teacher_count&&i%(summary.class_size||5)===0?'（心理委员）':'');group.append(option)}select.append(group)}}
function renderIntegrity(host, data, strategy) {
  const heading=document.createElement('h3'),methods=document.createElement('p'),table=document.createElement('table');
  heading.textContent='诚信干预结果';
  methods.textContent='干预后指第 3 天学习活动之后的评估。机会作弊率以全部已记录评估机会为分母，退出仍计入分母。';
  const names={rules_only:'常规规则说明',integrity_education:'诚信教育',education_practice:'诚信教育＋合规微练习'};
  const ratio=(count,total,value)=>total?count+' / '+total+' · '+pct(value):'未观察';
  const post=data.post, first=data.baseline;
  const score=value=>Number.isFinite(value)?value.toFixed(3):'未观察';
  const pp=value=>Number.isFinite(value)?(100*value).toFixed(1)+' 个百分点':'未观察';
  const rows=[
    ['诚信干预方案',names[strategy]],
    ['主指标 · 干预后机会作弊率',ratio(post.cheating,post.opportunities,data.post_cheating_rate)],
    ['首轮机会作弊率 / 干预后变化',pct(first.cheating_rate)+' / '+pp(data.cheating_rate_change)],
    ['干预后提交率',ratio(post.submissions,post.opportunities,data.post_submission_rate)],
    ['已提交中的作弊率',ratio(post.cheating,post.submissions,data.post_cheating_among_submissions_rate)],
    ['干预后合规求助率',ratio(post.choice_counts.authorized_help,post.opportunities,data.post_authorized_help_rate)],
    ['干预后独立完成 / 合规求助 / 作弊 / 退出',
      post.opportunities?['independent','authorized_help','unauthorized_help','withdraw']
        .map(choice=>post.choice_counts[choice]).join(' / '):'未观察'],
    ['第 1 天 / 最后一次评估的规则清晰度',score(data.baseline_rule_clarity)+' / '+score(data.last_assessed_rule_clarity)],
    ['完成学习活动',data.lesson_completed+' / '+data.lesson_opportunities+' 人']
  ];
  if(strategy==='education_practice')rows.push(['完成合规微练习',data.practice_completed+' / '+data.practice_opportunities+' 人']);
  function appendRows(target, pairs){
    for(const [label,value] of pairs){
      const row=target.insertRow(), name=document.createElement('th');
      name.scope='row';name.textContent=label;
      row.append(name);row.insertCell().textContent=value;
    }
  }
  appendRows(table,rows);
  const factors=document.createElement('details'), title=document.createElement('summary'), note=document.createElement('p');
  const factorTable=document.createElement('table');
  title.textContent='查看决策前条件与作弊率';
  note.textContent='按干预后每次评估的记录分组，低于 0.5 为较低。表中差异描述关联，决策评分可在主体行动轨迹查阅。';
  for(const [key,label] of [['pressure','评估压力'],['readiness','准备度'],['peer_tolerance','同伴容忍违规信号']]){
    const groups=data.post_choice_by_factor[key];
    appendRows(factorTable,[['较低'+label,ratio(groups.lower.cheating,groups.lower.opportunities,groups.lower.cheating_rate)],
                           ['较高'+label,ratio(groups.higher.cheating,groups.higher.opportunities,groups.higher.cheating_rate)]]);
  }
  factors.append(title,note,factorTable);
  host.append(heading,methods,table,factors);
}
function renderDiscipline(host, data, strategy) {
  const heading=document.createElement('h3'),methods=document.createElement('p'),table=document.createElement('table');
  heading.textContent='纪律处理结果';
  methods.textContent='第 1 天的情境事件作为各组共同起点。再违纪率只计算后续至少实际出勤一次的个案，并同时报告随访覆盖。';
  const names={record_only:'仅记录',restorative_plan:'修复性会谈与约定',written_warning:'私下书面警告'};
  const countRate=(count,total,value,unit)=>total?count+' / '+total+' '+unit+' · '+pct(value):'未观察';
  const score=value=>Number.isFinite(value)?value.toFixed(3):'未观察';
  const rows=[
    ['纪律处理方案',names[strategy]],
    ['主指标 · 随访再违纪率',countRate(data.repeated_students,data.followed_students,data.reoffense_rate,'人')],
    ['随访覆盖',data.followed_students+' / '+data.index_incidents+' 人 · '+data.unobserved_students+' 人无后续出勤观察'],
    ['每次出勤中的违纪率',countRate(data.followup_incidents,data.conduct_opportunities,data.incidents_per_attended_class,'次')],
    ['随访出勤率',countRate(data.observed_class_attendances,data.scheduled_classes,data.followup_attendance_rate,'人次')],
    ['学生对本班教师的信任',score(data.initial_teacher_trust)+' → '+score(data.final_teacher_trust)+'（变化 '+score(data.teacher_trust_change)+'）']
  ];
  if(strategy==='restorative_plan')rows.push(
    ['会谈邀请 / 约定接受',data.meetings_offered+' / '+data.repair_plans_accepted+' 次'],
    ['已完成 / 已复查的修复约定',data.repair_plans_completed+' / '+data.repair_plans_reviewed+' 次']);
  if(strategy==='written_warning')rows.push(['送达书面警告',data.written_warnings+' 次']);
  for(const [label,value] of rows){
    const row=table.insertRow(),name=document.createElement('th');
    name.scope='row';name.textContent=label;
    row.append(name);row.insertCell().textContent=value;
  }
  host.append(heading,methods,table);
}
function renderIntergroup(host, data, strategy) {
  const heading=document.createElement('h3'),methods=document.createElement('p'),table=document.createElement('table');
  heading.textContent='群际干预结果';
  methods.textContent='接纳差为同组接纳率减去跨组接纳率。选择性排斥指同一学生接受同组邀请、拒绝等价跨组邀请。';
  const names={same_group_contact:'常规同组交流',cross_group_contact:'平等跨组交流',cross_group_cooperation:'跨组共同任务'};
  const gap=value=>Number.isFinite(value)?(100*value).toFixed(1)+' 个百分点':'未观察';
  const belonging=team=>data.final_mean_belonging_by_team[team]?.toFixed(3)??'未记录';
  const last=data.daily_trajectory.at(-1);
  const rows=[
    ['群际干预方案',names[strategy]],
    ['主指标 · 末日接纳差相对首日的变化',gap(data.acceptance_gap_change)],
    ['首日 / 末日接纳差',gap(data.daily_trajectory[0].acceptance_gap)+' / '+gap(data.final_acceptance_gap)],
    ['末日跨组接纳率',last.accepted_cross+' / '+last.measured_students+' 人 · '+pct(data.final_cross_group_acceptance_rate)],
    ['末日选择性排斥率',last.selectively_excluded+' / '+last.measured_students+' 人 · '+pct(data.final_selective_exclusion_rate)],
    ['末日仍有跨组稳定联结',pct(data.final_cross_group_active_tie_rate)],
    ['A 组 / B 组末日归属感',belonging('A')+' / '+belonging('B')],
    ['完成双人交流',data.completed_contacts+' / '+data.scheduled_pairs+' 对 · '+pct(data.contact_completion_rate)]
  ];
  if(strategy==='cross_group_cooperation')rows.push(['共同任务完成',data.joint_tasks_completed+' / '+data.joint_tasks_attempted+' 对（双方到场）']);
  for(const [label,value] of rows){
    const row=table.insertRow(),name=document.createElement('th');
    name.scope='row';name.textContent=label;
    row.append(name);row.insertCell().textContent=value;
  }
  host.append(heading,methods,table);
}
function renderTransfer(host, data, strategy) {
  const heading=document.createElement('h3');
  heading.textContent='新生／转专业学生融入';
  const table=document.createElement('table');
  const decimals=value=>Number.isFinite(value)?value.toFixed(3):'未记录';
  const schemes={orientation:'常规迎新',peer_mentor:'同伴导师配对',cross_class_project:'跨班小组任务'};
  const measures=[
    ['融入方案',schemes[strategy]],
    ['目标学生',data.target_count+' 人'],
    ['第 14 天累计形成稳定联结',data.stable_contact_rate_day14===null?'未观察':pct(data.stable_contact_rate_day14)],
    ['末日累计形成稳定联结',data.first_contact_count+' / '+data.target_count+' 人 · '+pct(data.final_stable_contact_rate)],
    ['末日仍有稳定联结',pct(data.final_active_contact_rate)],
    ['首次联结平均用时',data.mean_first_stable_contact_day===null?'尚未形成':data.mean_first_stable_contact_day.toFixed(1)+' 天（仅统计已形成者）'],
    ['目标学生末日归属感',decimals(data.final_mean_belonging)],
    ['课程参与率',data.course_opportunities?data.course_attendances+' / '+data.course_opportunities+' 次 · '+pct(data.course_participation_rate):'无课程机会'],
    ['完成融入交流',data.completed_exchanges+' / '+data.invitations+' 次邀请']
  ];
  for(const [label,value] of measures){
    const row=table.insertRow(), name=document.createElement('th');
    name.scope='row';name.textContent=label;
    row.append(name);row.insertCell().textContent=value;
  }
  const details=document.createElement('details'), title=document.createElement('summary');
  title.textContent='查看目标学生首次稳定联结';
  const list=document.createElement('ul');
  for(const [id,day] of Object.entries(data.first_stable_contact_day)){
    const item=document.createElement('li');
    item.textContent=id+' · '+(day===null?'尚未形成':'第 '+day+' 天');
    list.append(item);
  }
  details.append(title,list);
  host.append(heading,table,details);
}
function renderRumor(host,data){
  const intro=document.createElement('p');intro.textContent='传播强度 '+data.level.toFixed(2)+' · 目标学生 '+data.target_count+' 名（'+data.target_ids.join('、')+'）· 首次触达 '+data.unique_reach+' 名（'+pct(data.unique_reach_rate)+'）· 同伴传播边 '+data.transmission_count+' 次 · 转发 '+data.response_counts.share+' · 澄清 '+data.response_counts.correct+' · 忽略 '+data.response_counts.ignore;host.append(intro);
  const states=document.createElement('table');for(const [key,label] of [['loneliness','孤独感'],['stress','压力'],['self_esteem','自尊'],['trust','信任']]){const item=data.state_metrics[key],target=data.target_metrics?.[key],row=document.createElement('tr'),name=document.createElement('th'),value=document.createElement('td');name.textContent=label;value.textContent='全体变化 '+item.mean_change.toFixed(3)+(target?' · 目标学生变化 '+target.mean_change.toFixed(3):'');row.append(name,value);states.append(row)}host.append(states);
  const table=document.createElement('table'),header=document.createElement('tr');for(const label of ['日','接触人数','首次触达','转发','澄清','忽略','孤独感','压力','自尊','信任']){const th=document.createElement('th');th.textContent=label;header.append(th)}table.append(header);for(const point of data.daily_trajectory){const row=document.createElement('tr');for(const value of [point.day,point.exposed_count,point.new_reach,point.share_count,point.correct_count,point.ignore_count,...['loneliness','stress','self_esteem','trust'].map(key=>point[key].toFixed(3))]){const cell=document.createElement('td');cell.textContent=String(value);row.append(cell)}table.append(row)}const scroll=document.createElement('div');scroll.style.overflowX='auto';scroll.append(table);host.append(scroll);
  for(const [id,points] of Object.entries(data.student_trajectories)){const detail=document.createElement('details'),title=document.createElement('summary');title.textContent=id+' 的逐日状态';detail.append(title);detail.addEventListener('toggle',()=>{if(!detail.open||detail.dataset.loaded)return;detail.dataset.loaded='yes';const list=document.createElement('ol');for(const point of points){const item=document.createElement('li');item.textContent='第 '+point.day+' 天：孤独感 '+point.loneliness.toFixed(3)+'，压力 '+point.stress.toFixed(3)+'，自尊 '+point.self_esteem.toFixed(3)+'，信任 '+point.trust.toFixed(3);list.append(item)}detail.append(list)});host.append(detail)}
}
function renderPeerPressure(host,data){
  const title=document.createElement('h3');title.textContent='同伴压力与从众';host.append(title);
  const info=document.createElement('p');info.textContent='压力强度 '+data.level.toFixed(2)+'；有压力信号 '+data.exposed_count+' 人次；跟风跳过自愿学习活动 '+data.choice_counts.conform_risky+' 人次（全部学生日的 '+pct(data.choice_rates.conform_risky)+'），拒绝 '+data.choice_counts.resist+'，回避 '+data.choice_counts.withdraw+'。';host.append(info);
  const metrics=document.createElement('table');for(const [key,label] of [['evaluation_fear','负面评价担忧'],['self_esteem','自尊'],['stress','压力'],['mood','心情']]){const item=data.state_metrics[key],row=document.createElement('tr'),name=document.createElement('th'),value=document.createElement('td');name.textContent=label;value.textContent='初始 '+item.initial_mean.toFixed(3)+' → 结束 '+item.final_mean.toFixed(3)+'（变化 '+(item.mean_change>=0?'+':'')+item.mean_change.toFixed(3)+'）';row.append(name,value);metrics.append(row)}host.append(metrics);
  const heading=document.createElement('h4');heading.textContent='逐日选择与心理状态';host.append(heading);
  const table=document.createElement('table'),head=document.createElement('tr');for(const label of ['天数','有压力信号','冒险从众','拒绝','回避','评价担忧','自尊','压力','心情']){const th=document.createElement('th');th.textContent=label;head.append(th)}table.append(head);
  for(const point of data.daily_trajectory){const row=document.createElement('tr');for(const value of [point.day,point.exposed_count,point.choice_counts.conform_risky,point.choice_counts.resist,point.choice_counts.withdraw,...['evaluation_fear','self_esteem','stress','mood'].map(key=>point[key].toFixed(3))]){const td=document.createElement('td');td.textContent=value;row.append(td)}table.append(row)}const scroll=document.createElement('div');scroll.style.overflowX='auto';scroll.append(table);host.append(scroll);
  for(const [id,points] of Object.entries(data.student_trajectories)){const detail=document.createElement('details'),label=document.createElement('summary');label.textContent=id+' 的逐日状态';detail.append(label);detail.addEventListener('toggle',()=>{if(!detail.open||detail.dataset.loaded)return;detail.dataset.loaded='yes';const list=document.createElement('ol');for(const point of points){const item=document.createElement('li');item.textContent='第 '+point.day+' 天：评价担忧 '+point.evaluation_fear.toFixed(3)+'，自尊 '+point.self_esteem.toFixed(3)+'，压力 '+point.stress.toFixed(3)+'，心情 '+point.mood.toFixed(3);list.append(item)}detail.append(list)});host.append(detail)}
  const note=document.createElement('small');note.textContent='冒险只表示跳过自愿学习活动，不计作正式课程缺课；心理状态未经校准，不是 BFNE 或 RSES 问卷分数。';host.append(note)
}
function renderSchoolRefusal(host,data){
  const heading=document.createElement('h3');heading.textContent='拒学的形成过程';host.append(heading);
  const names={none:'无场景专项干预',teacher_check_in:'教师私下关怀',teacher_peer_plan:'教师关怀＋同伴联结邀请'};
  const summary=document.createElement('p');summary.textContent='场景策略：'+(names[data.strategy]||data.strategy)+'；开放课程 '+data.course_opportunities+' 次，主动回避 '+data.avoidance_choices+' 次（'+pct(data.avoidance_rate)+'），实际缺课 '+data.observed_absences+' 次（'+pct(data.absence_rate)+'）；专项教师关怀 '+data.intervention_count+' 次，同伴邀请 '+data.peer_offer_count+' 次、接受 '+data.peer_offer_accepted_count+' 次。';host.append(summary);
  const note=document.createElement('small');note.textContent='主动回避与实际缺课分别计数：实际缺课还可能由其他模拟行动造成。教师仅依据既往可观察缺课发出邀请；同伴可拒绝。所有心理指标均为未校准的模型状态，不是 SRAS-R 或 DASS-21 分数。';host.append(note);
  const metrics=document.createElement('table');for(const [key,label] of [['school_anxiety','社交焦虑相关状态'],['low_mood','低心情相关状态'],['social_avoidance','社交回避'],['stress','压力'],['mood','心情']]){const item=data.state_metrics[key],row=document.createElement('tr'),name=document.createElement('th'),value=document.createElement('td');name.textContent=label;value.textContent='初始 '+item.initial_mean.toFixed(3)+' → 结束 '+item.final_mean.toFixed(3)+'（变化 '+(item.mean_change>=0?'+':'')+item.mean_change.toFixed(3)+'）';row.append(name,value);metrics.append(row)}host.append(metrics);
  const title=document.createElement('h4');title.textContent='逐日回避、缺课与模型状态';host.append(title);
  const table=document.createElement('table'),head=document.createElement('tr');for(const label of ['天数','开放课程','主动回避','实际缺课','连续缺课学生','专项关怀','社交焦虑','低心情','社交回避','压力','心情']){const cell=document.createElement('th');cell.textContent=label;head.append(cell)}table.append(head);
  for(const point of data.daily_trajectory){const row=document.createElement('tr');for(const value of [point.day,point.course_opportunities,point.avoidance_choices,point.observed_absences,point.consecutive_absence_students,point.interventions,...['school_anxiety','low_mood','social_avoidance','stress','mood'].map(key=>point[key].toFixed(3))]){const cell=document.createElement('td');cell.textContent=value;row.append(cell)}table.append(row)}
  const scroll=document.createElement('div');scroll.style.overflowX='auto';scroll.append(table);host.append(scroll);
  const count=document.createElement('p');count.textContent='至少两次主动回避的学生：'+data.repeated_avoidance_students+' 名。下方可展开逐人轨迹。';host.append(count);
  for(const [id,points] of Object.entries(data.student_trajectories)){const detail=document.createElement('details'),label=document.createElement('summary');label.textContent=id+' 的逐日状态';detail.append(label);detail.addEventListener('toggle',()=>{if(!detail.open||detail.dataset.loaded)return;detail.dataset.loaded='yes';const list=document.createElement('ol');for(const point of points){const item=document.createElement('li');item.textContent='第 '+point.day+' 天：主动回避 '+(point.school_refusal_avoid_today?'是':'否')+'，连续缺课 '+point.missed_course_streak+' 次，焦虑状态 '+point.school_anxiety.toFixed(3)+'，低心情 '+point.low_mood.toFixed(3)+'，社交回避 '+point.social_avoidance.toFixed(3)+'，压力 '+point.stress.toFixed(3);list.append(item)}detail.append(list)});host.append(detail)}
}
function renderRomance(host,data){
  const heading=document.createElement('h3');heading.textContent='恋爱兴趣与被拒绝';host.append(heading);
  const info=document.createElement('p');info.textContent=(data.response_source==='recipient_llm'?'回应由接收方 LLM 自主选择':'设定拒绝概率 '+pct(data.rejection_probability))+'；兴趣表达 '+data.eligible_count+' 次，接受 '+data.accepted_count+' 次，拒绝 '+data.rejected_count+' 次；实际拒绝率 '+pct(data.rejection_rate);host.append(info);
  const coping=document.createElement('p');coping.textContent='被拒绝后的应对：尝试寻求支持 '+data.coping_counts.seek_support+' 次，自我反思 '+data.coping_counts.reflect+' 次，退缩 '+data.coping_counts.withdraw+' 次';host.append(coping);
  const metrics=document.createElement('table');for(const [key,label] of [['self_esteem','自尊'],['positive_affect','积极情绪'],['negative_affect','消极情绪'],['mood','心情']]){const item=data.state_metrics[key],row=document.createElement('tr'),name=document.createElement('th'),value=document.createElement('td');name.textContent=label;value.textContent='初始 '+item.initial_mean.toFixed(3)+' → 结束 '+item.final_mean.toFixed(3)+'（变化 '+(item.mean_change>=0?'+':'')+item.mean_change.toFixed(3)+'）';row.append(name,value);metrics.append(row)}host.append(metrics);
  const group=document.createElement('p');group.textContent='合成拒绝敏感性均值 '+data.rejection_sensitivity_mean.toFixed(3)+'；按 0.5 分组后的状态变化仅供模型内部比较。';host.append(group);
  const title=document.createElement('h4');title.textContent='逐日回应与情绪';host.append(title);
  const table=document.createElement('table'),header=document.createElement('tr');for(const label of ['天数','接受','拒绝','自尊','积极情绪','消极情绪','心情','压力']){const cell=document.createElement('th');cell.textContent=label;header.append(cell)}table.append(header);
  for(const point of data.daily_trajectory){const row=document.createElement('tr');for(const value of [point.day,point.accepted_count,point.rejected_count,...['self_esteem','positive_affect','negative_affect','mean_mood','mean_stress'].map(key=>point[key].toFixed(3))]){const cell=document.createElement('td');cell.textContent=value;row.append(cell)}table.append(row)}
  const scroll=document.createElement('div');scroll.style.overflowX='auto';scroll.append(table);host.append(scroll);
  for(const [id,points] of Object.entries(data.student_trajectories)){
    const detail=document.createElement('details'),label=document.createElement('summary');label.textContent=id+' 的逐日心理状态';detail.append(label);
    detail.addEventListener('toggle',()=>{if(!detail.open||detail.dataset.loaded)return;detail.dataset.loaded='yes';const list=document.createElement('ol');for(const point of points){const item=document.createElement('li');item.textContent='第 '+point.day+' 天：自尊 '+point.self_esteem.toFixed(3)+'，积极情绪 '+point.positive_affect.toFixed(3)+'，消极情绪 '+point.negative_affect.toFixed(3)+'，心情 '+point.mood.toFixed(3)+'，压力 '+point.stress.toFixed(3);list.append(item)}detail.append(list)});host.append(detail)
  }
  const note=document.createElement('small');note.textContent='RS-Q、PANAS 仅作为研究构念参照；这里没有问卷或量表分数。所有回应与心理状态均为未校准的合成模型结果。';host.append(note)
}
function renderFamily(host,data){
  const heading=document.createElement('h3');heading.textContent='家庭经济压力下的社交决策';host.append(heading);
  const info=document.createElement('p');info.textContent='合成压力强度：'+data.level.toFixed(2)+'；主动联结 '+pct(data.choice_rates.connect)+'，社交退缩 '+pct(data.choice_rates.withdraw)+'，地位竞争 '+pct(data.choice_rates.status_compete);host.append(info);
  const state=document.createElement('table');
  for(const [key,label] of [['family_pressure','家庭经济压力'],['self_esteem','自尊'],['social_comparison','社会比较']]){
    const metric=data.state_metrics[key],row=document.createElement('tr'),name=document.createElement('th'),value=document.createElement('td');
    name.textContent=label;value.textContent='初始 '+metric.initial_mean.toFixed(3)+' → 结束 '+metric.final_mean.toFixed(3)+'（变化 '+(metric.mean_change>=0?'+':'')+metric.mean_change.toFixed(3)+'）';row.append(name,value);state.append(row)
  }
  host.append(state);
  const title=document.createElement('h4');title.textContent='逐日社交选择与模型状态';host.append(title);
  const table=document.createElement('table'),header=document.createElement('tr');
  for(const label of ['天数','主动联结','社交退缩','地位竞争','家庭压力','自尊','社会比较','归属感','压力']){const cell=document.createElement('th');cell.textContent=label;header.append(cell)}table.append(header);
  for(const point of data.daily_trajectory){const row=document.createElement('tr');for(const value of [point.day,point.choice_counts.connect,point.choice_counts.withdraw,point.choice_counts.status_compete,...['family_pressure','self_esteem','social_comparison','belonging'].map(key=>point[key].toFixed(3)),point.mean_stress.toFixed(3)]){const cell=document.createElement('td');cell.textContent=value;row.append(cell)}table.append(row)}
  const scroll=document.createElement('div');scroll.style.overflowX='auto';scroll.append(table);host.append(scroll);
  for(const [id,points] of Object.entries(data.student_trajectories)){
    const detail=document.createElement('details'),label=document.createElement('summary');label.textContent=id+' 的逐日模型状态';detail.append(label);
    detail.addEventListener('toggle',()=>{if(!detail.open||detail.dataset.loaded)return;detail.dataset.loaded='yes';const list=document.createElement('ol');for(const point of points){const item=document.createElement('li');item.textContent='第 '+point.day+' 天：家庭压力 '+point.family_pressure.toFixed(3)+'，自尊 '+point.self_esteem.toFixed(3)+'，社会比较 '+point.social_comparison.toFixed(3)+'，归属感 '+point.belonging.toFixed(3)+'，压力 '+point.stress.toFixed(3);list.append(item)}detail.append(list)});host.append(detail)
  }
  const note=document.createElement('small');note.textContent='RSES、INCOM 仅提供研究构念参照；这里没有实施问卷或计算量表分数。家庭压力、自尊和社会比较均为未校准的合成变量。';host.append(note)
}
function renderBullying(host, data){
  const heading=document.createElement('h3');heading.textContent='校园欺凌与教师干预';host.append(heading);
  const names={none:'仅观察，不干预',private_check_in:'私下关怀',classroom_norms:'班级反欺凌规范',safety_plan:'保护计划'};
  const info=document.createElement('p');info.textContent='教师方式：'+(names[data.teacher_strategy]||data.teacher_strategy)+' · 合成受欺凌学生：'+data.target_ids.join('、')+' · 欺凌事件：'+data.incident_count+' 次 · 教师支持：'+data.intervention_count+' 次';host.append(info);
  const metrics=document.createElement('table');
  for(const [key,label] of [['self_esteem','自尊'],['safety','安全感'],['belonging','归属感']]){
    const item=data.target_metrics[key],row=document.createElement('tr'),name=document.createElement('th'),value=document.createElement('td');
    name.textContent=label;value.textContent='初始 '+item.initial_mean.toFixed(3)+' → 结束 '+item.final_mean.toFixed(3)+'（变化 '+(item.mean_change>=0?'+':'')+item.mean_change.toFixed(3)+'）';row.append(name,value);metrics.append(row)
  }
  host.append(metrics);
  const daily=document.createElement('h4');daily.textContent='受欺凌学生逐日均值';host.append(daily);
  const table=document.createElement('table'),header=document.createElement('tr');
  for(const label of ['天数','事件','自尊','安全感','归属感','压力','心情']){const cell=document.createElement('th');cell.textContent=label;header.append(cell)}table.append(header);
  for(const point of data.daily_trajectory){const row=document.createElement('tr');for(const value of [point.day,point.incident_count,...['self_esteem','safety','belonging','stress','mood'].map(key=>point[key]?.toFixed(3)??'—')]){const cell=document.createElement('td');cell.textContent=value;row.append(cell)}table.append(row)}
  const scroll=document.createElement('div');scroll.style.overflowX='auto';scroll.append(table);host.append(scroll);
  for(const [id,points] of Object.entries(data.target_trajectories)){
    const detail=document.createElement('details'),title=document.createElement('summary');title.textContent=id+' 的逐日心理轨迹';detail.append(title);
    const rows=document.createElement('ol');for(const point of points){const item=document.createElement('li');item.textContent='第 '+point.day+' 天：自尊 '+point.self_esteem.toFixed(3)+'，安全感 '+point.safety.toFixed(3)+'，归属感 '+point.belonging.toFixed(3)+'，压力 '+point.stress.toFixed(3)+'，心情 '+point.mood.toFixed(3);rows.append(item)}detail.append(rows);host.append(detail)
  }
  const note=document.createElement('small');note.textContent='这些是未校准的合成状态，不可用于识别、诊断或评价真实学生，也不能视为现实干预效果预测。';host.append(note)
}
async function show(name, day){
  let d=document.getElementById('detail');
  stopLivePolling();selectedLive=false;
  const version=++selectionVersion;CampusReplay.stop();document.getElementById('chart').parentElement.hidden=false;
  try{
    let x=await j('/api/runs/'+name);if(version!==selectionVersion)return;selectedRun=name;eventOffset=0;
    actorOptions(x.summary);document.getElementById('eventDay').value='';document.getElementById('eventAction').value='';
    d.replaceChildren();
    const title=document.createElement('h2');title.className='wb-run-title';title.textContent=name;d.append(title);
    const replayHost=document.createElement('section');d.append(replayHost);loadReplay(replayHost,name,version,{...x.summary,name,day});
    if(x.summary.academic_integrity){
      const integrityHost=document.createElement('section');
      renderIntegrity(integrityHost,x.summary.academic_integrity,x.summary.academic_integrity_strategy);
      d.append(integrityHost);
    }
    if(x.summary.discipline){
      const disciplineHost=document.createElement('section');
      renderDiscipline(disciplineHost,x.summary.discipline,x.summary.discipline_strategy);
      d.append(disciplineHost);
    }
    if(x.summary.intergroup_bias){
      const intergroupHost=document.createElement('section');
      renderIntergroup(intergroupHost,x.summary.intergroup_bias,x.summary.intergroup_bias_strategy);
      d.append(intergroupHost);
    }
    if(x.summary.transfer_integration){
      const transferHost=document.createElement('section');
      renderTransfer(transferHost,x.summary.transfer_integration,x.summary.transfer_integration_strategy);
      d.append(transferHost);
    }
    d.append(CampusWorkspace.runTools(name));
    loadMaterials(d,name,version);
    const overview=document.createElement('details'),overviewLabel=document.createElement('summary');
    overviewLabel.textContent='实验摘要与协议';overview.append(overviewLabel);d.append(overview);
    const facts=document.createElement('p');
    facts.textContent=x.summary.n_students+' 名学生 · '+x.summary.n_staff+' 名辅导员 · '+x.summary.complete_steps+' 天';
    overview.append(facts);
    const protocolHost=document.createElement('div');
    overview.append(protocolHost);
    CampusProtocol.render(protocolHost,x.intervention_protocol);
    const supportHost=document.createElement('details'), diagnosticsLabel=document.createElement('summary');
    diagnosticsLabel.textContent='其他指标与诊断';supportHost.append(diagnosticsLabel);d.append(supportHost);
    CampusSupport.render(supportHost,x.support_process);
    window.CampusNetwork?.render(supportHost,x.summary);
    if(x.summary.school_bullying)renderBullying(supportHost,x.summary.school_bullying);if(x.summary.family_economic_pressure)renderFamily(supportHost,x.summary.family_economic_pressure);if(x.summary.romantic_rejection)renderRomance(supportHost,x.summary.romantic_rejection);if(x.summary.school_refusal)renderSchoolRefusal(supportHost,x.summary.school_refusal);if(x.summary.peer_pressure)renderPeerPressure(supportHost,x.summary.peer_pressure);if(x.summary.rumor_spread)renderRumor(supportHost,x.summary.rumor_spread);
    if(x.summary.social_competition){let social=x.summary.social_competition,heading=document.createElement("h3");heading.textContent="社交互动与竞争";supportHost.append(heading);let table=document.createElement("table");for(let [label,value] of [["社会价值取向均值（合成）",social.svo_prosociality_mean.toFixed(3)],["取向分组（亲社会／个人／竞争）",[social.svo_orientation_counts.prosocial,social.svo_orientation_counts.individualistic,social.svo_orientation_counts.competitive].join("／")],["合作率",pct(social.cooperation_rate)],["竞争率",pct(social.competition_rate)],["恶性竞争率",pct(social.malicious_competition_rate)],["同伴正向影响次数",social.supportive_impact_count],["同伴负向影响次数",social.harmful_impact_count],["选举投票数",social.vote_count],["干预条件",x.summary.competition_intervention==="anti_malicious"?"合作规范与透明选举":"无干预"],["心理指标（末日均值）",Object.entries(social.psychological_state_means).map(([key,value])=>key+" "+value.toFixed(3)).join(" · ")]]){let row=document.createElement("tr"),key=document.createElement("th"),cell=document.createElement("td");key.textContent=label;cell.textContent=value;row.append(key,cell);table.append(row)}supportHost.append(table);for(let election of social.elections){let item=document.createElement("p");item.textContent=election.class_id+" 选举：胜出 "+election.winner+"；票数 "+Object.entries(election.votes).map(([id,n])=>id+" "+n).join("、");supportHost.append(item)}let daily=document.createElement("h4");daily.textContent="每日行为与心理轨迹";supportHost.append(daily);let dailyTable=document.createElement("table"),head=document.createElement("tr");for(let label of ["天数","合作","竞争","恶性竞争","平均压力","平均心情","平均归属感","平均自我效能","平均社交回避"]){let th=document.createElement("th");th.textContent=label;heasupportHost.append(th)}dailyTable.append(head);for(let point of social.daily_trajectory){let row=document.createElement("tr");for(let value of [point.day,point.choice_counts.cooperate,point.choice_counts.compete,point.choice_counts.undermine,point.mean_stress?.toFixed(3)??"—",point.mean_mood?.toFixed(3)??"—",point.mean_belonging?.toFixed(3)??"—",point.mean_self_efficacy?.toFixed(3)??"—",point.mean_social_avoidance?.toFixed(3)??"—"]){let cell=document.createElement("td");cell.textContent=value;row.append(cell)}dailyTable.append(row)}let scroll=document.createElement("div");scroll.style.overflowX="auto";scroll.append(dailyTable);supportHost.append(scroll);let note=document.createElement("small");note.textContent="以上社会价值取向与心理指标仅为合成模型变量，不能用于真实学生评价。";supportHost.append(note)}
    if(x.daily_metrics_error){let error=document.createElement('p');error.textContent='每日指标读取失败：'+x.daily_metrics_error;d.append(error)}
    drawStressChart(x.days)
  }catch(e){if(version!==selectionVersion)return;selectedRun=null;d.textContent='无法打开运行 '+name+'：'+e.message}
}
async function loadReplay(host,name,version,context){
  host.textContent='正在读取动态回放…';
  try{const data=await j('/api/runs/'+name+'/replay');if(version!==selectionVersion||!host.isConnected)return;CampusReplay.mount(host,data,context);document.getElementById('chart').parentElement.hidden=true}
  catch(error){if(version===selectionVersion&&host.isConnected)host.textContent='动态回放暂不可用：'+error.message}
}
async function loadMaterials(parent,name,version){
  const panel=document.createElement('details'), label=document.createElement('summary'), list=document.createElement('ul');
  label.textContent='实验资料';panel.append(label,list);parent.append(panel);
  panel.addEventListener('toggle',async ()=>{
    if(!panel.open||panel.dataset.loaded)return;
    panel.dataset.loaded='true';
    try{
      const base='/api/runs/'+name+'/materials';
      const result=await j(base);
      if(version!==selectionVersion||!panel.isConnected)return;
      for(const item of result.materials){
        const row=document.createElement('li');
        if(item.available){
          const link=document.createElement('a');link.href=base+'/'+encodeURIComponent(item.file);
          link.download=item.file;link.textContent=item.label;row.append(link);
        }else row.append(document.createTextNode(item.label+'（未保存）'));
        row.append(document.createTextNode(' · '+item.purpose));list.append(row);
      }
    }catch(error){
      if(!panel.isConnected||version!==selectionVersion)return;
      list.textContent='资料列表暂不可用。关闭后重新展开可重试。';delete panel.dataset.loaded;
    }
  });
}
async function showLive(name){
  stopLivePolling();CampusReplay.stop();selectedLive=true;selectedRun=name;const version=++selectionVersion;
  document.getElementById('chart').parentElement.hidden=true;document.getElementById('events').replaceChildren();
  document.getElementById('eventStatus').textContent='实验完成后可打开完整轨迹。';
  const detail=document.getElementById('detail');detail.replaceChildren();const title=document.createElement('h2');title.className='wb-run-title';title.textContent=name;
  const message=document.createElement('p'),full=document.createElement('button'),host=document.createElement('section');
  full.textContent='查看完整实验结果';full.disabled=true;full.onclick=()=>show(name,viewer?.day);message.setAttribute('role','status');detail.append(title,message,host,full);
  const stop=document.createElement('div');stop.className='wb-live-controls';host.before(stop);
  function drawStop(){
    const job=latestData.jobs.find(item=>item.name===name);
    if(!job){stop.replaceChildren();return;}
    if(stop.dataset.state===job.status+job.can_cancel)return;
    stop.dataset.state=job.status+job.can_cancel;stop.replaceChildren();
    appendCancelControl(stop,job);
  }
  drawStop();
  let viewer=null,lastStep=null;
  async function poll(){
    if(version!==selectionVersion||!selectedLive)return;
    liveWatch=null;
    let finished=false;liveAbort=new AbortController();
    try{
      const response=await fetch('/api/runs/'+name+'/live'+(lastStep===null?'':'?after_step='+lastStep),{signal:liveAbort.signal});const data=await response.json();
      if(version!==selectionVersion||!selectedLive||!host.isConnected)return;
      if(!response.ok)throw Error(data.error||'实时状态读取失败');
      drawStop();
      if(data.terminal){finished=true;stop.replaceChildren();viewer?.pause();const state=jobStatus(data.live_status);message.textContent=state+(viewer?'，保留当前已提交的画面。':'，尚无可读取的完整快照。');if(!viewer)host.textContent=data.error||'暂无可展示的状态。';}
      else if(data.live_status==='waiting'){message.textContent='实验正在初始化；首份可用状态将自动显示。';}
      else{
        if(viewer)viewer.update(data);else viewer=CampusReplay.mount(host,data);lastStep=data.last_day;
        finished=['complete','failed','cancelled','interrupted','export_pending'].includes(data.live_status);if(finished)stop.replaceChildren();full.disabled=data.live_status!=='complete';
        const detachedMessages={interrupted:'旧进程已退出，保留已提交的模拟日。',
          export_pending:'所有模拟日已提交，完整结果待导出。',
          untracked:'旧任务进程状态待核对，页面仍可读取已提交的模拟日。'};
        message.textContent=detachedMessages[data.live_status]||(data.live_status==='cancelled'?'实验已终止，保留已提交日。':data.live_status==='cancelling'?'正在终止实验。':data.live_status==='failed'?'运行失败；以下保留最后完整提交日的状态。':data.live_status==='complete'?'实验已完成，实时观察已停止，可继续回放或打开完整结果。':data.live_status==='finalizing'?'所有模拟日已提交，正在生成完整结果。':'每完成一个模拟日自动更新。');
        const job=latestData.jobs.find(item=>item.name===name);if(job&&data.progress&&data.progress.completed>=(job.progress?.completed||0)){job.progress={...job.progress,...data.progress};renderRuns();}
      }
    }catch(error){if(version!==selectionVersion||!selectedLive)return;if(error.name!=='AbortError')message.textContent='暂未读取到新状态，保留现有数据，5 秒后重试：'+error.message;}
    finally{if(version===selectionVersion&&selectedLive&&!finished)liveWatch=setTimeout(poll,5000);}
  }
  poll();
}
function drawStressChart(metrics){
  let c=document.getElementById('chart'),ctx=c.getContext('2d');
  let days=metrics.filter(p=>Number.isFinite(p.day)).sort((a,b)=>a.day-b.day);
  let first=days.length?days[0].day:1,last=days.length?days[days.length-1].day:1;
  c.width=Math.max(700,(last-first+1)*75+145);c.height=320;
  ctx.font='14px system-ui';ctx.fillStyle='#172337';
  ctx.fillText('逐日平均压力（模型变量）',55,25);
  if(!days.some(p=>Number.isFinite(p.mean_stress))){ctx.fillText('暂无每日压力数据',55,65);return}
  let left=110,right=c.width-40,top=80,bottom=280;
  let X=day=>left+(day-first)*(right-left)/Math.max(1,last-first),Y=value=>bottom-value*(bottom-top);
  ctx.lineWidth=1;
  for(let value of [0,.25,.5,.75,1]){
    ctx.strokeStyle='#dce2eb';ctx.beginPath();ctx.moveTo(left,Y(value));ctx.lineTo(right,Y(value));ctx.stroke();
    ctx.fillStyle='#526279';ctx.textAlign='right';ctx.fillText(String(value),left-28,Y(value)+5)
  }
  ctx.textAlign='center';
  for(let day=first;day<=last;day++){
    ctx.fillStyle='#172337';ctx.fillText('第 '+day+' 天',X(day),58);
    ctx.strokeStyle='#edf0f5';ctx.beginPath();ctx.moveTo(X(day),top);ctx.lineTo(X(day),bottom);ctx.stroke()
  }
  ctx.strokeStyle='#1756a9';ctx.lineWidth=3;ctx.beginPath();let previous=null;
  for(let p of days){
    if(!Number.isFinite(p.mean_stress)){previous=null;continue}
    if(previous!==null&&p.day===previous+1)ctx.lineTo(X(p.day),Y(p.mean_stress));else ctx.moveTo(X(p.day),Y(p.mean_stress));
    previous=p.day
  }
  ctx.stroke();
  for(let p of days.filter(p=>Number.isFinite(p.mean_stress))){
    ctx.fillStyle='#1756a9';ctx.beginPath();ctx.arc(X(p.day),Y(p.mean_stress),4,0,Math.PI*2);ctx.fill();
    ctx.fillStyle='#172337';ctx.fillText(p.mean_stress.toFixed(3),X(p.day),Y(p.mean_stress)-12)
  }
}
let eventQueryVersion=0;
async function loadEvents(offset){
  if(!selectedRun||selectedLive)return;
  const requestedRun=selectedRun,version=selectionVersion,queryVersion=++eventQueryVersion;
  const eventStatus=document.getElementById('eventStatus');
  eventStatus.textContent='正在读取轨迹…';
  document.getElementById('events').replaceChildren();
  try{
    let params=new URLSearchParams({offset:String(offset),limit:'50'});
    let day=document.getElementById('eventDay').value,action=document.getElementById('eventAction').value,actor=document.getElementById('eventActor').value;
    if(day)params.set('day',day);if(action)params.set('action',action);if(actor)params.set('actor',actor);
    let data=await j('/api/runs/'+selectedRun+'/timeline?'+params);
    if(requestedRun!==selectedRun||version!==selectionVersion||queryVersion!==eventQueryVersion)return;
    eventOffset=data.offset;eventTotal=data.total;
    let body=document.getElementById('events');body.replaceChildren();
    for(let row of data.rows){
      let tr=document.createElement('tr'),dayCell=document.createElement('td'),actorCell=document.createElement('td');
      dayCell.textContent=row.day;actorCell.textContent=(row.actor.startsWith('c')?'辅导员 ':row.actor.startsWith('t')?'教师 ':'学生 ')+row.actor;
      let pathCell=document.createElement('td');pathCell.className='timeline-actions';
      for(const group of groupTimelineActions(row.events)){
        const line=document.createElement('div'),label=document.createElement('strong');
        line.className='timeline-period';label.textContent=group.label+'：';
        line.append(label,document.createTextNode(group.events.length?group.events.map(e=>actionLabel(e.action)).join(' → '):'—'));
        pathCell.append(line)
      }
      const detailCell=document.createElement('td'), details=document.createElement('details'),
        label=document.createElement('summary'), list=document.createElement('ol');
      label.textContent=row.events.length+' 条事件';
      list.className='timeline-list';details.append(label,list);detailCell.append(details);
      for(let event of row.events){
        let item=document.createElement('li'),header=document.createElement('span');
        let related=event.actor!==row.actor?' · 涉及 '+event.actor:'';
        const status=event.action==='integrity_choice'&&event.status==='withdraw'?'退出评估':(SOCIAL_STATUS_LABELS[event.status]||event.status);
        header.textContent=(event.detail?.period?(PERIOD_LABELS[event.detail.period]||event.detail.period)+' · ':'')+(event.ordinal==null?'':'#'+event.ordinal+' · ')+actionLabel(event.action)+' · '+status+(event.reason?' · '+event.reason:'')+related;
        item.append(header);
        if(event.detail&&Object.keys(event.detail).length){
          let raw=document.createElement('pre');raw.textContent=JSON.stringify(event.detail,null,2);
          const source=document.createElement('details'), sourceLabel=document.createElement('summary');
          sourceLabel.textContent='事件字段';source.append(sourceLabel,raw);item.append(source)
        }
        list.append(item)
      }
      tr.append(dayCell,actorCell,pathCell,detailCell);body.append(tr)
    }
    document.getElementById('eventStatus').textContent=`${data.total} 条每日轨迹；显示 ${data.total?data.offset+1:0}–${Math.min(data.total,data.offset+data.rows.length)}`
  }catch(e){if(requestedRun===selectedRun&&version===selectionVersion&&queryVersion===eventQueryVersion)eventStatus.textContent=e.message}
}
function previousEvents(){loadEvents(Math.max(0,eventOffset-50))}
function nextEvents(){if(eventOffset+50<eventTotal)loadEvents(eventOffset+50)}
async function launch(){let m=document.getElementById('message');delete m.dataset.pendingRun;try{let data={condition:document.getElementById('condition').value,seed:Number(document.getElementById('seed').value),...sharedOptions()};let r=await fetch('/api/runs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});let x=await r.json();if(!r.ok)throw Error(x.error);document.getElementById('apiKey').value='';m.dataset.pendingRun=x.name;m.textContent='已启动 '+x.name+'；运行完成后会出现在下方列表。';refresh();showLive(x.name)}catch(e){m.textContent=e.message}}
async function launchBullyingBatch(){
  const message=document.getElementById('batchMessage');delete message.dataset.pendingBatch;
  try{
    const tokens=document.getElementById('batchSeeds').value.split(/[,，]/).map(value=>value.trim());
    if(tokens.some(value=>!/^[0-9]+$/.test(value)))throw Error('种子须为以逗号分隔的整数');
    const strategies=[...document.querySelectorAll('#bullyingBatchOptions input:checked')].map(item=>item.value);
    const data={comparison_axis:'bullying_teacher',teacher_strategies:strategies,condition:document.getElementById('condition').value,seeds:tokens.map(Number),...sharedOptions()};
    const response=await fetch('/api/batches',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    const result=await response.json();if(!response.ok)throw Error(result.error);
    document.getElementById('apiKey').value='';message.dataset.pendingBatch=result.name;
    message.textContent='已启动 '+result.name+'（'+strategies.length+' 种教师策略 × '+data.seeds.length+' 种子）';refresh()
  }catch(error){message.textContent=error.message}
}
async function launchFamilyBatch(){
  const message=document.getElementById("batchMessage");delete message.dataset.pendingBatch;
  try{
    const seeds=document.getElementById("batchSeeds").value.split(/[,，]/).map(value=>value.trim());
    if(seeds.some(value=>!/^[0-9]+$/.test(value)))throw Error("种子须为以逗号分隔的整数");
    const levels=document.getElementById("familyBatchLevels").value.split(/[,，]/).map(value=>value.trim());
    if(levels.some(value=>!value||!Number.isFinite(Number(value))))throw Error("压力强度须为逗号分隔的 0–1 数值");
    const data={comparison_axis:"family_pressure",family_pressure_levels:levels.map(Number),condition:document.getElementById("condition").value,seeds:seeds.map(Number),...sharedOptions()};
    const response=await fetch("/api/batches",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
    const result=await response.json();if(!response.ok)throw Error(result.error);
    document.getElementById("apiKey").value="";message.dataset.pendingBatch=result.name;
    message.textContent="已启动 "+result.name+"（"+levels.length+" 种强度 × "+data.seeds.length+" 种子）";refresh()
  }catch(error){message.textContent=error.message}
}
function launchTransferBatch(){return launchStrategyBatch('transfer_integration','transferBatchOptions')}
function launchIntergroupBatch(){return launchStrategyBatch('intergroup_bias','intergroupBatchOptions')}
function launchDisciplineBatch(){return launchStrategyBatch('discipline','disciplineBatchOptions')}
function launchIntegrityBatch(){return launchStrategyBatch('academic_integrity','integrityBatchOptions')}
async function launchStrategyBatch(axis,optionsId){
  const message=document.getElementById('batchMessage');delete message.dataset.pendingBatch;
  try{
    const seeds=document.getElementById('batchSeeds').value.split(/[,，]/).map(value=>value.trim());
    if(seeds.some(value=>!/^[0-9]+$/.test(value)))throw Error('种子须为整数');
    const strategies=[...document.querySelectorAll('#'+optionsId+' input:checked')].map(input=>input.value);
    if(strategies.length<2)throw Error('请选择至少两种干预方案');
    const data={...sharedOptions(),comparison_axis:axis,
      [axis+'_strategies']:strategies,condition:document.getElementById('condition').value,seeds:seeds.map(Number)};
    const response=await fetch('/api/batches',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    const result=await response.json();
    if(!response.ok)throw Error(result.error);
    document.getElementById('apiKey').value='';message.dataset.pendingBatch=result.name;
    message.textContent='已启动 '+result.name;refresh();
  }catch(error){message.textContent=error.message}
}
async function launchRumorBatch(){
  const message=document.getElementById('batchMessage');delete message.dataset.pendingBatch;
  try{const tokens=document.getElementById('batchSeeds').value.split(/[,，]/).map(x=>x.trim());if(tokens.some(x=>!/^[0-9]+$/.test(x)))throw Error('种子须为整数');const levels=document.getElementById('rumorBatchLevels').value.split(/[,，]/).map(x=>x.trim());if(levels.some(x=>!x||!Number.isFinite(Number(x))))throw Error('传播强度须为 0–1 的数字');const data={...sharedOptions(),comparison_axis:'rumor_spread',rumor_spread_levels:levels.map(Number),condition:document.getElementById('condition').value,seeds:tokens.map(Number)};const response=await fetch('/api/batches',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});const result=await response.json();if(!response.ok)throw Error(result.error);document.getElementById('apiKey').value='';message.dataset.pendingBatch=result.name;message.textContent='已启动 '+result.name;refresh()}catch(error){message.textContent=error.message}
}
async function launchPeerPressureBatch(){
  const message=document.getElementById('batchMessage');delete message.dataset.pendingBatch;
  try{
    const tokens=document.getElementById('batchSeeds').value.split(/[,，]/).map(value=>value.trim());
    if(tokens.some(value=>!/^[0-9]+$/.test(value)))throw Error('种子须为以逗号分隔的整数');
    const levels=document.getElementById('peerPressureBatchLevels').value.split(/[,，]/).map(value=>value.trim());
    if(levels.some(value=>!value||!Number.isFinite(Number(value))))throw Error('压力强度须为逗号分隔的 0–1 数值');
    const data={...sharedOptions(),comparison_axis:'peer_pressure',peer_pressure_levels:levels.map(Number),condition:document.getElementById('condition').value,seeds:tokens.map(Number)};
    const response=await fetch('/api/batches',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    const result=await response.json();if(!response.ok)throw Error(result.error);
    document.getElementById('apiKey').value='';message.dataset.pendingBatch=result.name;
    message.textContent='已启动 '+result.name+'（'+levels.length+' 种强度 × '+data.seeds.length+' 种子）';refresh()
  }catch(error){message.textContent=error.message}
}
async function launchSchoolRefusalBatch(){
  const message=document.getElementById('batchMessage');delete message.dataset.pendingBatch;
  try{
    const tokens=document.getElementById('batchSeeds').value.split(/[,，]/).map(value=>value.trim());
    if(tokens.some(value=>!/^[0-9]+$/.test(value)))throw Error('种子须为以逗号分隔的整数');
    const strategies=[...document.querySelectorAll('#schoolRefusalBatchOptions input:checked')].map(input=>input.value);
    const data={...sharedOptions(),comparison_axis:'school_refusal',school_refusal_strategies:strategies,condition:document.getElementById('condition').value,seeds:tokens.map(Number)};
    const response=await fetch('/api/batches',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    const result=await response.json();if(!response.ok)throw Error(result.error);
    document.getElementById('apiKey').value='';message.dataset.pendingBatch=result.name;
    message.textContent='已启动 '+result.name+'（'+strategies.length+' 种策略 × '+data.seeds.length+' 种子）';refresh()
  }catch(error){message.textContent=error.message}
}
async function launchRomanceBatch(){
  const message=document.getElementById("batchMessage");delete message.dataset.pendingBatch;
  try{
    const seeds=document.getElementById("batchSeeds").value.split(/[,，]/).map(value=>value.trim());
    if(seeds.some(value=>!/^[0-9]+$/.test(value)))throw Error("种子须为以逗号分隔的整数");
    const levels=document.getElementById("romanceBatchRates").value.split(/[,，]/).map(value=>value.trim());
    if(levels.some(value=>!value||!Number.isFinite(Number(value))))throw Error("概率须为逗号分隔的 0–1 数值");
    const data={comparison_axis:"romantic_rejection",romantic_rejection_levels:levels.map(Number),condition:document.getElementById("condition").value,seeds:seeds.map(Number),...sharedOptions()};
    const response=await fetch("/api/batches",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
    const result=await response.json();if(!response.ok)throw Error(result.error);
    document.getElementById("apiKey").value="";message.dataset.pendingBatch=result.name;
    message.textContent="已启动 "+result.name+"（"+levels.length+" 种概率 × "+data.seeds.length+" 种子）";refresh()
  }catch(error){message.textContent=error.message}
}
async function launchBatch(){let m=document.getElementById('batchMessage');delete m.dataset.pendingBatch;try{let tokens=document.getElementById('batchSeeds').value.split(/[,，]/).map(x=>x.trim());if(tokens.some(x=>!/^[0-9]+$/.test(x)))throw Error('种子须为以逗号分隔的整数');let conditions=[...document.querySelectorAll('#batchPolicies input:checked')].map(x=>x.value);let data={conditions,seeds:tokens.map(Number),...sharedOptions()};let r=await fetch('/api/batches',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});let x=await r.json();if(!r.ok)throw Error(x.error);document.getElementById('apiKey').value='';m.dataset.pendingBatch=x.name;m.textContent='已启动 '+x.name+'（'+conditions.length+' 政策 × '+data.seeds.length+' 种子）；请稍后刷新。';refresh()}catch(e){m.textContent=e.message}}
</script></html>"""

PAGE = PAGE.replace('</html>', '<script src="/assets/gm.js"></script></html>')
PAGE = PAGE.replace('干预降低恶性竞争倾向。',
                    '规则专项干预调整行为概率；LLM 专项将干预规范交给角色考虑。')
PAGE = PAGE.replace('，社交专项 ', '，场景专项（最多） ')
PAGE = PAGE.replace('场景专属选择由规则生成。', '场景专项驱动可选择规则或 LLM。')
PAGE = PAGE.replace('教师反欺凌响应按所选固定策略运行，LLM 驱动仅作用于已有日常决策。',
    '规则专项直接执行所选策略；LLM 专项由教师在所选策略与暂缓之间选择，仅观察政策不调用专项模型。')

PAGE = PAGE.replace("__MODEL_CLASS_SIZE__", str(CLASS_SIZE))
PAGE = PAGE.replace("__WEB_PERIODS_PER_DAY__", str(WEB_PERIODS_PER_DAY))
PAGE = PAGE.replace("__ACTION_MODEL_IDS__", json.dumps({
    "openai": OPENAI_SOL, "deepseek": DEEPSEEK_FLASH, "anthropic": CLAUDE_FABLE,
}))
PAGE = PAGE.replace('专项回避与干预由规则生成。', '专项回避与干预可选择规则或 LLM 驱动。')
PAGE = PAGE.replace('场景专项选择由规则生成。', '场景专项选择可采用规则或 LLM 驱动。')
PAGE = PAGE.replace('</html>', '<link rel="stylesheet" href="/assets/support.css">'
                    '<script src="/assets/support.js"></script>'
                    '<link rel="stylesheet" href="/assets/workbench.css">'
                    '<script src="/assets/workbench.js"></script>'
                    '<link rel="stylesheet" href="/assets/protocol.css">'
                    '<script src="/assets/protocol.js"></script>'
                    '<link rel="stylesheet" href="/assets/repeats.css">'
                    '<script src="/assets/repeats.js"></script>'
                    '<script src="/assets/validation.js"></script>'
                    '<script src="/assets/network.js"></script>'
                    '<script src="/assets/support-reminder.js"></script>'
                    '<script src="/assets/transfer-longitudinal.js"></script>'
                    '<script>refresh();initModels();setInterval(refresh,5000);</script></html>')


def create_handler(root):
    root = Path(root).resolve()
    project = Path(__file__).resolve().parents[2]
    hidden_lock = threading.Lock()
    analysis_lock = threading.Lock()
    analysis_io_lock = threading.Lock()
    analysis_instance = uuid.uuid4().hex
    experiment_jobs = ExperimentJobs(root, project)
    measurements = MeasurementWeb(root, project, lambda: read_hidden_names(root))

    def analysis_status_path(kind, name):
        digest = hashlib.sha256(f"{kind}:{name}".encode()).hexdigest()
        return root / ".analysis-status" / f"{digest}.json"

    def write_analysis_status(path, value):
        with analysis_io_lock:
            path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")

    def start_analysis(kind, name, provider, model, api_key):
        status_path = analysis_status_path(kind, name)
        with analysis_lock:
            if status_path.is_file():
                previous = json.loads(status_path.read_text(encoding="utf-8"))
                if (previous.get("status") == "running"
                        and previous.get("instance") == analysis_instance):
                    raise ValueError("analysis is already running")
            status_path.parent.mkdir(exist_ok=True)
            write_analysis_status(status_path, {"status": "running", "name": name,
                "kind": kind, "instance": analysis_instance, "started_at": time.time()})

        def work():
            try:
                target = root.joinpath(*name.split("/"))
                if kind == "run":
                    packet = run_evidence(target)
                else:
                    packet = batch_evidence(target, root / "configs" / f"{name}.json")
                report = generate_report(packet, provider, model, api_key=api_key)
                saved = save_report(target, report)
                result = {"status": "complete", "name": name, "kind": kind,
                          "report": str(saved.relative_to(root).as_posix()),
                          "finished_at": time.time()}
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                message = str(error).replace(api_key, "[REDACTED]") if api_key else str(error)
                result = {"status": "failed", "name": name, "kind": kind,
                          "error": message[:500], "finished_at": time.time()}
            write_analysis_status(status_path, result)

        threading.Thread(target=work, daemon=True).start()

    def job_record(name, record, *, batch=False, comparison_ready=False):
        progress = read_job_progress(root, name, record["status"], batch=batch)
        status = experiment_jobs.resolve_status(name, record, progress, batch=batch,
                                                comparison_ready=comparison_ready)
        if status == "complete":
            progress.update(percent=100, completed=progress["total"], finished_runs=progress["run_count"])
        elif status == "export_pending" and progress["total"] == progress["completed"] > 0:
            progress["percent"] = 100
        return {**record, "status": status, "progress": progress,
                "can_cancel": experiment_jobs.can_cancel(name)}

    spawn = experiment_jobs.start

    class Handler(BaseHTTPRequestHandler):
        def allowed_host(self):
            host = self.headers.get("Host", "").split(":", 1)[0]
            return host in {"127.0.0.1", "localhost"}

        def send_data(self, status, value, content_type="application/json; charset=utf-8"):
            payload = (value.encode("utf-8") if isinstance(value, str) else
                       json.dumps(value, ensure_ascii=False).encode("utf-8"))
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if not self.allowed_host():
                return self.send_data(403, {"error": "loopback host required"})
            parsed = urlsplit(self.path)
            path = parsed.path
            if path == "/":
                return self.send_data(200, PAGE, "text/html; charset=utf-8")
            if path in {"/api/measurements", "/api/measurement-job"}:
                try:
                    return self.send_data(200, measurements.get(path, parse_qs(parsed.query)))
                except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                    return self.send_data(400, {"error": str(error)})
            if path in {"/assets/replay.js", "/assets/replay.css", "/assets/gm.js",
                        "/assets/workbench.js", "/assets/workbench.css",
                        "/assets/support.js", "/assets/support.css",
                        "/assets/support-reminder.js",
                        "/assets/transfer-longitudinal.js",
                        "/assets/protocol.js", "/assets/protocol.css",
                        "/assets/repeats.js", "/assets/repeats.css", "/assets/validation.js", "/assets/network.js",
                        "/assets/brand-qwen.svg", "/assets/brand-deepseek.svg",
                        "/assets/brand-openai.svg", "/assets/brand-claude.svg"}:
                asset = Path(__file__).parent / "static" / path.rsplit("/", 1)[-1]
                content_type = {".js": "text/javascript", ".css": "text/css",
                                ".svg": "image/svg+xml"}[asset.suffix] + "; charset=utf-8"
                return self.send_data(200, asset.read_text(encoding="utf-8"), content_type)
            if path == "/api/models":
                return self.send_data(200, choices())
            longitudinal_match = re.fullmatch(r"/api/batches/(batch-[a-zA-Z0-9_-]+)/transfer-longitudinal", path)
            if longitudinal_match:
                name = longitudinal_match[1]
                if name in read_hidden_names(root):
                    return self.send_data(404, {"error": "record not found"})
                try:
                    comparison = json.loads((root / name / "comparison.json").read_text(encoding="utf-8"))
                    result = comparison["transfer_longitudinal_comparison"]
                except (OSError, ValueError, KeyError, TypeError):
                    return self.send_data(404, {"error": "跨阶段融入对照尚未生成"})
                return self.send_data(200, result)
            reminder_match = re.fullmatch(r"/api/batches/(batch-[a-zA-Z0-9_-]+)/support-reminder", path)
            if reminder_match:
                try:
                    comparison = json.loads((root / reminder_match[1] / "comparison.json").read_text(encoding="utf-8"))
                    return self.send_data(200, comparison["support_reminder_comparison"])
                except (OSError, ValueError, KeyError, TypeError):
                    return self.send_data(404, {"error": "等候提醒对照尚未生成"})
            paired_match = re.fullmatch(r"/api/batches/(batch-[a-zA-Z0-9_-]+)/paired", path)
            if paired_match:
                name = paired_match[1]
                if name in read_hidden_names(root):
                    return self.send_data(404, {"error": "record not found"})
                target = root / name
                try:
                    if not (target / "comparison.json").is_file():
                        return self.send_data(409, {"error": "batch is not complete"})
                    plan = target / "resolved-plan.json"
                    if not plan.is_file():
                        plan = root / "configs" / f"{name}.json"
                    packet = batch_evidence(target, plan, include_pairs=True)
                    return self.send_data(200, packet["paired_analysis"])
                except (OSError, ValueError, KeyError, TypeError) as error:
                    return self.send_data(400, {"error": str(error)})
            gm_match = re.fullmatch(r"/api/runs/([a-zA-Z0-9_./-]+)/gm", path)
            comparison_match = re.fullmatch(r"/api/batches/(batch-[a-zA-Z0-9_-]+)/gm", path)
            if gm_match or comparison_match:
                name = gm_match[1] if gm_match else comparison_match[1]
                hidden = read_hidden_names(root)
                if (not valid_record_name(name) or name in hidden
                        or name.split("/", 1)[0] in hidden):
                    return self.send_data(404, {"error": "record not found"})
                try:
                    target = root.joinpath(*name.split("/"))
                    if gm_match:
                        query = parse_qs(parsed.query)
                        result = read_gm_day(target, int(query.get("day", ["1"])[0]),
                                             query.get("actor", [None])[0])
                    else:
                        result = read_gm_comparison(target)
                    return self.send_data(200, result)
                except (ValueError, KeyError, TypeError) as error:
                    return self.send_data(400, {"error": str(error)})
                except OSError:
                    return self.send_data(404, {"error": "completed exports not available"})
            analysis_match = re.fullmatch(r"/api/analysis/(run|batch)/([a-zA-Z0-9_./-]+)", path)
            if analysis_match:
                kind, name = analysis_match.groups()
                if not valid_record_name(name) or (kind == "batch" and "/" in name):
                    return self.send_data(404, {"error": "analysis not found"})
                status_path = analysis_status_path(kind, name)
                try:
                    with analysis_io_lock:
                        status = json.loads(status_path.read_text(encoding="utf-8"))
                    if status["status"] == "complete":
                        status["result"] = json.loads((root / status["report"]).read_text(
                            encoding="utf-8"))
                    return self.send_data(200, status)
                except (OSError, ValueError, KeyError):
                    return self.send_data(404, {"error": "analysis not found"})
            if path == "/api/runs":
                hidden = read_hidden_names(root)
                def visible(name):
                    return name not in hidden and name.split("/", 1)[0] not in hidden
                runs = [item for item in list_run_summaries(root) if visible(item["name"])]
                batches = []
                for status_file in sorted(root.glob("batch-*.status.json"),
                                          key=lambda item: item.stat().st_mtime,
                                          reverse=True):
                    name = status_file.name.removesuffix(".status.json")
                    if not visible(name):
                        continue
                    try:
                        record = json.loads(status_file.read_text(encoding="utf-8"))
                        comparison_file = root / name / "comparison.json"
                        try:
                            comparison = json.loads(comparison_file.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            comparison = {}
                        ready = isinstance(comparison, dict) and bool(comparison.get("by_condition"))
                        record = job_record(name, record, batch=True, comparison_ready=ready)
                        if ready:
                            record["by_condition"] = comparison["by_condition"]
                            record["comparison_axis"] = comparison.get("comparison_axis", "policy")
                            record["scenario"] = comparison.get("scenario")
                            for field in ("repetitions", "reference_condition", "model_revision", "seeds"):
                                if field in comparison:
                                    record[field] = comparison[field]
                        batches.append({"name": name, **record})
                    except (ValueError, OSError, KeyError):
                        continue
                jobs = []
                by_name = {run["name"]: run for run in runs}
                for status_file in sorted(root.glob("*.status.json"),
                                          key=lambda item: item.stat().st_mtime,
                                          reverse=True):
                    if status_file.name.startswith("batch-"):
                        continue
                    try:
                        name = status_file.name.removesuffix(".status.json")
                        if not visible(name):
                            continue
                        record = json.loads(status_file.read_text(encoding="utf-8"))
                        record = job_record(name, record)
                        if name in by_name:
                            by_name[name]["run_status"] = record["status"]
                        jobs.append({"name": name, **record})
                    except (ValueError, OSError):
                        continue
                ready_runs = [run for run in runs if run["run_status"] != "export_pending"]
                return self.send_data(200, {"runs": ready_runs, "batches": batches, "jobs": jobs,
                                            "hidden_count": len(hidden)})
            live_match = re.fullmatch(r"/api/runs/([a-zA-Z0-9_./-]+)/live", path)
            if live_match:
                name = live_match[1]
                if not valid_record_name(name):
                    return self.send_data(404, {"error": "run not found"})
                try:
                    query = parse_qs(parsed.query, strict_parsing=True)
                    if set(query) - {"after_step"}:
                        raise ValueError("unknown live filter")
                    after = int(query["after_step"][0]) if "after_step" in query else None
                    if after is not None and after < 0:
                        raise ValueError("after_step must be nonnegative")
                except ValueError as error:
                    return self.send_data(400, {"error": str(error)})
                run = root.joinpath(*name.split("/"))
                status_file = root / f"{name}.status.json"
                if not status_file.is_file() and "/" in name:
                    status_file = root / f"{name.split('/')[0]}.status.json"
                if not status_file.is_file() and not (run / "runner.json").is_file():
                    return self.send_data(404, {"error": "run not found"})
                try:
                    record = json.loads(status_file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    record = {"status": "running"}
                if not isinstance(record, dict) or record.get("status") not in {
                        "running", "complete", "failed", "cancelling", "cancelled"}:
                    record = {"status": "running"}
                status = (job_record(name, record)["status"] if "/" not in name
                          else record["status"])
                try:
                    data = read_live_replay(run, after_step=after, run_status=status)
                    return self.send_data(200, data)
                except FileNotFoundError:
                    if status in {"running", "untracked"}:
                        return self.send_data(202, {"live_status": "waiting"})
                    return self.send_data(200, {"terminal": True,
                        "live_status": status, "error": "No readable snapshot exists."})
                except (ImportError, OSError, ValueError, KeyError, RuntimeError) as error:
                    if status in {"failed", "cancelled", "interrupted", "export_pending"}:
                        return self.send_data(200, {"terminal": True, "live_status": status,
                                                   "error": str(error)})
                    return self.send_data(503, {"error": str(error), "retryable": True})
            materials_match = re.fullmatch(r"/api/runs/([a-zA-Z0-9_./-]+)/materials(?:/([a-zA-Z0-9_.-]+))?", path)
            if materials_match:
                name, filename = materials_match.groups()
                if not valid_record_name(name):
                    return self.send_data(404, {"error": "run not found"})
                hidden = read_hidden_names(root)
                run = root.joinpath(*name.split("/")).resolve()
                if (name in hidden or name.split("/")[0] in hidden
                        or not run.is_relative_to(root) or not (run / "summary.json").is_file()):
                    return self.send_data(404, {"error": "run not found"})
                if filename is None:
                    return self.send_data(200, {"materials": list_materials(run)})
                try:
                    artifact = material_path(run, filename)
                    if artifact is None:
                        return self.send_data(404, {"error": "material not saved"})
                    stream = artifact.open("rb")
                except (OSError, ValueError):
                    return self.send_data(404, {"error": "material not saved"})
                with stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                    self.send_header("Content-Length", str(artifact.stat().st_size))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    shutil.copyfileobj(stream, self.wfile)
                return
            replay_match = re.fullmatch(r"/api/runs/([a-zA-Z0-9_./-]+)/replay", path)
            if replay_match:
                name = replay_match[1]
                if not valid_record_name(name):
                    return self.send_data(404, {"error": "run not found"})
                try:
                    return self.send_data(200, read_replay(root.joinpath(*name.split("/"))))
                except OSError:
                    return self.send_data(404, {"error": "replay files not found"})
                except (ValueError, KeyError, TypeError) as error:
                    return self.send_data(400, {"error": f"replay unavailable: {error}"})
            event_match = re.fullmatch(r"/api/runs/([a-zA-Z0-9_./-]+)/(events|timeline)", path)
            if event_match:
                parts = event_match[1].split("/")
                if len(parts) not in (1, 2) or not all(
                    RUN_NAME.fullmatch(part) for part in parts
                ):
                    return self.send_data(404, {"error": "run not found"})
                try:
                    query = parse_qs(parsed.query, strict_parsing=True)
                    if set(query) - {"day", "action", "actor", "offset", "limit"}:
                        raise ValueError("unknown event filter")
                    day = int(query["day"][0]) if "day" in query else None
                    action = query["action"][0] if "action" in query else None
                    actor = query["actor"][0] if "actor" in query else None
                    offset = int(query.get("offset", ["0"])[0])
                    limit = int(query.get("limit", ["50"])[0])
                    reader = read_timeline if event_match[2] == "timeline" else read_events
                    return self.send_data(200, reader(root.joinpath(*parts),
                        day=day, action=action, actor=actor, offset=offset, limit=limit))
                except (ValueError, KeyError) as error:
                    return self.send_data(400, {"error": str(error)})
                except OSError:
                    return self.send_data(404, {"error": "run not found"})
            match = re.fullmatch(r"/api/runs/([a-zA-Z0-9_./-]+)", path)
            parts = match[1].split("/") if match else []
            if parts and len(parts) <= 2 and all(RUN_NAME.fullmatch(part) for part in parts):
                run = root.joinpath(*parts)
                try:
                    return self.send_data(200, read_run_detail(run))
                except (OSError, ValueError):
                    pass
            self.send_data(404, {"error": "run not found"})

        def do_POST(self):
            if not self.allowed_host():
                return self.send_data(403, {"error": "loopback host required"})
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + self.headers.get("Host", ""):
                return self.send_data(403, {"error": "same-origin request required"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                maximum = 65536 if self.path == "/api/hidden-runs" else 4096
                if length < 1 or length > maximum:
                    raise ValueError("invalid request size")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise TypeError("request body must be an object")
                if self.path in {"/api/measurements", "/api/measurement-cancel", "/api/sensitivity"}:
                    try:
                        return self.send_data(200, measurements.post(self.path, data))
                    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                        return self.send_data(400, {"error": str(error)})
                if self.path == "/api/intervention-protocol":
                    options = {key: value for key, value in data.items() if key != "api_key"}
                    config = build_run_config(project, options, api_key="protocol-preview")
                    return self.send_data(200, describe_protocol(config))
                if self.path == "/api/experiments/cancel":
                    name = data.get("name")
                    if not valid_record_name(name) or "/" in name:
                        raise ValueError("invalid experiment name; cancel the batch as a whole")
                    try:
                        result = experiment_jobs.cancel(name)
                    except ValueError as error:
                        return self.send_data(409, {"error": str(error)})
                    return self.send_data(202, {"name": name, "status": result["status"]})
                if self.path == "/api/hidden-runs":
                    with hidden_lock:
                        hidden = hide_record_names(root, data.get("names"))
                    return self.send_data(200, {"hidden_count": len(hidden)})
                if self.path == "/api/analysis":
                    kind, name = data.get("kind"), data.get("name")
                    if kind not in {"run", "batch"} or not valid_record_name(name):
                        raise ValueError("invalid analysis target")
                    if kind == "batch" and ("/" in name or not name.startswith("batch-")):
                        raise ValueError("invalid batch target")
                    provider, model = data.get("provider"), data.get("model")
                    validate(provider, model, 1)
                    api_key = data.get("api_key")
                    if api_key is not None and (not isinstance(api_key, str)
                                                or not 1 <= len(api_key.strip()) <= 512
                                                or not api_key.isprintable()):
                        raise ValueError("invalid API key")
                    if not api_key:
                        require_key(provider)
                    target = root.joinpath(*name.split("/"))
                    if kind == "run" and not (target / "summary.json").is_file():
                        raise ValueError("run is not complete")
                    if kind == "batch" and not (target / "comparison.json").is_file():
                        raise ValueError("batch is not complete")
                    start_analysis(kind, name, provider, model,
                                   api_key.strip() if api_key else None)
                    return self.send_data(202, {"kind": kind, "name": name,
                                                "status": "running"})
                provider = data.get("provider")
                api_key = data.get("api_key")
                if api_key is not None and (not isinstance(api_key, str)
                                            or not 1 <= len(api_key.strip()) <= 512
                                            or not api_key.isprintable()):
                    raise ValueError("invalid API key")
                if api_key:
                    api_key = api_key.strip()
                if api_key and provider is None:
                    raise ValueError("API key requires a model provider")
                key_env = None
                if provider is not None:
                    model, max_calls = data.get("model"), data.get("max_model_calls")
                    validate(provider, model, max_calls)
                    if not api_key:
                        require_key(provider)
                    key_env = PROVIDERS[provider]["env"]
                    temperature = data.get("temperature", 0.2)
                    if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
                        raise ValueError("temperature must be in [0,2]")
                elif set(data) & {"model", "max_model_calls", "temperature"}:
                    raise ValueError("model settings require provider")
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                return self.send_data(400, {"error": str(error)})
            if self.path == "/api/batches":
                try:
                    plan = freeze_plan(build_batch_plan(project, data, api_key=api_key))
                    name = f"batch-{uuid.uuid4().hex[:8]}"
                    config_dir = root / "configs"
                    config_dir.mkdir(exist_ok=True)
                    plan_path = config_dir / f"{name}.json"
                    with plan_path.open("x", encoding="utf-8") as stream:
                        json.dump(plan, stream, ensure_ascii=False, indent=2)
                    command = [sys.executable, "-m", "campus_sim.cli", "batch",
                               "--plan", str(plan_path), "--output", str(root / name)]
                    spawn(command, name, key_env=key_env, api_key=api_key,
                          metadata={"conditions": plan["conditions"], "seeds": plan["seeds"],
                                    "comparison_axis": plan.get("comparison_axis", "policy"),
                                    "repetitions": plan.get("repetitions", 1),
                                    "reference_condition": plan.get("reference_condition"),
                                    "model_revision": plan.get("model_revision")})
                    return self.send_data(202, {"name": name})
                except (ValueError, KeyError, TypeError) as error:
                    return self.send_data(400, {"error": str(error)})
            if self.path != "/api/runs":
                return self.send_data(404, {"error": "not found"})
            try:
                config_data = build_run_config(project, data, api_key=api_key)
                started = datetime.now(DISPLAY_TIMEZONE)
                name, config = save_run_config(root, config_data, started)
                output = root / name
                command = [sys.executable, "-m", "campus_sim.cli", "run", "--config",
                           str(config), "--output", str(output)]
                spawn(command, name, started.timestamp(), key_env=key_env, api_key=api_key)
                self.send_data(202, {"name": name})
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
                self.send_data(400, {"error": str(error)})

    return Handler


def serve(root="runs/workbench", port=8765):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", port), create_handler(root))
    print(f"CampusSimulation: http://127.0.0.1:{port}", flush=True)
    server.serve_forever()
