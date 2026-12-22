"""Evidence-bound interpretation of completed synthetic experiments."""

import csv
import json
import re
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from .academic_integrity import summarize as summarize_integrity
from .comparison import (
    completed_gm_conditions,
    effective_configuration,
    level,
    longitudinal_transfer_comparison,
    validate_plan,
)
from .llm_roles import digest
from .models import ModelClient, _json_object_prefix
from .paired_experiments import aggregate_conditions, analyze_pairs, metric_specifications
from .repeat_plan import repetition_count
from .support_reminder import AXIS as REMINDER_AXIS
from .support_reminder import comparison_report as reminder_report
from .svo_study import AXIS as SVO_AXIS
from .svo_study import prompt_version as svo_prompt_version
from .transfer_longitudinal import AXIS as LONGITUDINAL_AXIS
from .transfer_longitudinal import METRICS as LONGITUDINAL_METRICS

PROMPT_VERSION = "experiment-analysis-v3"
METRICS = {
    "requested_rate": "求助率",
    "supported_rate": "获得支持率",
    "low_connection_7d_rate": "持续低联结率",
    "completed_wait_mean_days": "已完成服务的平均等待天数",
    "mean_stress": "末日平均压力",
    "mean_mood": "末日平均心情",
    "academic_check_in_count": "教师学业关怀次数",
    "peer_support_offer_count": "心理委员支持邀请次数",
    "professional_referral_offer_count": "专业咨询信息转介次数",
}
PROSE_NUMBER = re.compile(r"\d")


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _complete_run(path):
    summary = _json(path / "summary.json")
    if summary.get("status") == "failed_diagnostic":
        raise ValueError(f"{path.name}: failed diagnostic run cannot be analyzed")
    steps = summary.get("complete_steps")
    if type(steps) is not int or steps < 1:
        raise ValueError(f"{path.name}: run has no completed day count")
    runner = path / "runner-status.json"
    if runner.is_file():
        status = _json(runner)
        if status.get("complete_step", 0) < steps:
            raise ValueError(f"{path.name}: run is incomplete")
    return summary


def _run_metrics(summary):
    return {
        "requested_rate": summary["requested_rate"],
        "supported_rate": summary["supported_rate"],
        "low_connection_7d_rate": summary["low_connection_7d_rate"],
        "completed_wait_mean_days": summary["completed_wait_mean_days"],
        "mean_stress": summary["stress_distribution"]["mean"],
        "mean_mood": summary.get("mood_distribution", {}).get("mean"),
        "academic_check_in_count": summary.get("academic_check_in_count", 0),
        "peer_support_offer_count": summary.get("peer_support_offer_count", 0),
        "professional_referral_offer_count": summary.get("professional_referral_offer_count", 0),
    }


def _evidence(items, label, value, source, *, detail=None):
    item = {"id": f"E{len(items) + 1}", "label": label, "value": value,
            "source": source}
    if detail is not None:
        item["detail"] = detail
    items.append(item)
    return item


def _days(path, steps):
    with (path / "daily_metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != steps or [int(row["day"]) for row in rows] != list(range(1, steps + 1)):
        raise ValueError(f"{path.name}: daily metrics do not cover completed days")
    return rows


def _trajectories(path, steps, items, *, transfer_targets=()):
    events_path = path / "events.jsonl"
    by_actor = defaultdict(list)
    transfer_examples = defaultdict(list)
    with events_path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["actor"].startswith("s") and event["action"] in {
                "student_state", "attend", "course_absence", "peer", "request",
                "accept_support", "peer_response", "outreach_information",
                "academic_check_in", "peer_support_offer", "referral_information",
                "committee_check_in"
            }:
                by_actor[event["actor"]].append(event)
            if transfer_targets and (event["actor"] in transfer_targets
                                     or event["detail"].get("partner") in transfer_targets):
                pair = event["action"], event["status"]
                if (pair in {("transfer_exchange", "completed"), ("transfer_response", "declined"),
                             ("relationship_formed", "completed"), ("relationship_estranged", "completed")}
                        and len(transfer_examples[pair]) < 2):
                    transfer_examples[pair].append(event)
    for pair, examples in transfer_examples.items():
        labels = {"transfer_exchange": "完成融入交流", "transfer_response": "婉拒融入邀请",
                  "relationship_formed": "建立稳定联结", "relationship_estranged": "稳定联结疏远"}
        _evidence(items, labels[pair[0]] + "示例", examples, "events.jsonl")
    profiles_path = path / "trajectory_profiles.jsonl"
    with profiles_path.open(encoding="utf-8") as stream:
        profiles = [json.loads(line) for line in stream]
    if len(profiles) != len(by_actor) or len({p["student_id"] for p in profiles}) != len(profiles):
        raise ValueError(f"{path.name}: trajectory profiles disagree with events")
    selected = []
    states = {}
    for actor, events in by_actor.items():
        snapshots = [e for e in events if e["action"] == "student_state"]
        if snapshots:
            states[actor] = snapshots
    if states:
        rising = max(states, key=lambda actor: states[actor][-1]["detail"]["stress"] -
                     states[actor][0]["detail"]["stress"])
        falling = min(states, key=lambda actor: states[actor][-1]["detail"]["stress"] -
                      states[actor][0]["detail"]["stress"])
        for actor in (rising, falling):
            if actor not in selected:
                selected.append(actor)
    for kind in ("persistent_absence", "repeated_help_attempts", "no_social_contact",
                 "mixed_or_connected", "insufficient_observation"):
        candidate = next((p for p in profiles if p["trajectory_type"] == kind
                          and p["student_id"] not in selected), None)
        if candidate:
            selected.append(candidate["student_id"])
    for actor in selected[:6]:
        events = by_actor[actor]
        profile = next(p for p in profiles if p["student_id"] == actor)
        snapshots = [e for e in events if e["action"] == "student_state"]
        actions = [{"day": e["day"], "action": e["action"], "status": e["status"]}
                   for e in events if e["action"] != "student_state"]
        detail = {"student": actor, "trajectory_type": profile["trajectory_type"],
                  "isolation_status": profile["isolation_status"],
                  "actions": actions[:24], "action_count": len(actions),
                  "snapshot_days": len(snapshots), "complete_days": steps}
        if snapshots:
            detail["first_state"] = {"day": snapshots[0]["day"], **{
                key: snapshots[0]["detail"].get(key) for key in ("stress", "mood", "connection")}}
            detail["last_state"] = {"day": snapshots[-1]["day"], **{
                key: snapshots[-1]["detail"].get(key) for key in ("stress", "mood", "connection")}}
        _evidence(items, f"学生 {actor} 的轨迹片段", detail, "trajectory_profiles.jsonl + events.jsonl")


def _role_examples(path, items):
    labels = {"bullying_model_decision": "欺凌教师专项模型决策实例", "social_model_decision": "学生社交专项模型决策实例",
              "family_model_decision": "家庭经济压力专项模型决策实例",
              "romantic_response_model_decision": "恋爱兴趣回应专项模型决策实例",
              "romantic_coping_model_decision": "被拒绝后应对专项模型决策实例",
              "refusal_teacher_model_decision": "拒学教师专项模型决策实例",
              "refusal_peer_model_decision": "拒学联结邀请回应模型决策实例",
              "refusal_avoid_model_decision": "拒学回避专项模型决策实例",
              "peer_pressure_model_decision": "同伴压力专项模型决策实例",
              "rumor_model_decision": "流言专项模型决策实例",
              "teacher_review": "教师学业关怀实例",
              "committee_check_in": "心理委员支持实例",
              "professional_referral_offer": "专业咨询信息转介实例"}
    selected = set()
    with (path / "events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            action = event["action"]
            if action not in labels or action in selected:
                continue
            target = event.get("detail", {}).get("student_id")
            if target is None:
                continue
            _evidence(items, labels[action], {"day": event["day"],
                       "actor": event["actor"], "student_id": target,
                       "status": event["status"], "detail": event["detail"]},
                      "events.jsonl")
            selected.add(action)
            if len(selected) == len(labels):
                break


def run_evidence(path):
    path = Path(path)
    summary = _complete_run(path)
    steps = summary["complete_steps"]
    rows = _days(path, steps)
    if summary["requested_count"] / summary["n_students"] != summary["requested_rate"]:
        raise ValueError("request rate disagrees with its numerator")
    if summary["supported_count"] / summary["n_students"] != summary["supported_rate"]:
        raise ValueError("support rate disagrees with its numerator")
    if sum(summary["trajectory_profiles"]["trajectory_type_counts"].values()) != summary["n_students"]:
        raise ValueError("trajectory profile counts disagree with student count")
    for field, value in (("mean_stress", summary["stress_distribution"]["mean"]),
                         ("mean_mood", summary.get("mood_distribution", {}).get("mean"))):
        if value is not None and rows[-1].get(field) not in (None, "") and abs(
                float(rows[-1][field]) - value) > 0.00001:
            raise ValueError(f"last daily {field} disagrees with summary")
    items = []
    for key, value in _run_metrics(summary).items():
        if value is not None:
            _evidence(items, METRICS[key], round(value, 6), "summary.json")
    for field, label in (("mean_stress", "平均压力"), ("mean_mood", "平均心情")):
        values = [float(row[field]) for row in rows if row.get(field) not in (None, "")]
        if len(values) != steps:
            continue
        _evidence(items, f"逐日{label}首末变化", {
            "first_day": 1, "first": values[0], "last_day": steps,
            "last": values[-1], "delta": round(values[-1] - values[0], 6)},
            "daily_metrics.csv")
        if len(values) > 1:
            index = max(range(1, steps), key=lambda i: abs(values[i] - values[i - 1]))
            _evidence(items, f"逐日{label}最大相邻变化", {
                "from_day": index, "to_day": index + 1,
                "delta": round(values[index] - values[index - 1], 6)},
                "daily_metrics.csv")
    _evidence(items, "轨迹分型人数", summary["trajectory_profiles"]["trajectory_type_counts"],
              "summary.json")
    if network := summary.get("network"):
        _evidence(items, "人口与联系结构", {key: network.get(key) for key in (
            "settings", "class_size", "opportunity_edges", "cross_class_edges", "isolated_students",
            "formed_events", "estranged_events", "initial_network_source")}, "summary.json")
        _evidence(items, "按人设模板分组的行动记录分布", network["persona_action_distributions"], "summary.json")
        _evidence(items, "已有经历下的求助机会与选择", network["memory_conditioned_requests"], "summary.json")
        _evidence(items, "有互动依据的关系变化示例", network["transitions"][:12], "summary.json")
    _trajectories(path, steps, items, transfer_targets=summary.get("transfer_integration", {}).get("targets", ()))
    if summary.get("teacher_count", 0):
        _role_examples(path, items)
    if social := summary.get("social_competition"):
        _evidence(items, "模拟社会价值取向均值", round(social["svo_prosociality_mean"], 6),
                  "summary.json")
        for name, label in (("cooperation_rate", "合作率"),
                            ("competition_rate", "竞争率"),
                            ("malicious_competition_rate", "恶性竞争率")):
            _evidence(items, label, round(social[name], 6), "summary.json")
        _evidence(items, "逐日社交行为与心理状态", social["daily_trajectory"], "summary.json")
        _evidence(items, "班级选举结果", social["elections"], "summary.json")
    if bullying := summary.get("school_bullying"):
        _evidence(items, "受欺凌学生与教师干预策略", {
            "target_ids": bullying["target_ids"],
            "teacher_strategy": bullying["teacher_strategy"]}, "summary.json")
        _evidence(items, "欺凌事件和教师干预次数", {
            "incidents": bullying["incident_count"],
            "interventions": bullying["intervention_count"]}, "summary.json")
        _evidence(items, "受欺凌学生心理指标首末变化", bullying["target_metrics"],
                  "summary.json")
        _evidence(items, "受欺凌学生逐日心理轨迹", bullying["daily_trajectory"],
                  "summary.json")
        for student_id in bullying["target_ids"][:2]:
            _evidence(items, f"合成学生 {student_id} 逐日心理轨迹",
                      bullying["target_trajectories"][student_id], "summary.json")
    if family := summary.get("family_economic_pressure"):
        _evidence(items, "家庭经济压力强度与合成社交选择", {
            "level": family["level"], "choice_counts": family["choice_counts"],
            "choice_rates": family["choice_rates"]}, "summary.json")
        _evidence(items, "自尊和社会比较的初始与结束状态",
                  family["state_metrics"], "summary.json")
        _evidence(items, "逐日家庭压力、社交选择与心理状态",
                  family["daily_trajectory"], "summary.json")
        for student_id in sorted(family["student_trajectories"])[:2]:
            _evidence(items, f"合成学生 {student_id} 家庭压力逐日轨迹",
                      family["student_trajectories"][student_id], "summary.json")
    if romance := summary.get("romantic_rejection"):
        _evidence(items, "兴趣表达、接受与拒绝", {
            "eligible_count": romance["eligible_count"],
            "accepted_count": romance["accepted_count"],
            "rejected_count": romance["rejected_count"],
            "rejection_rate": romance["rejection_rate"]}, "summary.json")
        _evidence(items, "拒绝后应对方式", romance["coping_counts"], "summary.json")
        _evidence(items, "拒绝敏感性分组与模型状态", romance["sensitivity_groups"],
                  "summary.json")
        _evidence(items, "自尊和正负情绪的初始与结束状态",
                  romance["state_metrics"], "summary.json")
        _evidence(items, "逐日回应与心理状态", romance["daily_trajectory"],
                  "summary.json")
        for student_id in sorted(romance["student_trajectories"])[:2]:
            _evidence(items, f"合成学生 {student_id} 拒绝场景逐日轨迹",
                      romance["student_trajectories"][student_id], "summary.json")
    if refusal := summary.get("school_refusal"):
        _evidence(items, "课程机会、主动回避与实际缺课", {
            key: refusal[key] for key in ("course_opportunities", "avoidance_choices",
                                     "avoidance_rate", "observed_absences", "absence_rate",
                                     "repeated_avoidance_students")}, "summary.json")
        _evidence(items, "教师关怀及同伴联结邀请", {
            key: refusal[key] for key in ("strategy", "intervention_count",
                                     "peer_offer_count", "peer_offer_accepted_count")},
                  "summary.json")
        _evidence(items, "社交焦虑、低心情与压力的模型状态变化",
                  refusal["state_metrics"], "summary.json")
        _evidence(items, "拒学形成与干预的逐日轨迹",
                  refusal["daily_trajectory"], "summary.json")
        for student_id in sorted(refusal["student_trajectories"])[:2]:
            _evidence(items, f"合成学生 {student_id} 拒学场景逐日轨迹",
                      refusal["student_trajectories"][student_id], "summary.json")
    if pressure := summary.get("peer_pressure"):
        _evidence(items, "同伴压力暴露及行为比例", {
            "level": pressure["level"], "exposed_count": pressure["exposed_count"],
            "choice_counts": pressure["choice_counts"],
            "choice_rates": pressure["choice_rates"]}, "summary.json")
        _evidence(items, "负面评价担忧、自尊与压力的模型状态变化",
                  pressure["state_metrics"], "summary.json")
        _evidence(items, "逐日同伴压力与选择", pressure["daily_trajectory"], "summary.json")
        for student_id in sorted(pressure["student_trajectories"])[:2]:
            _evidence(items, f"合成学生 {student_id} 同伴压力逐日轨迹",
                      pressure["student_trajectories"][student_id], "summary.json")
    if rumor := summary.get("rumor_spread"):
        _evidence(items, "匿名流言的传播范围与回应", {
            key: rumor[key] for key in ("level", "unique_reach", "unique_reach_rate",
                                   "transmission_count", "response_counts")}, "summary.json")
        _evidence(items, "流言场景全体与目标学生的合成心理状态变化", {
            "all": rumor["state_metrics"], "targets": rumor["target_metrics"]},
            "summary.json")
        _evidence(items, "流言传播与心理状态逐日轨迹",
                  rumor["daily_trajectory"], "summary.json")
        _evidence(items, "流言传播边示例", rumor["transmission_examples"],
                  "summary.json")
        for student_id in sorted(rumor["student_trajectories"])[:2]:
            _evidence(items, f"合成学生 {student_id} 流言场景逐日轨迹",
                      rumor["student_trajectories"][student_id], "summary.json")
    if integrity := summary.get("academic_integrity"):
        with (path / "events.jsonl").open(encoding="utf-8") as stream:
            integrity_events = [row for line in stream if (row := json.loads(line))["action"].startswith("integrity_")]
        if summarize_integrity(integrity_events, steps) != integrity:
            raise ValueError("academic integrity metrics disagree with recorded events")
        _evidence(items, "诚信干预的选择和活动完成统计", {
            key: value for key, value in integrity.items() if key != "daily_trajectory"
        }, "summary.json")
        _evidence(items, "逐次评估的作弊、提交与合规求助", integrity["daily_trajectory"], "summary.json")
        examples = {}
        for row in integrity_events:
            if row["action"] == "integrity_choice" and row["detail"]["phase"] == "post_intervention":
                examples.setdefault(row["status"], row)
        if examples:
            _evidence(items, "对应不同选择的决策输入及评分示例", list(examples.values()), "events.jsonl")
    if classroom := summary.get("discipline"):
        _evidence(items, "纪律干预后续违纪、出勤与教师信任", {
            key: value for key, value in classroom.items() if key != "daily_trajectory"
        }, "summary.json")
        _evidence(items, "纪律处理后逐日行为观察及信任",
                  classroom["daily_trajectory"], "summary.json")
    if bias := summary.get("intergroup_bias"):
        _evidence(items, "群际干预的匹配测量结果", {
            key: value for key, value in bias.items() if key != "daily_trajectory"
        }, "summary.json")
        _evidence(items, "群际接纳差、选择性排斥与联结的逐日测量",
                  bias["daily_trajectory"], "summary.json")
    if transfer := summary.get("transfer_integration"):
        _evidence(items, "目标学生融入结果与课程参与", {
            key: value for key, value in transfer.items() if key != "daily_trajectory"
        }, "summary.json")
        _evidence(items, "目标学生逐日稳定联结和归属感", transfer["daily_trajectory"], "summary.json")
    if longitudinal := summary.get(LONGITUDINAL_AXIS):
        for key, label in LONGITUDINAL_METRICS.items():
            if longitudinal["metrics"][key] is not None:
                _evidence(items, label, longitudinal["metrics"][key], "summary.json")
        _evidence(items, "各阶段的跨班关系留存与按已发生接触定义的描述性分组", {
            "stages": longitudinal["stages"], "tie_retention": longitudinal["tie_retention"],
            "exposure_groups": longitudinal["exposure_groups"],
        }, "summary.json")
    return {"kind": "run", "name": path.name, "metadata": {
        key: summary.get(key) for key in ("condition", "seed", "driver", "specialized_driver",
                                          "specialized_decision_prompt", "model_provider",
                                          "model_id", "model_base_url", "model_enable_thinking",
                                          "scenario_git", "config_sha256",
                                          "n_students", "n_staff", "complete_steps",
                                          "class_count", "teacher_count",
                                          "committee_count", "scenario",
                                          "competition_intervention",
                                          "bullying_teacher_strategy", "family_pressure_level",
                                          "romantic_rejection_probability",
                                          "school_refusal_strategy", "peer_pressure_level",
                                          "rumor_spread_level", "transfer_integration_strategy", "intergroup_bias_strategy", "discipline_strategy", "academic_integrity_strategy")},
        "evidence": items}


def _bullying_measure(summary, key):
    bullying = summary["school_bullying"]
    return (bullying["incident_count"] if key == "incident_count" else
            bullying["target_metrics"][key]["mean_change"])


def _family_measure(summary, key):
    family = summary["family_economic_pressure"]
    return (family["choice_rates"][key] if key in family["choice_rates"] else
            family["state_metrics"][key]["mean_change"])


def _romantic_measure(summary, key):
    romance = summary["romantic_rejection"]
    return (romance[key] if key in {"rejection_rate", "rejected_count"} else
            romance["state_metrics"][key]["mean_change"])


def _school_refusal_measure(summary, key):
    scene = summary["school_refusal"]
    return (scene[key] if key.endswith("_rate") else
            scene["state_metrics"][key]["mean_change"])


def _peer_pressure_measure(summary, key):
    scene = summary["peer_pressure"]
    return (scene["choice_rates"][key] if key in scene["choice_rates"] else
            scene["state_metrics"][key]["mean_change"])


def _rumor_measure(summary, key):
    scene = summary["rumor_spread"]
    return (scene[key] if key in {"unique_reach_rate", "transmission_count"} else
            scene["state_metrics"][key]["mean_change"])


def batch_evidence(path, plan_path, *, include_pairs=False):
    path = Path(path)
    plan = _json(Path(plan_path))
    comparison_axis = plan.get("comparison_axis", "policy")
    gm_comparison = validate_plan(plan)
    summaries = {}
    by_name = {}
    recorded_versions = None
    initial_by_seed = {}
    repetitions = repetition_count(plan)
    base = None
    gm_runs, gm_protocol = [], None
    for item in plan["runs"]:
        summary = _complete_run(path / item["name"])
        config = item["config"]
        if summary.get("specialized_driver", "rule") != config.get("specialized_driver", "rule"):
            raise ValueError("batch specialized driver disagrees with planned configuration")
        if summary.get(SVO_AXIS) != config.get(SVO_AXIS):
            raise ValueError("batch SVO mode disagrees with planned configuration")
        identity = (level(config, comparison_axis), config["seed"], item.get("repetition", 1))
        if (identity in summaries or summary["condition"] != config["condition"]
                or summary["seed"] != identity[1]):
            raise ValueError("batch run identity mismatch")
        if summary["complete_steps"] != config["end"]:
            raise ValueError("batch run observation window mismatch")
        if config.get(LONGITUDINAL_AXIS, False) != isinstance(summary.get(LONGITUDINAL_AXIS), dict):
            raise ValueError("batch summary disagrees with the longitudinal stage schedule")
        checked_gm = completed_gm_conditions(path / item["name"], config, summary, plan.get("gm_protocol"),
                                             require_manifest=comparison_axis == "game_master")
        gm_runs.append({"name": item["name"], **checked_gm})
        if checked_gm["protocol"] is not None:
            if gm_protocol is not None and checked_gm["protocol"] != gm_protocol:
                raise ValueError("batch GM protocol versions differ")
            gm_protocol = checked_gm["protocol"]
        if (summary["n_students"] != config["n_students"]
                or summary["n_staff"] != config["n_staff"]
                or summary.get("driver", "rule") != config.get("driver", "rule")
                or summary.get("scenario", "support_access")
                != config.get("scenario", "support_access")
                or summary.get("competition_intervention", "none")
                != config.get("competition_intervention", "none")
                or summary.get("school_bullying", {}).get("teacher_strategy", "none")
                != config.get("bullying_teacher_strategy", "none")
                or summary.get("family_pressure_level", 0.5)
                != config.get("family_pressure_level", 0.5)
                or summary.get("romantic_rejection_probability", 0.5)
                != config.get("romantic_rejection_probability", 0.5)
                or summary.get("school_refusal_strategy", "none")
                != config.get("school_refusal_strategy", "none")
                or summary.get("peer_pressure_level", 0.5)
                != config.get("peer_pressure_level", 0.5)
                or summary.get("rumor_spread_level", 0.5)
                != config.get("rumor_spread_level", 0.5)
                or summary.get("transfer_integration_strategy", "orientation")
                != config.get("transfer_integration_strategy", "orientation")
                or summary.get("intergroup_bias_strategy", "same_group_contact")
                != config.get("intergroup_bias_strategy", "same_group_contact")
                or summary.get("discipline_strategy", "record_only")
                != config.get("discipline_strategy", "record_only")
                or summary.get("academic_integrity_strategy", "rules_only")
                != config.get("academic_integrity_strategy", "rules_only")):
            raise ValueError("batch summary disagrees with planned configuration")
        comparable = {key: config.get(key) for key in ("n_students", "n_staff", "end",
                      "capacity", "open_every", "access_barrier", "outreach_day",
                      "periods_per_day", "driver", "model_provider", "model_id",
                      "model_base_url", "model_enable_thinking",
                      "scenario", "competition_intervention",
                      "bullying_teacher_strategy", "family_pressure_level",
                      "romantic_rejection_probability", "school_refusal_strategy",
                      "peer_pressure_level", "rumor_spread_level")}
        comparable["transfer_integration_strategy"] = config.get("transfer_integration_strategy", "orientation")
        comparable["intergroup_bias_strategy"] = config.get("intergroup_bias_strategy", "same_group_contact")
        comparable["discipline_strategy"] = config.get("discipline_strategy", "record_only")
        comparable["academic_integrity_strategy"] = config.get("academic_integrity_strategy", "rules_only")
        if comparison_axis == "academic_integrity":
            comparable.pop("academic_integrity_strategy")
            comparable["condition"] = config["condition"]
        if comparison_axis == "discipline":
            comparable.pop("discipline_strategy")
            comparable["condition"] = config["condition"]
        if comparison_axis == "intergroup_bias":
            comparable.pop("intergroup_bias_strategy")
            comparable["condition"] = config["condition"]
        if comparison_axis in {"transfer_integration", LONGITUDINAL_AXIS}:
            comparable.pop("transfer_integration_strategy")
            comparable["condition"] = config["condition"]
        if comparison_axis == "bullying_teacher":
            comparable.pop("bullying_teacher_strategy")
            comparable["condition"] = config["condition"]
        if comparison_axis == "family_pressure":
            comparable.pop("family_pressure_level")
            comparable["condition"] = config["condition"]
        if comparison_axis == "romantic_rejection":
            comparable.pop("romantic_rejection_probability")
            comparable["condition"] = config["condition"]
        if comparison_axis == "school_refusal":
            comparable.pop("school_refusal_strategy")
            comparable["condition"] = config["condition"]
        if comparison_axis == "peer_pressure":
            comparable.pop("peer_pressure_level")
            comparable["condition"] = config["condition"]
        if comparison_axis == "rumor_spread":
            comparable.pop("rumor_spread_level")
            comparable["condition"] = config["condition"]
        comparable["scenario_git"] = summary.get("scenario_git")
        comparable["class_size"] = config.get("class_size", 5)
        comparable["network_config"] = config.get("network_config", {})
        comparable["mechanism_parameters"] = config.get("mechanism_parameters", {})
        comparable["specialized_driver"] = config.get("specialized_driver", "rule")
        comparable["social_decision_prompt"] = summary.get("social_decision_prompt")
        comparable["specialized_decision_prompt"] = summary.get("specialized_decision_prompt", summary.get("social_decision_prompt"))
        if (comparison_axis == SVO_AXIS
                and comparable.pop("specialized_decision_prompt") != svo_prompt_version(
                    config[SVO_AXIS], config.get("svo_setting"))):
            raise ValueError("batch SVO planning prompt disagrees with its arm")
        if comparison_axis == "game_master":
            comparable["condition"] = config["condition"]
        else:
            comparable["gm_conditions"] = checked_gm["configuration"]
            comparable["gm_protocol"] = checked_gm["protocol"]
        if base is None:
            base = comparable
        elif comparable != base:
            raise ValueError("batch runs have incomparable configurations or code versions")
        manifest_path = path / item["name"] / "runner.json"
        if repetitions > 1 or manifest_path.is_file():
            manifest = _json(manifest_path)
            captured = manifest["contract"]["configuration"]["plugins"]["campus"]
            if effective_configuration(captured) != effective_configuration(config):
                raise ValueError("repeated run captured configuration differs from its plan")
            release = manifest["contract"]["release"]
            versions = {key: release.get(key) for key in (
                "scenario_git", "scenario_source_sha256", "society0_git", "student_persona_version",
                "student_expression_version", "student_decision_prompt", "social_decision_prompt",
                "specialized_decision_prompt")}
            if (comparison_axis == SVO_AXIS
                    and versions.pop("specialized_decision_prompt") != svo_prompt_version(
                        config[SVO_AXIS], config.get("svo_setting"))):
                raise ValueError("captured SVO planning prompt disagrees with its arm")
            if recorded_versions is not None and recorded_versions != versions:
                raise ValueError("repeated run code or prompt versions differ")
            recorded_versions = versions
            initial_path = path / item["name"] / "initial_state.json"
            if repetitions > 1 or initial_path.is_file():
                initial = _json(initial_path)
                if config["seed"] in initial_by_seed and initial_by_seed[config["seed"]] != initial:
                    raise ValueError("repeated comparison initial populations differ (initial states mismatch)")
                initial_by_seed[config["seed"]] = initial
        summaries[identity] = summary
        by_name[item["name"]] = summary
    if set(summaries) != {(condition, seed, repetition) for condition in plan["conditions"]
                         for seed in plan["seeds"] for repetition in range(1, repetitions + 1)}:
        raise ValueError("batch plan and completed runs differ")
    if repetitions > 1 or "reference_condition" in plan or include_pairs:
        reminder = reminder_report(path, plan, by_name) if comparison_axis == REMINDER_AXIS else None
        statistics = analyze_pairs(plan, by_name)
        statistics["provenance"] = {
            "model_revision": plan.get("model_revision"), "captured_versions": recorded_versions,
            "action_model": {key: base.get(key) for key in (
                "model_provider", "model_id", "model_base_url", "model_enable_thinking")},
            "action_parameters": {key: plan["runs"][0]["config"].get(key) for key in (
                "model_temperature", "max_model_calls")},
            "game_master": {"conditions": gm_comparison.get("gm_conditions"), "protocol": gm_protocol},
            "parameter_fingerprints": [{"name": item["name"],
                                       "configuration_sha256": digest(item["config"])} for item in plan["runs"]]}
        statistics["notes"].append("模型修订标记由用户记录，部署中的实际权重版本需由模型服务提供方确认。")
        if reminder is not None:
            statistics["notes"].append("期初队列来自已核验的共同检查点。未获支持的等待累计到观察期末，后续新请求按请求逐次统计。")
        if comparison_axis == LONGITUDINAL_AXIS:
            statistics["notes"].append("配对按预先固定的新生名单和迎新方案进行。按实际活动与交流形成的触达分组，以及第 14 天已建立的关系留存率，用于描述轨迹。")
        items = []
        labels = {key: label for key, label, _ in metric_specifications(
            plan["runs"][0]["config"].get("scenario", "support_access"), comparison_axis,
            plan["runs"][0]["config"].get("svo_setting"))}
        for condition, aggregate in aggregate_conditions(plan, by_name).items():
            for key, label in labels.items():
                value = aggregate[key]
                if value["mean"] is not None:
                    _evidence(items, f"{condition}：{label}种子等权均值", value,
                              "population-seed means of completed run summary.json")
        reference = statistics["reference_condition"]
        reference_description = {
            ("bullying_teacher", "none"): "相对无干预（none）",
            ("family_pressure", "0.00"): "相对无额外压力（0.00）",
            ("transfer_integration", "orientation"): "相对常规迎新",
            (LONGITUDINAL_AXIS, "orientation"): "相对常规迎新",
            ("intergroup_bias", "same_group_contact"): "相对常规同组交流",
            ("discipline", "record_only"): "相对仅记录",
            ("academic_integrity", "rules_only"): "相对常规规则说明",
            (REMINDER_AXIS, "none"): "相对延续原安排",
        }.get((comparison_axis, reference), f"相对 {reference}")
        for comparison in statistics["comparisons"]:
            explicit_reference = comparison.get("reference_condition")
            description = ("相对随机提醒" if explicit_reference == "random_waiting" else
                           f"相对 {explicit_reference}" if explicit_reference else reference_description)
            for metric in comparison["metrics"]:
                value = {key: metric[key] for key in (
                    "mean_difference", "n_requested_pairs", "n_valid_pairs", "n_valid_seeds",
                    "by_seed", "directions", "seed_directions", "confidence_interval")}
                _evidence(items, f"{comparison['condition']} {description}：{metric['label']}同种子配对差",
                          value, "matched run summary.json", detail={"pairs": metric["paired"][:2],
                          "selection": "first two matched executions illustrate sources; full statistics use all pairs"})
        for condition in plan["conditions"]:
            example = next(item for item in plan["runs"] if level(item["config"], comparison_axis) == condition
                           and item["config"]["seed"] == plan["seeds"][0] and item.get("repetition", 1) == 1)
            examples = []
            example_summary = by_name[example["name"]]
            _trajectories(path / example["name"], example_summary["complete_steps"], examples,
                          transfer_targets=example_summary.get("transfer_integration", {}).get("targets", ()))
            for example_evidence in examples[:2]:
                _evidence(items, f"{condition}：代表性轨迹", example_evidence["value"],
                          f"{example['name']}/events.jsonl", detail={"seed": plan["seeds"][0], "repetition": 1,
                          "selection": "illustrative only; not a group estimate"})
        return {"kind": "batch", "name": path.name, "metadata": {
            "conditions": plan["conditions"], "seeds": plan["seeds"], "repetitions": repetitions,
            "reference_condition": statistics["reference_condition"], "model_revision": plan.get("model_revision"),
            "measurement_method": statistics["method"], "statistical_notes": statistics["notes"],
            "captured_versions": recorded_versions, "comparison_axis": comparison_axis,
            "gm_comparison": {**gm_comparison, "protocol": gm_protocol, "runs": gm_runs},
            "run_count": len(by_name), "shared_config": base}, "evidence": items,
            **({"paired_analysis": statistics} if include_pairs else {}),
            **({"support_reminder_comparison": reminder} if reminder is not None and include_pairs else {}),
            **({"transfer_longitudinal_comparison": longitudinal_transfer_comparison(plan, by_name)}
               if comparison_axis == LONGITUDINAL_AXIS and include_pairs else {})}
    summaries = {(condition, seed): value for (condition, seed, _), value in summaries.items()}
    items = []
    for condition in plan["conditions"]:
        for metric, label in METRICS.items():
            values = [_run_metrics(summaries[condition, seed])[metric] for seed in plan["seeds"]]
            if all(value is not None for value in values):
                _evidence(items, f"{condition}：{label}均值", round(sum(values) / len(values), 6),
                          "batch run summary.json", detail={"by_seed": dict(zip(plan["seeds"], values))})
                reference = ("off" if comparison_axis == "game_master" else
                             "baseline" if "baseline" in plan["conditions"] else plan["conditions"][0])
                if condition != reference and reference in plan["conditions"]:
                    deltas = {seed: round(_run_metrics(summaries[condition, seed])[metric] -
                                          _run_metrics(summaries[reference, seed])[metric], 6)
                              for seed in plan["seeds"]
                              if _run_metrics(summaries[reference, seed])[metric] is not None}
                    if len(deltas) == len(plan["seeds"]):
                        _evidence(items, f"{condition} 相对 {reference}：{label}同种子配对差", {
                            "mean": round(sum(deltas.values()) / len(deltas), 6),
                            "by_seed": deltas,
                            "n_pairs": len(deltas),
                            "range": [min(deltas.values()), max(deltas.values())],
                            "direction_counts": {
                                "positive": sum(value > 0 for value in deltas.values()),
                                "zero": sum(value == 0 for value in deltas.values()),
                                "negative": sum(value < 0 for value in deltas.values())}},
                            "batch run summary.json")
        if base.get("scenario") == "social_competition":
            for key, label in (("cooperation_rate", "合作率"),
                               ("competition_rate", "竞争率"),
                               ("malicious_competition_rate", "恶性竞争率")):
                values = [summaries[condition, seed]["social_competition"][key]
                          for seed in plan["seeds"]]
                _evidence(items, f"{condition}：{label}均值", round(sum(values) / len(values), 6),
                          "batch run summary.json",
                          detail={"by_seed": dict(zip(plan["seeds"], values))})
        if base.get("scenario") == "school_bullying":
            for key, label in (("incident_count", "欺凌事件次数"),
                               ("intervention_count", "教师干预次数")):
                values = [summaries[condition, seed]["school_bullying"][key]
                          for seed in plan["seeds"]]
                _evidence(items, f"{condition}：{label}均值",
                          round(sum(values) / len(values), 6), "batch run summary.json",
                          detail={"by_seed": dict(zip(plan["seeds"], values))})
            for key, label in (("self_esteem", "自尊"), ("safety", "安全感"),
                               ("belonging", "归属感")):
                values = [summaries[condition, seed]["school_bullying"]
                          ["target_metrics"][key]["mean_change"] for seed in plan["seeds"]]
                _evidence(items, f"{condition}：受欺凌学生{label}平均变化",
                          round(sum(values) / len(values), 6), "batch run summary.json",
                          detail={"by_seed": dict(zip(plan["seeds"], values))})
            if (comparison_axis == "bullying_teacher" and condition != "none"
                    and "none" in plan["conditions"]):
                for key, label in (("incident_count", "欺凌事件次数"),
                                   ("self_esteem", "自尊变化"),
                                   ("safety", "安全感变化"),
                                   ("belonging", "归属感变化")):
                    deltas = {seed: round(
                        _bullying_measure(summaries[condition, seed], key)
                        - _bullying_measure(summaries["none", seed], key), 6)
                              for seed in plan["seeds"]}
                    _evidence(items, f"{condition} 相对无干预：{label}同种子配对差",
                              {"mean": round(sum(deltas.values()) / len(deltas), 6),
                               "by_seed": deltas}, "batch run summary.json")
        if base.get("scenario") == "family_economic_pressure":
            _evidence(items, f"{condition} / seed {plan['seeds'][0]}：逐日家庭压力与社交选择",
                      summaries[condition, plan["seeds"][0]]["family_economic_pressure"]
                      ["daily_trajectory"], "batch run summary.json",
                      detail={"selection": "first shared seed; illustrative, not a group estimate"})
            for key, label in (("connect", "主动联结率"), ("withdraw", "社交退缩率"),
                               ("status_compete", "地位竞争率")):
                values = [summaries[condition, seed]["family_economic_pressure"]
                          ["choice_rates"][key] for seed in plan["seeds"]]
                _evidence(items, f"{condition}：{label}均值",
                          round(sum(values) / len(values), 6), "batch run summary.json",
                          detail={"by_seed": dict(zip(plan["seeds"], values))})
            for key, label in (("self_esteem", "自尊"),
                               ("social_comparison", "社会比较")):
                values = [summaries[condition, seed]["family_economic_pressure"]
                          ["state_metrics"][key]["mean_change"] for seed in plan["seeds"]]
                _evidence(items, f"{condition}：合成{label}平均变化",
                          round(sum(values) / len(values), 6), "batch run summary.json",
                          detail={"by_seed": dict(zip(plan["seeds"], values))})
            if (comparison_axis == "policy" and condition != "baseline"
                    and "baseline" in plan["conditions"]):
                for key, label in (("connect", "主动联结率"),
                                   ("withdraw", "社交退缩率"),
                                   ("self_esteem", "自尊平均变化"),
                                   ("social_comparison", "社会比较平均变化")):
                    deltas = {seed: round(_family_measure(summaries[condition, seed], key) -
                                          _family_measure(summaries["baseline", seed], key), 6)
                              for seed in plan["seeds"]}
                    _evidence(items, f"{condition} 相对 baseline：{label}同种子配对差",
                              {"mean": round(sum(deltas.values()) / len(deltas), 6),
                               "by_seed": deltas}, "batch run summary.json")
            if (comparison_axis == "family_pressure" and condition != "0.00"
                    and "0.00" in plan["conditions"]):
                for key, label in (("connect", "主动联结率"),
                                   ("withdraw", "社交退缩率"),
                                   ("self_esteem", "自尊平均变化"),
                                   ("social_comparison", "社会比较平均变化")):
                    deltas = {seed: round(_family_measure(summaries[condition, seed], key) -
                                          _family_measure(summaries["0.00", seed], key), 6)
                              for seed in plan["seeds"]}
                    _evidence(items, f"{condition} 相对无额外压力：{label}同种子配对差",
                              {"mean": round(sum(deltas.values()) / len(deltas), 6),
                               "by_seed": deltas}, "batch run summary.json")
        if base.get("scenario") == "romantic_rejection":
            _evidence(items, f"{condition} / seed {plan['seeds'][0]}：逐日拒绝与情绪",
                      summaries[condition, plan["seeds"][0]]["romantic_rejection"]
                      ["daily_trajectory"], "batch run summary.json",
                      detail={"selection": "first shared seed; illustrative, not a group estimate"})
            for key, label in (("rejection_rate", "拒绝率"),
                               ("self_esteem", "自尊变化"),
                               ("positive_affect", "积极情绪变化"),
                               ("negative_affect", "消极情绪变化")):
                values = [_romantic_measure(summaries[condition, seed], key)
                          for seed in plan["seeds"]]
                _evidence(items, f"{condition}：{label}均值",
                          round(sum(values) / len(values), 6), "batch run summary.json",
                          detail={"by_seed": dict(zip(plan["seeds"], values))})
            reference = ("0.00" if comparison_axis == "romantic_rejection" else "baseline")
            if condition != reference and reference in plan["conditions"]:
                for key, label in (("rejection_rate", "拒绝率"),
                                   ("self_esteem", "自尊变化"),
                                   ("positive_affect", "积极情绪变化"),
                                   ("negative_affect", "消极情绪变化")):
                    deltas = {seed: round(_romantic_measure(summaries[condition, seed], key) -
                                          _romantic_measure(summaries[reference, seed], key), 6)
                              for seed in plan["seeds"]}
                    _evidence(items, f"{condition} 相对 {reference}：{label}同种子配对差",
                              {"mean": round(sum(deltas.values()) / len(deltas), 6),
                               "by_seed": deltas}, "batch run summary.json")
        if base.get("scenario") == "school_refusal":
            _evidence(items, f"{condition} / seed {plan['seeds'][0]}：逐日回避与缺课",
                      summaries[condition, plan["seeds"][0]]["school_refusal"]
                      ["daily_trajectory"], "batch run summary.json",
                      detail={"selection": "first shared seed; illustrative, not a group estimate"})
            for key, label in (("avoidance_rate", "主动回避率"),
                               ("absence_rate", "实际缺课率"),
                               ("school_anxiety", "社交焦虑模型状态变化"),
                               ("low_mood", "低心情模型状态变化"),
                               ("stress", "压力模型状态变化")):
                values = [_school_refusal_measure(summaries[condition, seed], key)
                          for seed in plan["seeds"]]
                if all(value is not None for value in values):
                    _evidence(items, f"{condition}：{label}均值",
                              round(sum(values) / len(values), 6), "batch run summary.json",
                              detail={"by_seed": dict(zip(plan["seeds"], values))})
                reference = "none" if comparison_axis == "school_refusal" else "baseline"
                if condition != reference and reference in plan["conditions"]:
                    baseline = [_school_refusal_measure(summaries[reference, seed], key)
                                for seed in plan["seeds"]]
                    if all(value is not None for value in values + baseline):
                        deltas = {seed: round(current - other, 6)
                                  for seed, current, other in zip(plan["seeds"], values, baseline)}
                        _evidence(items, f"{condition} 相对 {reference}：{label}同种子配对差",
                                  {"mean": round(sum(deltas.values()) / len(deltas), 6),
                                   "by_seed": deltas}, "batch run summary.json")
        if base.get("scenario") == "peer_pressure":
            _evidence(items, f"{condition} / seed {plan['seeds'][0]}：逐日同伴压力与选择",
                      summaries[condition, plan["seeds"][0]]["peer_pressure"]
                      ["daily_trajectory"], "batch run summary.json",
                      detail={"selection": "first shared seed; illustrative, not a group estimate"})
            reference = "0.00" if comparison_axis == "peer_pressure" else "baseline"
            for key, label in (("conform_risky", "冒险从众率"),
                               ("resist", "拒绝从众率"),
                               ("evaluation_fear", "负面评价担忧变化"),
                               ("self_esteem", "自尊变化"),
                               ("stress", "压力变化")):
                values = [_peer_pressure_measure(summaries[condition, seed], key)
                          for seed in plan["seeds"]]
                _evidence(items, f"{condition}：{label}均值",
                          round(sum(values) / len(values), 6), "batch run summary.json",
                          detail={"by_seed": dict(zip(plan["seeds"], values))})
                if condition != reference and reference in plan["conditions"]:
                    deltas = {seed: round(
                        _peer_pressure_measure(summaries[condition, seed], key) -
                        _peer_pressure_measure(summaries[reference, seed], key), 6)
                        for seed in plan["seeds"]}
                    _evidence(items, f"{condition} 相对 {reference}：{label}同种子配对差",
                              {"mean": round(sum(deltas.values()) / len(deltas), 6),
                               "by_seed": deltas}, "batch run summary.json")
        if base.get("scenario") == "rumor_spread":
            _evidence(items, f"{condition} / seed {plan['seeds'][0]}：流言逐日传播轨迹",
                      summaries[condition, plan["seeds"][0]]["rumor_spread"]
                      ["daily_trajectory"], "batch run summary.json",
                      detail={"selection": "first shared seed; illustrative, not a group estimate"})
            reference = "0.00" if comparison_axis == "rumor_spread" else "baseline"
            for key, label in (("unique_reach_rate", "流言触达率"),
                               ("transmission_count", "传播边次数"),
                               ("loneliness", "孤独感变化"),
                               ("stress", "压力变化"),
                               ("self_esteem", "自尊变化"),
                               ("trust", "信任变化")):
                values = [_rumor_measure(summaries[condition, seed], key)
                          for seed in plan["seeds"]]
                _evidence(items, f"{condition}：{label}均值",
                          round(sum(values) / len(values), 6), "batch run summary.json",
                          detail={"by_seed": dict(zip(plan["seeds"], values))})
                if condition != reference and reference in plan["conditions"]:
                    deltas = {seed: round(
                        _rumor_measure(summaries[condition, seed], key) -
                        _rumor_measure(summaries[reference, seed], key), 6)
                        for seed in plan["seeds"]}
                    _evidence(items, f"{condition} 相对 {reference}：{label}同种子配对差",
                              {"mean": round(sum(deltas.values()) / len(deltas), 6),
                               "by_seed": deltas}, "batch run summary.json")
        representative = next(item for item in plan["runs"]
                              if level(item["config"], comparison_axis) == condition
                              and item["config"]["seed"] == plan["seeds"][0])
        run_path = path / representative["name"]
        trajectory_items = []
        _trajectories(run_path, summaries[condition, plan["seeds"][0]]["complete_steps"],
                      trajectory_items)
        for example in trajectory_items[:2]:
            _evidence(items, f"{condition} / seed {plan['seeds'][0]}：{example['label']}",
                      example["value"],
                      f"{representative['name']}/trajectory_profiles.jsonl + events.jsonl",
                      detail={"selection": "first shared seed; illustrative, not a group estimate"})
    return {"kind": "batch", "name": path.name, "metadata": {
        "conditions": plan["conditions"], "seeds": plan["seeds"],
        "comparison_axis": comparison_axis,
        "gm_comparison": {**gm_comparison, "protocol": gm_protocol, "runs": gm_runs},
        "run_count": len(summaries), "shared_config": base}, "evidence": items}


def _checked_sections(draft, evidence_ids):
    checked = {}
    for section, fields in (("findings", ("title", "interpretation")),
                            ("recommendations", ("action", "rationale", "verification"))):
        entries = draft.get(section, [])
        if not isinstance(entries, list) or not 1 <= len(entries) <= 8:
            raise ValueError(f"invalid {section} in model response")
        checked[section] = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise TypeError(f"invalid {section} entry")
            prose = {field: entry.get(field, "") for field in fields}
            if any(not isinstance(value, str) or len(value) > 800 for value in prose.values()):
                raise ValueError("invalid analysis prose")
            refs = entry.get("evidence_ids", [])
            if not isinstance(refs, list) or len(refs) > 10:
                raise ValueError("invalid evidence references")
            valid = [ref for ref in refs if isinstance(ref, str) and ref in evidence_ids]
            notes = []
            if len(valid) != len(refs):
                notes.append("引用了不存在的证据")
            if any(PROSE_NUMBER.search(value) for value in prose.values()):
                notes.append("文字中出现未经程序附注的数字或日期")
            if not valid:
                notes.append("缺少可核对的证据")
            checked[section].append({**prose, "evidence_ids": valid,
                                     "status": "hypothesis" if notes or section == "recommendations" else "evidence_linked",
                                     "evidence_status": "needs_review" if notes else "linked",
                                     "review_notes": notes})
    limitations = draft.get("limitations", [])
    if not isinstance(limitations, list) or not 1 <= len(limitations) <= 8 or any(
            not isinstance(item, str) or len(item) > 800 for item in limitations):
        raise ValueError("invalid limitations in model response")
    checked["limitations"] = limitations
    return checked


def generate_report(packet, provider, model, *, api_key=None):
    """Request one report, allowing a transport retry, and check evidence references."""
    non_thinking = provider == "qwen" and model == "qwen3.5-plus-2026-02-15"
    client = ModelClient(provider, model, 2, temperature=0.1, api_key=api_key,
                         enable_thinking=False if non_thinking else None)
    system = ("你是合成校园实验的分析员。只使用给定证据，返回一个 JSON 对象，不要 Markdown。"
              "字段：findings=[{title,interpretation,evidence_ids}]，"
              "recommendations=[{action,rationale,verification,evidence_ids}]，limitations=[字符串]。"
              "findings 给出主要发现、轨迹解释、反例或不一致；recommendations 给出模拟支持、值得进一步验证的校园治理假设。"
              "建议须说明适用条件、可执行的干预和下一轮验证的行为及心理指标。"
              "结合逐种子配对差检查方向一致性，区分场景暴露强度与政策干预，单种子结果仅作探索描述。"
              "每项 evidence_ids 必须引用证据包中的 ID。不得自行计算、填写阿拉伯数字、百分比或日期；"
              "数值由程序附在证据卡中。没有直接证据的推测保留为空 evidence_ids，标为假设。"
              "不要诊断学生，也不要把模拟差异写成真实学校的因果效果。")
    system += ("配对重复统计以人口种子为单位，同种子重复先求平均。区间描述人口种子均值的变动，"
               "同种子运行波动由标准差另列。使用统计说明中的有效样本数和缺失标记，"
               "逐指标区间未作多重检验调整，避免从这些描述性区间宣称已证明政策有效。")
    system += "专业咨询转介只表示提供信息，不能写成已接受专业咨询或治疗。"
    system += ("恋爱场景的 seek_support 只表示尝试寻求支持，不能写成已获得支持；"
               "accepted 只表示本次兴趣表达被接受，不能写成已建立恋爱关系。")
    system += ("拒学场景要区分主动回避意向、实际缺课和连续缺课；"
               "教师关怀与同伴联结邀请不等于已接受专业心理服务。")
    system += ("同伴压力场景的冒险仅表示跳过自愿学习活动，"
               "不能写成正式课程缺课或现实危险行为。")
    content, usage = client._request(system, json.dumps(packet, ensure_ascii=False), 3500)
    draft = _json_object_prefix(content)
    if not isinstance(draft, dict):
        raise TypeError("model report must be a JSON object")
    checked = _checked_sections(draft, {item["id"] for item in packet["evidence"]})
    checked["limitations"].append("校园治理建议均为模拟支持的待验证干预假设。")
    checked["limitations"].append("压力和心情是未校准的模型内部变量；建议仅用于下一轮模拟验证。")
    if (packet["metadata"].get("scenario") == "social_competition"
            or packet["metadata"].get("shared_config", {}).get("scenario")
            == "social_competition"):
        checked["limitations"].append(
            "社会价值取向和合作竞争行为由合成规则生成，未经过真实问卷或校园行为数据校准。")
    if (packet["metadata"].get("scenario") == "school_bullying"
            or packet["metadata"].get("shared_config", {}).get("scenario")
            == "school_bullying"):
        checked["limitations"].append(
            "欺凌事件和自尊、安全感、归属感均为未校准的合成变量，不能用于识别或评价真实学生。")
    if (packet["metadata"].get("scenario") == "family_economic_pressure"
            or packet["metadata"].get("shared_config", {}).get("scenario")
            == "family_economic_pressure"):
        checked["limitations"].append(
            "家庭经济压力、自尊和社会比较均为合成模型变量，不是 RSES 或 INCOM 问卷分数。")
    if (packet["metadata"].get("scenario") == "romantic_rejection"
            or packet["metadata"].get("shared_config", {}).get("scenario")
            == "romantic_rejection"):
        checked["limitations"].append(
            "拒绝敏感性及正负情绪是合成模型变量，不是 RS-Q 或 PANAS 问卷分数；回应不代表真实关系。")
    if (packet["metadata"].get("scenario") == "school_refusal"
            or packet["metadata"].get("shared_config", {}).get("scenario")
            == "school_refusal"):
        checked["limitations"].append(
            "主动回避不等于所有缺课；焦虑、低心情及压力是合成模型状态，"
            "不是 SRAS-R 或 DASS-21 问卷分数，不可用于诊断。")
    if (packet["metadata"].get("scenario") == "peer_pressure"
            or packet["metadata"].get("shared_config", {}).get("scenario")
            == "peer_pressure"):
        checked["limitations"].append(
            "同伴压力、负面评价担忧和自尊均为合成模型变量，不是 BFNE 或 RSES 问卷分数；"
            "冒险仅指跳过自愿学习活动，不代表现实危险行为。")
    if (packet["metadata"].get("scenario") == "rumor_spread"
            or packet["metadata"].get("shared_config", {}).get("scenario")
            == "rumor_spread"):
        checked["limitations"].append(
            "流言是匿名合成信号；孤独感、感知压力、信任和自尊均为未校准模型变量，"
            "不是 UCLA-8 或 PSS-10 问卷分数，也不能推断真实学生的心理状态。")
    return {"schema_version": 1, "prompt_version": PROMPT_VERSION,
            "generated_at": datetime.now(UTC).isoformat(),
            "analysis_model": {"provider": provider, "model": model, "temperature": 0.1,
                               "base_url": client.base_url,
                               "thinking_enabled": client.enable_thinking,
                               "calls": client.calls, "usage": usage},
            "scope": {key: packet[key] for key in ("kind", "name", "metadata")},
            "evidence": packet["evidence"], **checked,
            "audit_note": "自动复核证据编号和文字数字；解释是否合理仍需人工审阅。"}


def save_report(path, report):
    folder = Path(path) / "analysis-reports"
    folder.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    target = folder / f"{stamp}-{uuid.uuid4().hex[:8]}.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target
