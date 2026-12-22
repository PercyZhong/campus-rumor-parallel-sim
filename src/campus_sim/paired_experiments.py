"""Paired run summaries with population-seed weighting and descriptive repeat variation."""

import math
import random
from statistics import fmean, stdev

from .comparison import level
from .support_reminder import AXIS as REMINDER_AXIS
from .support_reminder import METRICS as REMINDER_METRICS
from .svo_settings import SETTING_METRICS
from .svo_study import AXIS as SVO_AXIS
from .svo_study import METRICS as SVO_METRICS
from .svo_study import SCENARIO as SVO_SCENARIO
from .transfer_longitudinal import AXIS as LONGITUDINAL_AXIS
from .transfer_longitudinal import METRICS as LONGITUDINAL_METRICS

VERSION = "paired-experiments-v1"
BOOTSTRAP_SEED = 1729
BOOTSTRAP_RESAMPLES = 2000
ZERO_TOLERANCE = 1e-12

COMMON_METRICS = (
    ("requested_rate", "求助率", ("requested_rate",)),
    ("supported_rate", "获得支持率", ("supported_rate",)),
    ("stress_distribution_mean", "末日平均压力", ("stress_distribution", "mean")),
    ("mood_distribution_mean", "末日平均心情", ("mood_distribution", "mean")),
    ("completed_wait_mean_days", "已服务平均等待天数", ("completed_wait_mean_days",)),
    ("low_connection_7d_rate", "持续低联结率", ("low_connection_7d_rate",)),
    ("pending_count", "期末等待学生数", ("pending_count",)),
)
AGGREGATE_METRICS = (
    ("requested_count", "求助学生数", ("requested_count",)),
    ("supported_count", "获得支持学生数", ("supported_count",)),
    ("low_connection_7d_count", "持续低联结学生数", ("low_connection_7d_count",)),
    ("stress_change_distribution_mean", "平均压力变化", ("stress_change_distribution", "mean")),
)


def _state_metrics(scene, names, group="state_metrics"):
    return [(key + "_mean_change", label + "变化", (scene, group, key, "mean_change"))
            for key, label in names]


def metric_specifications(scenario, axis=None, svo_setting=None):
    """Resolve only measures already exported by the selected scenario."""
    if scenario == SVO_SCENARIO:
        metrics = SETTING_METRICS.get(svo_setting, SVO_METRICS)
        return [(key, label, (scenario, "metrics", key)) for key, label in metrics.items()]
    metrics = list(COMMON_METRICS)
    if axis == REMINDER_AXIS:
        metrics.extend((key, label, ("support_reminder_outcomes", "metrics", key))
                       for key, label in REMINDER_METRICS.items())
    if axis == LONGITUDINAL_AXIS:
        metrics.extend((key, label, (LONGITUDINAL_AXIS, "metrics", key))
                       for key, label in LONGITUDINAL_METRICS.items())
    if scenario == "social_competition":
        metrics.extend((key, label, (scenario, key)) for key, label in (
            ("cooperation_rate", "合作率"), ("competition_rate", "竞争率"),
            ("malicious_competition_rate", "恶性竞争率")))
        metrics.extend((key + "_mean", label + "末日均值", (scenario, "psychological_state_means", key))
                       for key, label in (("belonging", "归属感"), ("self_efficacy", "自我效能")))
    elif scenario == "school_bullying":
        metrics.extend((key, label, (scenario, key)) for key, label in (
            ("incident_count", "欺凌事件次数"), ("intervention_count", "教师实际干预次数")))
        metrics.extend(_state_metrics(scenario, (
            ("self_esteem", "目标学生自尊"), ("safety", "目标学生安全感"),
            ("belonging", "目标学生归属感")), "target_metrics"))
    elif scenario == "family_economic_pressure":
        metrics.extend((key + "_rate", label, (scenario, "choice_rates", key)) for key, label in (
            ("connect", "主动联结率"), ("withdraw", "社交退缩率"), ("status_compete", "地位竞争率")))
        metrics.extend(_state_metrics(scenario, (
            ("self_esteem", "自尊"), ("social_comparison", "社会比较"))))
    elif scenario == "romantic_rejection":
        metrics.extend((key, label, (scenario, key)) for key, label in (
            ("rejection_rate", "实际拒绝率"), ("rejected_count", "被拒绝学生数")))
        metrics.extend((key + "_count", label, (scenario, "coping_counts", key)) for key, label in (
            ("seek_support", "寻求支持应对次数"), ("reflect", "反思应对次数"), ("withdraw", "退缩应对次数")))
        metrics.extend(_state_metrics(scenario, (
            ("self_esteem", "自尊"), ("positive_affect", "积极情绪"), ("negative_affect", "消极情绪"))))
    elif scenario == "school_refusal":
        metrics.extend((key, label, (scenario, key)) for key, label in (
            ("avoidance_rate", "主动回避率"), ("absence_rate", "实际缺课率"),
            ("intervention_count", "专项关怀次数")))
        metrics.extend(_state_metrics(scenario, (
            ("school_anxiety", "焦虑相关状态"), ("low_mood", "低心情相关状态"),
            ("social_avoidance", "社交回避"), ("stress", "压力"))))
    elif scenario == "peer_pressure":
        metrics.extend((key + "_rate", label, (scenario, "choice_rates", key)) for key, label in (
            ("conform_risky", "冒险从众率"), ("resist", "抵抗从众率"), ("withdraw", "退出率")))
        metrics.extend(_state_metrics(scenario, (
            ("evaluation_fear", "负面评价担忧"), ("self_esteem", "自尊"), ("stress", "压力"))))
    elif scenario == "rumor_spread":
        metrics.extend((key, label, (scenario, key)) for key, label in (
            ("unique_reach_rate", "流言独立触达率"), ("transmission_count", "流言传播边次数")))
        metrics.extend(_state_metrics(scenario, (
            ("loneliness", "孤独感"), ("stress", "压力"), ("self_esteem", "自尊"), ("trust", "信任"))))
    elif scenario == "transfer_integration":
        metrics.extend((key, label, (scenario, key)) for key, label in (
            ("stable_contact_rate_day14", "第14天累计稳定联结率"),
            ("final_stable_contact_rate", "末日累计稳定联结率"),
            ("final_active_contact_rate", "末日仍有稳定联结比例"),
            ("mean_first_stable_contact_day", "首次稳定联结平均日"),
            ("final_mean_belonging", "目标学生末日归属感"),
            ("course_participation_rate", "目标学生课程参与率"),
            ("completed_exchanges", "完成融入交流次数")))
    elif scenario == "intergroup_bias":
        metrics.extend((key, label, (scenario, key)) for key, label in (
            ("acceptance_gap_change", "组间接纳差相对首日的变化"),
            ("final_acceptance_gap", "末日组间接纳差"),
            ("final_cross_group_acceptance_rate", "末日跨组接纳率"),
            ("final_selective_exclusion_rate", "末日选择性排斥率"),
            ("final_cross_group_active_tie_rate", "末日仍有跨组稳定联结的比例"),
            ("contact_completion_rate", "活动交流完成率"),
            ("completed_contacts", "实际完成的交流次数")))
        metrics.extend((f"team_{team}_belonging", f"{team} 组末日归属感",
                        (scenario, "final_mean_belonging_by_team", team)) for team in ("A", "B"))
    elif scenario == "discipline":
        metrics.extend((key, label, (scenario, key)) for key, label in (
            ("reoffense_rate", "随访再违纪率"),
            ("incidents_per_attended_class", "每次出勤中的违纪率"),
            ("followup_attendance_rate", "随访期间出勤率"),
            ("followed_students", "有出勤行为观察的个案数"),
            ("teacher_trust_change", "目标学生对教师的信任变化"),
            ("repair_plans_completed", "实际完成修复约定次数"),
            ("written_warnings", "送达书面警告次数")))
    elif scenario == "academic_integrity":
        metrics.extend((key, label, (scenario, key)) for key, label in (
            ("post_cheating_rate", "干预后机会作弊率"),
            ("cheating_rate_change", "作弊率较首轮变化"),
            ("post_cheating_among_submissions_rate", "已提交评估中的作弊率"),
            ("post_submission_rate", "干预后提交率"),
            ("post_authorized_help_rate", "干预后合规求助率"),
            ("last_assessed_rule_clarity", "最后一次评估规则清晰度"),
            ("lesson_completed", "课程完成人数"),
            ("practice_completed", "合规微练习完成人数")))
    return metrics


def _value(summary, path):
    value = summary
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _index(plan, summaries):
    repetitions = plan.get("repetitions", 1)
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    indexed = {}
    axis = plan.get("comparison_axis", "policy")
    for item in plan["runs"]:
        repetition = item.get("repetition", 1)
        if type(repetition) is not int or not 1 <= repetition <= repetitions:
            raise ValueError("run repetition is outside the batch design")
        identity = (level(item["config"], axis), item["config"]["seed"], repetition)
        if identity in indexed:
            raise ValueError("duplicate condition, seed and repetition")
        if item["name"] not in summaries:
            raise ValueError("missing completed summary for a planned run")
        summary = summaries[item["name"]]
        if not isinstance(summary, dict):
            raise TypeError("run summary must be an object")
        indexed[identity] = item["name"], summary
    expected = {(condition, seed, repetition) for condition in plan["conditions"]
                for seed in plan["seeds"] for repetition in range(1, repetitions + 1)}
    if set(indexed) != expected:
        raise ValueError("paired experiment requires the complete comparison grid")
    return indexed


def _mean(values):
    return fmean(values) if values else None


def _sample_sd(values):
    return stdev(values) if len(values) >= 2 else None


def _direction(value):
    if abs(value) <= ZERO_TOLERANCE:
        return "zero"
    return "positive" if value > 0 else "negative"


def _directions(values):
    counts = {"positive": 0, "zero": 0, "negative": 0}
    for value in values:
        counts[_direction(value)] += 1
    return counts


def _quantile(ordered, probability):
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _confidence_interval(seed_means):
    if len(seed_means) < 2:
        return None
    rng = random.Random(BOOTSTRAP_SEED)
    draws = sorted(fmean(rng.choices(seed_means, k=len(seed_means)))
                   for _ in range(BOOTSTRAP_RESAMPLES))
    return {"lower": _quantile(draws, 0.025), "upper": _quantile(draws, 0.975)}


def _paired_metric(plan, indexed, condition, reference, specification):
    key, label, path = specification
    pairs, by_seed = [], []
    for seed in plan["seeds"]:
        differences, current_values, reference_values = [], [], []
        for repetition in range(1, plan.get("repetitions", 1) + 1):
            name, summary = indexed[condition, seed, repetition]
            reference_name, reference_summary = indexed[reference, seed, repetition]
            current, baseline = _value(summary, path), _value(reference_summary, path)
            difference = current - baseline if current is not None and baseline is not None else None
            if difference is not None and not math.isfinite(difference):
                difference = None
            pairs.append({"seed": seed, "repetition": repetition, "condition_run": name,
                          "reference_run": reference_name, "value": current,
                          "reference": baseline, "difference": difference})
            if difference is not None:
                differences.append(difference)
                current_values.append(current)
                reference_values.append(baseline)
        by_seed.append({"seed": seed, "n_valid_repetitions": len(differences),
                        "mean_difference": _mean(differences),
                        "repeat_sd": _sample_sd(differences),
                        "condition_repeat_sd": _sample_sd(current_values),
                        "reference_repeat_sd": _sample_sd(reference_values),
                        "repeat_min": min(differences, default=None),
                        "repeat_max": max(differences, default=None)})
    seed_means = [item["mean_difference"] for item in by_seed if item["mean_difference"] is not None]
    differences = [item["difference"] for item in pairs if item["difference"] is not None]
    mean = _mean(seed_means)
    seed_directions = _directions(seed_means)
    return {"key": key, "label": label, "mean_difference": mean,
            "n_requested_pairs": len(pairs), "n_valid_pairs": len(differences),
            "n_valid_seeds": len(seed_means), "paired": pairs, "by_seed": by_seed,
            "directions": _directions(differences), "seed_directions": seed_directions,
            "seed_direction_consistency": (seed_directions[_direction(mean)] / len(seed_means)
                                           if seed_means else None),
            "confidence_interval": _confidence_interval(seed_means)}


def analyze_pairs(plan, summaries, *, specifications=None):
    """Compare each condition with the selected reference at matched seed and repetition."""
    indexed = _index(plan, summaries)
    conditions = plan["conditions"]
    reference = plan.get("reference_condition")
    if reference is None:
        reference = next((value for value in ("off", "baseline", "none") if value in conditions), conditions[0])
    if reference not in conditions:
        raise ValueError("reference condition must be present in the comparison")
    scenario = plan["runs"][0]["config"].get("scenario", "support_access")
    if specifications is None:
        specifications = metric_specifications(
            scenario, plan.get("comparison_axis"), plan["runs"][0]["config"].get("svo_setting"))
    comparisons = [{"condition": condition,
                    "metrics": [_paired_metric(plan, indexed, condition, reference, specification)
                                for specification in specifications]}
                   for condition in conditions if condition != reference]
    if plan.get("comparison_axis") == REMINDER_AXIS:
        comparisons.append({"condition": "prioritize_long_wait", "reference_condition": "random_waiting",
                            "metrics": [_paired_metric(plan, indexed, "prioritize_long_wait",
                                                       "random_waiting", specification)
                                        for specification in specifications]})
    if plan.get("comparison_axis") == SVO_AXIS:
        comparisons.append({"condition": "dynamic", "reference_condition": "ablated",
                            "metrics": [_paired_metric(plan, indexed, "dynamic", "ablated", spec)
                                        for spec in specifications]})
    return {"version": VERSION, "reference_condition": reference,
        "repetitions": plan.get("repetitions", 1), "n_seeds": len(plan["seeds"]),
        "method": {"unit": "population_seed", "seed_scope": "population_and_program_environment", "interval": "percentile_bootstrap_of_seed_means",
            "confidence": 0.95, "resamples": BOOTSTRAP_RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
            "zero_tolerance": ZERO_TOLERANCE},
        "comparisons": comparisons,
        "notes": ["差值按当前条件减参考条件计算，正、零、负方向分别统计。",
            "项目种子同时控制人口初始化与程序环境随机事件；同种子重复固定这些程序随机流。",
            "先在每个人口种子内平均有效重复的配对差，再对有效人口种子等权平均。",
            "95% 区间对人口种子的平均配对差进行固定随机数的百分位自助重采样；少于两个有效种子时不提供区间。",
            "缺失指标保留为空，配对使用同种子同重复号且两臂都有数值的记录，报告各指标的有效样本数。",
            "当前区间针对已求得的人口种子均值，重复采样波动另列标准差；这些区间按指标分别估计。",
            "同种子重复标准差描述运行波动，包含行动模型与启用的 GM 等随机来源；重复编号不固定远端模型的随机数。",
            "方向一致性为与总体平均差方向一致的人口种子比例，零方向阈值为 1e-12。",
            "多个重复运行共用同一人口配置；学生数、模拟天数和重复次数均不增加独立人口种子数。",
            "区间反映本批模拟的种子差异，少量种子时估计不稳定，实际校园适用性仍需独立资料验证。"]}


def aggregate_conditions(plan, summaries, *, specifications=None):
    """Keep the existing condition-table shape while weighting each population seed equally."""
    indexed = _index(plan, summaries)
    scenario = plan["runs"][0]["config"].get("scenario", "support_access")
    if specifications is None:
        specifications = metric_specifications(
            scenario, plan.get("comparison_axis"), plan["runs"][0]["config"].get("svo_setting"))
        specifications += list(AGGREGATE_METRICS)
    aggregate = {}
    for condition in plan["conditions"]:
        aggregate[condition] = {}
        for key, _label, path in specifications:
            seed_means, run_count = [], 0
            for seed in plan["seeds"]:
                values = [_value(indexed[condition, seed, repetition][1], path)
                          for repetition in range(1, plan.get("repetitions", 1) + 1)]
                valid = [value for value in values if value is not None]
                run_count += len(valid)
                if valid:
                    seed_means.append(fmean(valid))
            aggregate[condition][key] = {"mean": _mean(seed_means),
                "min": min(seed_means, default=None), "max": max(seed_means, default=None),
                "n_seeds": len(seed_means), "n_runs": run_count}
    return aggregate
