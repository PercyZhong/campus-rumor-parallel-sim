"""Describe the recorded help-seeking process without reconstructing missing observations."""

import json
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "support-process-v1"
REASONS = {
    "not_service_period": "当前时段未提供支持服务",
    "service_attempt_today": "当天已经尝试过服务",
    "service_closed": "服务未开放",
    "queue_turn": "尚未轮到本人",
    "capacity_full": "服务名额已用完",
    "available_not_selected": "当时可接受支持，选择了其他行动",
    "accept_selected": "选择接受支持，执行结果见行动记录",
    "parse_fallback": "模型回答解析失败，程序回落到默认选项",
    "availability_unrecorded": "缺少当时的服务可用状态",
    "period_unavailable": "该行动不在当前时段可选范围",
    "already_pending": "已经在等待队列中",
    "already_supported": "此前已经获得支持",
    "no_pending_request": "没有待处理的求助请求",
    "policy_unavailable": "当前未具备求助机会",
    "period_already_used": "当前时段已经行动",
}
ORDINARY = {"attend", "rest", "peer", "request", "accept_support"}


def _stage(code, label, count, denominator, denominator_label):
    return {"id": code, "label": label, "count": count, "denominator": denominator,
            "denominator_label": denominator_label,
            "rate": count / denominator if count is not None and denominator else None}


def _availability(detail):
    service = detail.get("service")
    if not isinstance(service, dict) or not all(
            key in service for key in ("open", "queue_turn", "slots_remaining")):
        return None, "availability_unrecorded"
    if detail.get("period", "day") not in ("day", "afternoon"):
        return False, "not_service_period"
    if detail.get("service_attempt_today"):
        return False, "service_attempt_today"
    if not service["open"]:
        return False, "service_closed"
    if not service["queue_turn"]:
        return False, "queue_turn"
    if service["slots_remaining"] <= 0:
        return False, "capacity_full"
    if detail.get("parse_fallback"):
        return True, "parse_fallback"
    return True, ("accept_selected" if detail.get("selected_action") == "accept_support"
                  else "available_not_selected")


def build_support_process(summary, events, days=()):
    """All stages count unique students; attempts and observed decision counts stay separate."""
    population = summary["n_students"]
    end = summary["complete_steps"]
    records = sorted((event for event in events if 1 <= event["day"] <= end),
                     key=lambda event: (event["day"], event["ordinal"]))
    snapshots = {(e["day"], e["actor"], (e.get("detail") or {}).get("period") or "day")
                 for e in records if e["action"] == "support_observation"}
    model_slots = {(e["day"], e["actor"], (e.get("detail") or {}).get("period") or "day")
                   for e in records if e["action"] == "model_decision"}
    requested = set()
    completed = set()
    service_available = set()
    opportunities = set()
    selected = set()
    pending = {}
    decisions = defaultdict(list)
    daily_requests, daily_completed = Counter(), Counter()
    reason_counts = Counter()
    reason_actors = defaultdict(set)
    observed, menus, service_checks = set(), set(), set()
    completed_waits = []
    fallback_slots = set()
    notes = ["阶段人数按独立学生统计，机会和服务可用人数以实际记录为依据。",
             "等待天数按模拟日期差计算；期末仍等待的时长截至观察结束，后续结果尚未知。",
             "选择其他行动只描述当次决策，不能据此推断拒绝服务的动机。",
             "接受支持与服务完成在当前机制中由同一行动结算，未单独建模预约后的服务过程。"]

    def reason_count(code, actor, unit):
        reason_counts[code, unit] += 1
        reason_actors[code, unit].add(actor)

    for event in records:
        actor, action, day = event["actor"], event["action"], event["day"]
        detail = event.get("detail") or {}
        period = detail.get("period") or "day"
        slot = day, actor, period
        is_snapshot = action == "support_observation"
        is_legacy = action == "model_decision" and slot not in snapshots
        is_action_only = (action in ORDINARY and slot not in snapshots and slot not in model_slots)
        if is_snapshot or is_legacy or is_action_only:
            choice = (detail.get("selected_action") if is_snapshot else
                      detail.get("action") if is_legacy else action)
            if (detail.get("parse_fallback") if is_snapshot else
                    detail.get("usage", {}).get("parse_fallback")):
                fallback_slots.add(slot)
            if choice == "accept_support":
                selected.add(actor)
            if not is_action_only and slot not in observed:
                observed.add(slot)
                actions = (detail.get("available_actions") if is_snapshot else
                           detail.get("decision_context", {}).get("available_actions"))
                if isinstance(actions, list):
                    menus.add(slot)
                    if "request" in actions:
                        opportunities.add(actor)
                waiting = actor in pending or (is_snapshot and detail.get("pending_day") is not None)
                if waiting:
                    available, reason = _availability(detail) if is_snapshot else (
                        None, "availability_unrecorded")
                    if available is not None:
                        service_checks.add(slot)
                    if available:
                        service_available.add(actor)
                    decisions[actor].append({"day": day, "period": period, "action": choice,
                        "reason": REASONS[reason], "source_event_id": event.get("source_event_id", f"event:{event['ordinal']}")})
                    if reason != "accept_selected":
                        reason_count(reason, actor, "次决策")
            elif is_action_only and actor in pending:
                decisions[actor].append({"day": day, "period": period, "action": choice,
                    "reason": REASONS["availability_unrecorded"],
                    "source_event_id": event.get("source_event_id", f"event:{event['ordinal']}")})
        if action in {"request", "accept_support"}:
            if event["status"] == "rejected":
                reason_count(event.get("reason") or "unknown", actor, "次尝试")
            if event["status"] != "completed":
                continue
            if action == "request":
                requested.add(actor)
                pending[actor] = day
                daily_requests[day] += 1
            else:
                completed.add(actor)
                selected.add(actor)
                requested_day = pending.pop(actor, None)
                if requested_day is not None:
                    completed_waits.append(day - requested_day)
                daily_completed[day] += 1

    periods = summary.get("periods_per_day")
    if periods is None:
        periods = 3 if any((event.get("detail") or {}).get("period") in {
            "morning", "afternoon", "evening"} for event in records) else 1
    expected = population * end * periods
    source = "recorded_observations" if snapshots else "legacy_model_decisions" if observed else "missing"
    if len(menus) < expected:
        notes.append("部分决策缺少可选行动记录，求助机会人数为已记录范围内的统计；规则单时段没有显式可选菜单。")
    if len(snapshots) < expected:
        notes.append("部分或全部决策未记录服务快照，缺失部分无法核实当时是否开放、轮到本人及名额余量。")
    notes.append("服务可用指该决策时段开放、已轮到本人且有余量；日表名额为排班和政策上限，服务关闭日亦可能有排班。")
    if any(summary.get(key, count) != count for key, count in (
            ("requested_count", len(requested)), ("supported_count", len(completed)))):
        notes.append("结果汇总与事件中的人数不一致，请核对导出文件；本面板按事件统计。")
    pending_rows = [{"actor": actor, "requested_day": day, "wait_days": end - day,
                     "decisions": decisions[actor]}
                    for actor, day in sorted(pending.items(), key=lambda item: (item[1], item[0]))]
    day_metrics = {int(day["day"]): day for day in days}
    queue = 0
    daily = []
    for day in range(1, end + 1):
        queue += daily_requests[day] - daily_completed[day]
        metrics = day_metrics.get(day, {})
        daily.append({"day": day, "requested": daily_requests[day],
            "completed": daily_completed[day], "pending": queue,
            "available_slots": metrics.get("available_slots"),
            "used_slots": (metrics["served_today"] + metrics.get("follow_ups_today", 0)
                           if metrics.get("served_today") is not None
                           and metrics.get("follow_ups_today", 0) is not None else None)})
    return {"version": VERSION, "status": "available", "notes": notes,
        "population": population, "days": end,
        "coverage": {"observed_decisions": len(observed), "expected_decisions": expected,
                     "snapshot_decisions": len(snapshots), "menu_decisions": len(menus),
                     "service_checks": len(service_checks), "source": source},
        "stages": [
            _stage("request_opportunity", "记录到求助可选机会", len(opportunities) if menus else None,
                   population, "全体学生"),
            _stage("requested", "成功提交求助", len(requested), population, "全体学生"),
            _stage("queued", "进入等待队列", len(requested), len(requested), "成功提交求助的学生"),
            _stage("service_available", "等待时具备可接受服务条件", len(service_available) if service_checks or not requested else None,
                   len(requested), "成功提交求助的学生"),
            _stage("accept_selected", "选择或尝试接受支持", len(selected), len(requested), "成功提交求助的学生"),
            _stage("completed", "服务完成", len(completed), len(requested), "成功提交求助的学生")],
        "metrics": {"requested_rate": len(requested) / population,
            "supported_rate": len(completed) / population,
            "supported_among_requested": len(completed) / len(requested) if requested else None,
            "pending_count": len(pending), "parse_fallback_decisions": len(fallback_slots),
            "completed_wait_mean": sum(completed_waits) / len(completed_waits) if completed_waits else None,
            "pending_wait_mean": sum(row["wait_days"] for row in pending_rows) / len(pending_rows) if pending_rows else None,
            "pending_wait_max": max((row["wait_days"] for row in pending_rows), default=None)},
        "daily": daily,
        "waiting_reasons": [{"code": code, "label": REASONS.get(code, code), "count": count,
                             "unit": unit, "actors": sorted(reason_actors[code, unit])}
                            for (code, unit), count in sorted(reason_counts.items())],
        "pending_students": pending_rows}


def read_support_process(run, summary, days=()):
    """Compute a read-only view for existing exports as well as newly exported runs."""
    try:
        events = []
        with (Path(run) / "events.jsonl").open(encoding="utf-8") as stream:
            for position, line in enumerate(stream, 1):
                if line.strip():
                    event = json.loads(line)
                    if "ordinal" not in event:
                        event["source_event_id"] = f"events.jsonl:line:{position}"
                        event["ordinal"] = position
                    events.append(event)
        return build_support_process(summary, events, days)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"version": VERSION, "status": "unavailable",
                "notes": ["过程诊断所需的事件记录缺失或格式不完整。"],
                "error_type": type(error).__name__}
