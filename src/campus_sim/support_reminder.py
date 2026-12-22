"""Matched, day-five reminders for requests already waiting at the checkpoint."""

import json
from pathlib import Path
from statistics import fmean

from .domain import unit
from .llm_roles import digest

AXIS = "support_reminder"
CHECKPOINT = 4
REMINDER_DAY = CHECKPOINT + 1
LONG_WAIT_DAYS = 2
CONDITIONS = ("none", "random_waiting", "prioritize_long_wait")
EVENT = "support_queue_reminder"
METRICS = {
    "reminded_count": "实际提醒人数",
    "reminded_supported_count": "收到提醒后获得支持人数",
    "checkpoint_supported_count": "期初队列获得支持人数",
    "checkpoint_pending_count": "期初队列期末仍等待人数",
    "long_wait_mean_days": "期初长等待组的观察期内平均等待天数",
    "short_wait_mean_days": "期初短等待组的观察期内平均等待天数",
    "new_requests_mean_days": "分支后新请求的观察期内平均等待天数",
    "pending_total": "全部期末仍等待人数",
}


def recipients(queue, strategy, seed, limit):
    if strategy == "none":
        return []
    return sorted(queue, key=lambda actor: (
        strategy == "prioritize_long_wait" and REMINDER_DAY - queue[actor] < LONG_WAIT_DAYS,
        unit(seed, EVENT, REMINDER_DAY, actor), actor,
    ))[:limit]


def measure(events, end, strategy, seed, limit):
    pending = {}
    checkpoint = None
    delivered, completed, new_requests, daily = {}, {}, [], []
    for day in range(1, end + 1):
        if day == REMINDER_DAY:
            checkpoint = dict(pending)
        accepted_today = []
        for event in events.get(day, ()):
            if event["status"] != "completed":
                continue
            actor, action = event["actor"], event["action"]
            if action == "request":
                pending[actor] = day
            elif action == "accept_support":
                requested_day = pending.pop(actor)
                if day >= REMINDER_DAY:
                    if event["detail"]["wait_days"] != day - requested_day:
                        raise ValueError("support reminder wait disagrees with the request date")
                    if requested_day < REMINDER_DAY:
                        completed[actor] = day
                        accepted_today.append(actor)
                    else:
                        new_requests.append(day - requested_day)
            elif action == EVENT:
                if (day != REMINDER_DAY or actor in delivered or not checkpoint or actor not in checkpoint
                        or event["detail"] != {"requested_day": checkpoint[actor], "strategy": strategy}):
                    raise ValueError("invalid delivered queue reminder")
                delivered[actor] = event["ordinal"]
        if day >= REMINDER_DAY:
            daily.append({"day": day, "reminded": len(delivered) if day == REMINDER_DAY else 0,
                          "checkpoint_supported": len(accepted_today),
                          "checkpoint_pending": len(checkpoint) - len(completed),
                          "total_pending": len(pending)})

    if checkpoint is None or list(delivered) != recipients(checkpoint, strategy, seed, limit):
        raise ValueError("delivered reminders differ from the checkpoint assignment")
    rows = [{"actor": actor, "requested_day": requested,
             "long_wait": REMINDER_DAY - requested >= LONG_WAIT_DAYS,
             "reminder_event": delivered.get(actor), "supported_day": completed.get(actor),
             "wait_days_in_window": completed.get(actor, end + 1) - REMINDER_DAY}
            for actor, requested in sorted(checkpoint.items())]
    long_wait = [row["wait_days_in_window"] for row in rows if row["long_wait"]]
    short_wait = [row["wait_days_in_window"] for row in rows if not row["long_wait"]]
    new_requests.extend(end + 1 - requested for requested in pending.values() if requested >= REMINDER_DAY)
    return {"metrics": {"reminded_count": len(delivered),
                        "reminded_supported_count": len(set(delivered) & set(completed)),
                        "checkpoint_supported_count": len(completed),
                        "checkpoint_pending_count": len(checkpoint) - len(completed),
                        "long_wait_mean_days": fmean(long_wait) if long_wait else None,
                        "short_wait_mean_days": fmean(short_wait) if short_wait else None,
                        "new_requests_mean_days": fmean(new_requests) if new_requests else None,
                        "pending_total": len(pending)}, "daily": daily, "students": rows}


def _prefix(run):
    events = [json.loads(line) for line in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    gm = [json.loads(line) for line in (run / "game-master-days.jsonl").read_text(encoding="utf-8").splitlines()]
    days = (run / "daily_metrics.csv").read_text(encoding="utf-8").splitlines()[:CHECKPOINT + 1]
    return digest({"days": days, "events": [e for e in events if e["day"] <= CHECKPOINT],
                   "gm": [record for record in gm if record["day"] <= CHECKPOINT]})


def comparison_report(root, plan, summaries):
    pairs = {}
    for item in plan["runs"]:
        config = item["config"]
        key = (config["seed"], item.get("repetition", 1))
        pairs.setdefault(key, {})[config[AXIS]] = item["name"]
    result = []
    for (seed, repetition), names in sorted(pairs.items()):
        reference = root / names["none"]
        identity = json.loads((reference / "run.json").read_text(encoding="utf-8"))["run_id"]
        expected = _prefix(reference)
        arms = []
        for strategy in CONDITIONS:
            name = names[strategy]
            if strategy != "none":
                branch = root / name
                runner = json.loads((branch / "runner.json").read_text(encoding="utf-8"))
                source = json.loads((branch / "run.json").read_text(encoding="utf-8"))["source"]
                if (Path(runner["source"]["path"]).name != reference.name
                        or runner["source"]["step"] != CHECKPOINT
                        or source != {"run_id": identity, "step": CHECKPOINT} or _prefix(branch) != expected):
                    raise ValueError("support reminder branch does not share the verified checkpoint")
            arms.append({"strategy": strategy, "run": name, **summaries[name]["support_reminder_outcomes"]})
        result.append({"seed": seed, "repetition": repetition, "prefix_sha256": expected, "arms": arms})
    return {"checkpoint_day": CHECKPOINT, "reminder_day": REMINDER_DAY, "long_wait_days": LONG_WAIT_DAYS,
            "reminder_limit": plan["runs"][0]["config"]["support_reminder_limit"],
            "metric_labels": METRICS, "pairs": result}
