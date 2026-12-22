"""Observe committed simulation days without exporting or changing a running experiment."""

import json
from pathlib import Path

from .domain import CLASS_SIZE
from .replay import build_replay


def _observe(run):
    # The Web and offline replay modules can still be imported without Society0.
    from society0.kernel.observation import Observation
    return Observation(run)


def read_live_replay(run, *, after_step=None, run_status="running"):
    """Read the watermark and its historical facts in one short read transaction."""
    if after_step is not None and (type(after_step) is not int or after_step < 0):
        raise ValueError("after_step must be a nonnegative integer")
    run = Path(run)
    manifest = json.loads((run / "runner.json").read_text(encoding="utf-8"))
    config = manifest["contract"]["configuration"]["plugins"]["campus"]
    planned = config["end"]

    def facts(view):
        complete = view.complete_step
        if type(complete) is not int or not 0 <= complete <= planned:
            raise ValueError("invalid complete-day watermark")
        failed = bool(view.query("SELECT failed FROM _stage_runtime")[0][0])
        status = (run_status if run_status in {"cancelled", "cancelling", "interrupted",
                                              "export_pending", "untracked"} else
                  "failed" if failed or run_status == "failed" else
                  "complete" if run_status == "complete" else
                  "finalizing" if complete == planned else "running")
        metadata = {"run_id": view.run_id, "live_status": status, "last_day": complete,
                    "complete_steps": complete, "planned_days": planned,
                    "progress": {"completed": complete, "total": planned,
                                 "percent": min(99 if status in {"running", "finalizing"}
                                                else 100, complete * 100 // planned)}}
        if after_step == complete:
            return metadata, None
        initial = None
        if view.query("SELECT 1 FROM sqlite_master WHERE type='table' "
                      "AND name='campus_initial_state'"):
            rows = view.query("SELECT body FROM campus_initial_state WHERE id='campus'")
            initial = rows[0][0] if rows else None
        days = list(view.iter_query("SELECT body FROM campus_days WHERE day<=? ORDER BY day",
                                    (complete,)))
        events = list(view.iter_query(
            "SELECT ordinal,day,actor,action,status,reason,detail FROM campus_events "
            "WHERE day<=? ORDER BY ordinal", (complete,)))
        # Identity and class membership are immutable. Never expose current mutable states:
        # campus_students may already contain changes belonging to the next, unfinished day.
        roster = []
        if initial is None:
            for body, in view.iter_query("SELECT body FROM campus_students ORDER BY id"):
                row = json.loads(body)
                roster.append({key: row.get(key) for key in
                               ("id", "class_id", "class_committee")})
        return metadata, (initial, days, events, roster)

    with _observe(run) as observation:
        metadata, records = observation.reader.read(facts)
    if records is None:
        return {**metadata, "unchanged": True}
    initial, rows, raw_events, roster = records
    days = [json.loads(body) for body, in rows]
    if [row["day"] for row in days] != list(range(1, metadata["complete_steps"] + 1)):
        raise ValueError("complete-day watermark and daily records disagree")
    events = [{"ordinal": ordinal, "day": day, "actor": actor, "action": action,
               "status": status, "reason": reason, "detail": json.loads(detail)}
              for ordinal, day, actor, action, status, reason, detail in raw_events]
    summary = {"complete_steps": metadata["complete_steps"], "n_students": config["n_students"],
               "scenario": config.get("scenario", "support_access"), "condition": config.get("condition"),
               "n_staff": config["n_staff"], "teacher_count": (
                   config["n_students"] + config.get("class_size", CLASS_SIZE) - 1) // config.get("class_size", CLASS_SIZE)}
    if roster:
        groups = {}
        for student in roster:
            if student["class_id"]:
                groups.setdefault(student["class_id"], []).append(student)
        summary["class_roster"] = [{
            "class_id": group, "teacher_id": "t" + group.removeprefix("class-"),
            "committee_id": next((row["id"] for row in members if row["class_committee"]), None),
            "students": [row["id"] for row in members],
        } for group, members in sorted(groups.items())]
    replay = build_replay(summary, days, events, json.loads(initial) if initial else None,
                          allow_initial_only=True)
    return {**replay, **metadata, "unchanged": False}
