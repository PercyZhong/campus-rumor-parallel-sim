"""Recorded role context for later measurement, with no model calls or state updates."""

import hashlib
import json
import uuid
from collections import defaultdict
from pathlib import Path

from .student_context import recorded_self_reports, validate_self_report
from .svo_study import CHOICE_EVENT as STUDY_CHOICE
from .svo_study import DECISION_EVENT as STUDY_DECISION

SNAPSHOT_VERSION = "role-context-v1"
SNAPSHOT_SCHEMA = (
    "CREATE TABLE campus_role_snapshots(day INTEGER NOT NULL,actor TEXT NOT NULL,"
    "body TEXT NOT NULL,PRIMARY KEY(day,actor))"
)
MEMORY_FIELDS = ("recent_events", "social_memory", "long_term_memory")
# These are observable action details, never decision contexts or psychological effects.
DETAIL_FIELDS = (
    "period", "partner", "partner_id", "initiator_id", "inviter", "teacher_id",
    "staff_id", "committee_id", "student_id", "aggressor_id", "source_peer_id",
    "target_id", "peer_id", "source", "class_id", "candidate", "winner", "candidates", "votes",
    "participants", "roommates", "classmate", "turns", "text", "approach",
    "strategy", "incident_type", "response", "wait_days", "service", "outcome",
    "support_not_assumed", "consent_rule",
    "frame_id", "event_type", "audience", "title", "synthetic", "meaning", "framework_version",
    "grounding_version", "fact_ids", "opportunity_id", "grounded_facts", "text_origin",
)
RELATED_FIELDS = {
    "peer": ("partner",),
    "peer_invitation": ("partner",),
    "peer_response": ("inviter",),
    "peer_callback": ("inviter",),
    "attend": ("classmate",),
    "accept_support": ("staff_id",),
    "staff_follow_up": ("staff_id",),
    "teacher_review": ("student_id",),
    "academic_check_in": ("teacher_id",),
    "committee_check_in": ("student_id",),
    "peer_support_offer": ("committee_id",),
    "professional_referral_offer": ("student_id",),
    "referral_information": ("staff_id",),
    "social_choice": ("partner",),
    "social_impact": ("source",),
    "bullying_incident": ("aggressor_id",),
    "bullying_teacher_response": ("student_id",),
    "bullying_support": ("teacher_id",),
    "romantic_interest": ("partner_id",),
    "romantic_response": ("initiator_id",),
    "romantic_outcome": ("partner_id",),
    "school_refusal_intervention": ("student_id",),
    "school_refusal_peer_offer": ("teacher_id",),
}


def _copy(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def snapshot_hash(record):
    body = {key: value for key, value in record.items() if key != "sha256"}
    return hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _check_memory_times(value, day):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"day", "last_day", "salience_day"} and type(item) is int and item > day:
                raise ValueError("snapshot memory contains a future timestamp")
            _check_memory_times(item, day)
    elif isinstance(value, list):
        for item in value:
            _check_memory_times(item, day)


def _observations(events, actor_ids, day):
    result = defaultdict(list)
    for event in events:
        # Internal state and reasoning logs are not role-visible environmental events.
        if event["action"] in {"student_state", "model_decision", STUDY_DECISION}:
            continue
        if event["day"] != day or day == 0:
            raise ValueError("snapshot contains an event outside its observation window")
        detail = event.get("detail") or {}
        recipients = {event["actor"]}
        if event["status"] != "rejected":
            recipients.update(detail.get(key) for key in RELATED_FIELDS.get(event["action"], ()))
            if event["action"] in {"study_group", "club_copresence", STUDY_CHOICE}:
                recipients.update(detail.get("participants", []))
            if event["action"] == "rest":
                recipients.update(detail.get("roommates", []))
        projected = {key: event[key] for key in ("ordinal", "day", "actor", "action", "status")}
        projected["evidence_id"] = f"event:{event['ordinal']}"
        projected["detail"] = {key: detail[key] for key in DETAIL_FIELDS if key in detail}
        for recipient in recipients & actor_ids:
            result[recipient].append(projected)
    return result


def build_role_snapshots(students, staff, teachers, events, day):
    """Freeze only supplied, currently recorded facts; never manufacture a persona."""
    if type(day) is not int or day < 0:
        raise ValueError("snapshot day must be a nonnegative integer")
    roles = [(row, "student") for row in students]
    roles.extend((row, "student_adviser") for row in staff)
    roles.extend((row, "teacher") for row in teachers)
    actor_ids = {row["id"] for row, _ in roles}
    if len(actor_ids) != len(roles):
        raise ValueError("snapshot actors must be unique")
    observed = _observations(events, actor_ids, day)
    records = []
    for row, role in roles:
        memory = {key: row[key] for key in MEMORY_FIELDS if key in row}
        _check_memory_times(memory, day)
        for report in row.get("subjective_self_reports", []):
            validate_self_report(report, row["id"], day)
            if report["day"] != day:
                raise ValueError("snapshot expressions must belong to the capture day")
        missing = [key for key in MEMORY_FIELDS if key not in row]
        if not row.get("persona_description"):
            missing.append("persona_description")
        if not row.get("subjective_self_report"):
            missing.append("subjective_self_report")
        record = {
            "schema_version": 1, "snapshot_version": SNAPSHOT_VERSION,
            "day": day, "phase": "initialization" if day == 0 else "end_of_day",
            "actor": row["id"], "role": role,
            "profile": {key: row[key] for key in (
                "id", "class_id", "class_committee", "persona_description", "persona_provenance") if key in row},
            "memory": memory, "observations": observed[row["id"]],
            "observation_basis": "actor-owned or recorded-participant events",
            "subjective_self_report": row.get("subjective_self_report"),
            "missing_fields": missing,
            "observation_window": {"start_day": day, "end_day": day},
            "history": {"previous_day": day - 1 if day else None,
                        "source": "campus_role_snapshots; same actor only"},
            "source": "recorded_at_initialization" if day == 0 else "recorded_at_day_end",
        }
        if "subjective_self_reports" in row:
            record["subjective_self_reports"] = row["subjective_self_reports"]
        # Sever references to mutable actor dictionaries, memories and dialogue lists.
        frozen = _copy(record)
        frozen["sha256"] = snapshot_hash(frozen)
        records.append(frozen)
    return records


def save_role_snapshots(writer, day):
    """Append within the same transaction as initialization or day settlement."""
    groups = [[json.loads(body) for body, in writer.iter_query(
        f"SELECT body FROM {table} ORDER BY id")]
        for table in ("campus_students", "campus_staff", "campus_teachers")]
    if writer.query("SELECT 1 FROM sqlite_master WHERE type='table' AND name='campus_self_reports'"):
        reports = defaultdict(list)
        for report in recorded_self_reports(writer, day):
            if report["day"] == day:
                reports[report["actor"]].append(report)
        for student in groups[0]:
            student["subjective_self_reports"] = reports[student["id"]]
            student["subjective_self_report"] = (reports[student["id"]][-1]["text"]
                                                 if reports[student["id"]] else None)
    events = [{"ordinal": ordinal, "day": event_day, "actor": actor, "action": action,
               "status": status, "detail": json.loads(detail)}
              for ordinal, event_day, actor, action, status, detail in writer.iter_query(
                  "SELECT ordinal,day,actor,action,status,detail FROM campus_events "
                  "WHERE day=? ORDER BY ordinal", (day,))]
    records = build_role_snapshots(*groups, events, day)
    for record in records:
        writer.execute("INSERT INTO campus_role_snapshots VALUES(?,?,?)",
                       (day, record["actor"], json.dumps(record, ensure_ascii=False,
                                                       allow_nan=False, sort_keys=True)))
    return len(records)


def read_snapshot_rows(view, through_day):
    """Read committed snapshots only; old runs stay explicitly unavailable."""
    if type(through_day) is not int or through_day < 0:
        raise ValueError("through_day must be a nonnegative integer")
    if not view.query("SELECT 1 FROM sqlite_master WHERE type='table' "
                      "AND name='campus_role_snapshots'"):
        return None
    rows = []
    for day, actor, body in view.iter_query(
            "SELECT day,actor,body FROM campus_role_snapshots "
            "WHERE day<=? ORDER BY day,actor", (through_day,)):
        record = json.loads(body)
        if (record.get("day") != day or record.get("actor") != actor
                or record.get("snapshot_version") != SNAPSHOT_VERSION
                or record.get("sha256") != snapshot_hash(record)):
            raise ValueError("role snapshot identity or checksum mismatch")
        rows.append(record)
    actor_ids = {actor for table in ("campus_students", "campus_staff", "campus_teachers")
                 for actor, in view.iter_query(f"SELECT id FROM {table}")}
    expected = {(day, actor) for day in range(through_day + 1) for actor in actor_ids}
    if {(row["day"], row["actor"]) for row in rows} != expected:
        raise ValueError("role snapshots do not cover all actors and completed days")
    return rows


def export_snapshot_rows(output, records, through_day):
    """Publish a separate JSONL artifact and availability metadata atomically per file."""
    output = Path(output)
    if type(through_day) is not int or through_day < 0:
        raise ValueError("through_day must be a nonnegative integer")
    available = records is not None
    rows = records if available else []
    if any(not 0 <= row["day"] <= through_day or row.get("sha256") != snapshot_hash(row)
           for row in rows):
        raise ValueError("role snapshot export contains invalid or uncommitted context")
    metadata = {
        "schema_version": 1, "snapshot_version": SNAPSHOT_VERSION,
        "available": available, "through_day": through_day, "record_count": len(rows),
        "days": sorted({row["day"] for row in rows}),
        "actors": sorted({row["actor"] for row in rows}),
        "source": "campus_role_snapshots", "artifact": "role_snapshots.jsonl",
        "warning": (None if available else
                    "This run did not record role context; no snapshots were reconstructed."),
    }
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                 allow_nan=False) + "\n" for row in rows)
    metadata["artifact_sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    for name, content in (
            ("role_snapshots.jsonl", payload),
            ("role_snapshots.meta.json",
             json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")):
        target = output / name
        temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".tmp")
        try:
            temporary.write_text(content, encoding="utf-8", newline="\n")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return metadata
