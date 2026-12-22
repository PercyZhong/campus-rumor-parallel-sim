"""Prospective synthetic personas and original private student expressions."""

import hashlib
import json

from .domain import unit

PERSONA_VERSION = "student-persona-v1"
SELF_REPORT_VERSION = "student-expression-v1"
SELF_REPORT_MAX_CHARACTERS = 400
SELF_REPORT_SCHEMA = (
    "CREATE TABLE campus_self_reports(day INTEGER NOT NULL,actor TEXT NOT NULL,"
    "period TEXT NOT NULL,body TEXT NOT NULL,PRIMARY KEY(day,actor,period))"
)
# These are experimental inputs, not questionnaire items, diagnoses or target scores.
PERSONA_TEMPLATES = {
    "learning_history": (
        "入学前习惯独立复习，曾靠反复练习弄懂困难内容，遇到陌生任务仍会犹豫。",
        "过去参与过小组项目，能把复杂任务拆成步骤，独自展示成果时还在练习。",
        "曾在一次课程任务中受挫，后来通过修改完成；现在更重视过程和反馈。",
        "有一项持续投入的兴趣，能看见积累带来的进步，专业学习还在适应。",
    ),
    "social_style": (
        "通常先与熟悉的人交谈，愿意倾听；面对新团体会先观察再参与。",
        "喜欢围绕共同任务认识同学，也需要独处；意见不同时希望能说明理由。",
        "与少数同学保持稳定联系，希望别人认真听自己的想法，也愿意调整安排。",
        "有时会主动邀请同学参加活动，未获回应时会有疑惑，但不确定对方的原因。",
    ),
    "coping_preference": (
        "遇到困难会先整理可做的小事；需要帮助时倾向向信任的人具体说明问题。",
        "遇到不顺会先休息再回看经过，有时担心打扰别人，因此会晚些开口。",
        "习惯写下事情经过再作决定，愿意尝试建议，但希望保留自己的节奏。",
        "倾向通过共同完成任务缓解不确定感，也在学习接受暂时解决不了的事情。",
    ),
    "self_view": (
        "看待自己时会记住认真做成的事，也承认尚不熟练的部分；不希望一次表现概括全部自己。",
        "较在意自己的进步是否被看见；知道有能贡献的地方，但受到否定时仍可能怀疑判断。",
        "容易先留意自己没做好的地方，也记得曾给同伴提供过帮助；在学习更全面地看待自己。",
        "希望靠持续投入建立对自己的信任；比较他人时偶有摇摆，但也珍惜自己的兴趣和关系。",
    ),
}


def context_hash(value):
    return hashlib.sha256(json.dumps(
        {key: item for key, item in value.items() if key != "sha256"},
        sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def initial_persona(seed, actor):
    """Depend only on seed, identity and version, never policy, scenario or hidden state."""
    if type(seed) is not int or not isinstance(actor, str) or not actor.startswith("s") or not actor[1:].isdigit():
        raise ValueError("invalid persona seed or student identity")
    selected = {key: int(unit(seed, PERSONA_VERSION, actor, key) * len(options))
                for key, options in PERSONA_TEMPLATES.items()}
    description = "合成学生背景（非真实学生资料）：" + "".join(
        PERSONA_TEMPLATES[key][index] for key, index in selected.items())
    provenance = {"version": PERSONA_VERSION, "source": "synthetic_template_initialization",
                  "method": "seeded_independent_template_selection", "seed": seed, "actor": actor,
                  "selected_templates": selected, "description": description}
    provenance["sha256"] = context_hash(provenance)
    return {"persona_description": description, "persona_provenance": provenance}


def self_report_text(value):
    """No generated replacement: malformed or absent expressions stay missing."""
    return value if isinstance(value, str) and value.strip() and len(value) <= SELF_REPORT_MAX_CHARACTERS else None


def make_self_report(*, actor, day, period, text, provider, model, prompt_version, decision_event_id):
    if (type(day) is not int or day < 1 or period not in {"day", "morning", "afternoon", "evening"}
            or self_report_text(text) is None):
        raise ValueError("invalid student expression")
    record = {"version": SELF_REPORT_VERSION, "source": "actor_model_output", "actor": actor,
              "day": day, "period": period, "phase": "pre_action", "text": text,
              "provider": provider, "model": model, "prompt_version": prompt_version,
              "decision_event_id": decision_event_id}
    record["sha256"] = context_hash(record)
    validate_self_report(record, actor, day)
    return record


def validate_self_report(record, actor, through_day):
    if (not isinstance(record, dict) or record.get("version") != SELF_REPORT_VERSION
            or set(record) != {"version", "source", "actor", "day", "period", "phase", "text",
                               "provider", "model", "prompt_version", "decision_event_id", "sha256"}
            or record.get("source") != "actor_model_output" or record.get("actor") != actor
            or type(record.get("day")) is not int or not 1 <= record["day"] <= through_day
            or record.get("period") not in {"day", "morning", "afternoon", "evening"}
            or record.get("phase") != "pre_action" or self_report_text(record.get("text")) is None
            or any(not isinstance(record.get(key), str) or not record[key].strip()
                   for key in ("provider", "model", "prompt_version", "decision_event_id"))
            or not record["decision_event_id"].startswith("event:")
            or not record["decision_event_id"][6:].isdigit()
            or record.get("sha256") != context_hash(record)):
        raise ValueError("invalid or future student expression")


def recorded_self_reports(view, through_day, actor=None):
    """Read existing rows only; an old database is never populated on read."""
    if not view.query("SELECT 1 FROM sqlite_master WHERE type='table' AND name='campus_self_reports'"):
        return []
    sql = "SELECT day,actor,period,body FROM campus_self_reports WHERE day<=?"
    parameters = (through_day,)
    if actor is not None:
        sql += " AND actor=?"
        parameters += (actor,)
    result = []
    for day, owner, period, body in view.iter_query(sql + " ORDER BY day,actor,CASE period "
            "WHEN 'day' THEN 0 WHEN 'morning' THEN 1 WHEN 'afternoon' THEN 2 ELSE 3 END", parameters):
        record = json.loads(body)
        if (record.get("day") != day or record.get("actor") != owner or record.get("period") != period
                or record.get("version") != SELF_REPORT_VERSION
                or record.get("sha256") != context_hash(record)):
            raise ValueError("student expression identity or checksum mismatch")
        validate_self_report(record, owner, through_day)
        result.append(record)
    return result
