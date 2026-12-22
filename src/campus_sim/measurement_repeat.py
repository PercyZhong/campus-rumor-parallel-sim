"""Repeat frozen-input measurements and compare results without a model judge."""

import argparse
import hashlib
import json
import re
import uuid
from collections import Counter
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

from . import behavior_rater as rater
from . import surveyor
from .llm_roles import digest
from .measurement_executor import EXECUTOR_VERSION, PROFILE_FIELDS, MeasurementStoreError
from .measurement_review import load_review_input

IMPLEMENTATION_VERSION = "measurement-repeat-v1"
VALID_STATUSES = {"evidence_linked", "insufficient_evidence"}


def _adapter(role):
    if role not in {"surveyor", "rater"}:
        raise ValueError("repeat role must be surveyor or rater")
    return surveyor if role == "surveyor" else rater


def _settings(role, actors, days, max_packets, episodes_per_packet, max_output_tokens):
    _adapter(role)
    tokens = (4096 if role == "surveyor" else 6000) if max_output_tokens is None else max_output_tokens
    common = {"max_packets": max_packets, "max_output_tokens": tokens}
    if role == "surveyor":
        return {**common, "actors": actors, "days": days}
    if actors is not None or days is not None:
        raise ValueError("Rater uses max_packets and episodes_per_packet, not actor/day filters")
    return {**common, "max_episodes": episodes_per_packet}


def preview_repeats(run_dir, *, role="surveyor", repeats=3, study_id="repeat-check",
                    model=None, model_revision="unversioned", actors=None, days=None,
                    max_packets=None, episodes_per_packet=1, max_output_tokens=None, max_retries=2):
    if type(repeats) is not int or not 2 <= repeats <= 10:
        raise ValueError("repeats must be between 2 and 10")
    if not isinstance(study_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", study_id):
        raise ValueError("study_id must be a safe tag up to 64 characters")
    options = _settings(role, actors, days, max_packets, episodes_per_packet, max_output_tokens)
    adapter = _adapter(role)
    preview = adapter.preview_surveys if role == "surveyor" else adapter.preview_ratings
    rounds = [preview(run_dir, **options, model=model, model_revision=model_revision,
                      measurement_id=f"{study_id}-r{index:02d}", max_retries=max_retries)
              for index in range(1, repeats + 1)]
    return {"implementation_version": IMPLEMENTATION_VERSION, "role": role, "study_id": study_id,
            "repeats": repeats, "settings": options, "rounds": rounds,
            "required_calls": sum(row["required_calls"] for row in rounds),
            "recommended_max_calls": sum(row["recommended_max_calls"] for row in rounds),
            "cache_hits": sum(row["cache_hits"] for row in rounds),
            "note": "只核验冻结证据与各轮检查点，不调用模型、不写文件；调用预算为整次执行共用。"}


def _verified(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    report = json.loads(raw)
    # Reuse the source/audit/score checks from peer review, without invoking a reviewer.
    source = load_review_input(path)
    role = source["source_kind"]
    adapter = _adapter(role)
    if (report["implementation_version"] != adapter.IMPLEMENTATION_VERSION
            or report["prompt_version"] != adapter.PROMPT_VERSION):
        raise ValueError("comparison requires the current measurement protocol")
    tasks = report.get("measurement_tasks", {})
    if tasks.get("executor_version") != EXECUTOR_VERSION:
        raise ValueError("comparison requires independently identified measurement tasks")
    tag, revision = tasks.get("measurement_id"), tasks.get("model_revision")
    profile = {key: report["measurement_model"][key] for key in PROFILE_FIELDS}
    packets = {packet["id"]: packet for packet in report["packets"]}
    token_limits = set()
    for record in report["audit"]:
        if record.get("status") not in {"checked", "failed"}:
            continue
        token_limits.add(record["requested_max_tokens"])
        request = record["input"]
        packet_id = f"survey:{request['actor']}:{request['day']}" if role == "surveyor" else request["id"]
        packet = packets[packet_id]
        expected = surveyor._survey_task(packet) if role == "surveyor" else {"packet": packet, "request": packet}
        identity = adapter._measurement_identity(report["scope"], profile, record["requested_max_tokens"], tag, revision)
        if (record["system"] != adapter.SYSTEM or expected["request"] != request
                or record.get("task_key") != digest({"identity": identity, **expected})
                or any(record["identity"].get(key) != profile[key] for key in PROFILE_FIELDS)):
            raise ValueError("measurement audit does not match its independent task identity")
    if len(token_limits) != 1:
        raise ValueError("measurement report must contain one consistent output-token setting")
    contract = {"run_dir": str(path.parent.parent), "role": role,
                "source_hashes": report["scope"]["source_hashes"],
                "run_id": report["scope"]["run_id"], "code_version": report["scope"]["code_version"],
                "implementation_version": report["implementation_version"], "prompt_version": report["prompt_version"],
                "instrument": report.get("instrument"), "rubric": report.get("rubric"),
                "packets": report["packets"], "model": profile, "model_revision": revision,
                "max_output_tokens": next(iter(token_limits))}
    units = {}
    if role == "surveyor":
        for result in report["results"]:
            for row in result["responses"]:
                key = f"{result['actor']}:{result['day']}:{row['item_id']}"
                units[key] = {"actor": result["actor"], "day": result["day"], "item": row["item_id"],
                              "status": row["status"], "value": row["answer"],
                              "points": result["score"]["item_scores"][row["item_id"]]}
    else:
        for row in report["ratings"]:
            key = f"{row['packet_id']}:{row['actor']}:{row['dimension']}"
            units[key] = {"actor": row["actor"], "day": row["day"], "item": row["dimension"],
                          "status": row["status"], "value": row["score"], "points": row["score"]}
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "measurement_id": tag,
            "contract": contract, "report": report, "units": units}


def _agreement(left, right):
    both = [(a, b) for a, b in zip(left, right, strict=True)
            if a["status"] == b["status"] == "evidence_linked" and a["value"] is not None and b["value"] is not None]
    differences = [abs(a["points"] - b["points"]) for a, b in both]
    agreed = sum(a["value"] == b["value"] for a, b in both)
    return {"n_requested": len(left), "n_both_scored": len(both), "n_exact_agreement": agreed,
            "exact_agreement_rate": agreed / len(both) if both else None,
            "mean_absolute_point_difference": sum(differences) / len(differences) if differences else None,
            "max_absolute_point_difference": max(differences) if differences else None,
            "n_both_abstained": sum(a["status"] == b["status"] == "insufficient_evidence"
                                    for a, b in zip(left, right, strict=True)),
            "n_one_abstained": sum({a["status"], b["status"]} == VALID_STATUSES
                                   for a, b in zip(left, right, strict=True)),
            "n_with_error": sum(a["status"] not in VALID_STATUSES or b["status"] not in VALID_STATUSES
                                for a, b in zip(left, right, strict=True)),
            "n_status_changed": sum(a["status"] != b["status"] for a, b in zip(left, right, strict=True))}


def _spread(values):
    valid = [value for value in values if value is not None]
    return {"values": values, "n_complete": len(valid),
            "minimum": min(valid) if valid else None, "maximum": max(valid) if valid else None,
            "range": max(valid) - min(valid) if len(valid) >= 2 else None}


def compare_reports(paths):
    if not 2 <= len(paths) <= 10:
        raise ValueError("comparison needs 2 to 10 measurement reports")
    checked = [_verified(path) for path in paths]
    tags = [row["measurement_id"] for row in checked]
    if len(set(tags)) != len(tags):
        raise ValueError("independent repetitions must use distinct measurement IDs")
    contract = checked[0]["contract"]
    if any(row["contract"] != contract for row in checked[1:]):
        raise ValueError("reports differ in frozen input, selection, model, revision or protocol")
    keys = sorted(checked[0]["units"])
    if any(set(row["units"]) != set(keys) for row in checked):
        raise ValueError("measurement units differ between repetitions")
    pairs = []
    for left, right in combinations(checked, 2):
        a, b = [left["units"][key] for key in keys], [right["units"][key] for key in keys]
        changed = [{"id": key, "left": u, "right": v} for key, u, v in zip(keys, a, b, strict=True)
                   if (u["status"], u["value"]) != (v["status"], v["value"])]
        groups = {item: _agreement([u for u in a if u["item"] == item], [v for v in b if v["item"] == item])
                  for item in sorted({u["item"] for u in a})}
        pairs.append({"left": left["measurement_id"], "right": right["measurement_id"],
                      **_agreement(a, b), "by_item_or_dimension": groups, "changed_items": changed})
    unit_spread = []
    for key in keys:
        rows = [entry["units"][key] for entry in checked]
        unit_spread.append({"id": key, "actor": rows[0]["actor"], "day": rows[0]["day"], "item": rows[0]["item"],
                            "status_counts": dict(Counter(row["status"] for row in rows)),
                            "answers": [row["value"] for row in rows],
                            "points": _spread([row["points"] if row["status"] == "evidence_linked" else None for row in rows])})
    questionnaires, deltas = [], []
    if contract["role"] == "surveyor":
        totals = [{(row["actor"], row["day"]): row["score"]["total"] for row in entry["report"]["results"]}
                  for entry in checked]
        questionnaires = [{"actor": actor, "day": day, **_spread([values[(actor, day)] for values in totals])}
                          for actor, day in sorted(totals[0])]
        paired = [{row["actor"]: row["delta"] for row in entry["report"]["statistics"]["paired_initial_final"]}
                  for entry in checked]
        deltas = [{"actor": actor, **_spread([values.get(actor) for values in paired])}
                  for actor in sorted({actor for actor, _day in totals[0]})]
    return {"schema_version": 1, "implementation_version": IMPLEMENTATION_VERSION,
            "role": contract["role"], "n_repetitions": len(checked),
            "contract": {key: value for key, value in contract.items() if key != "packets"},
            "packet_sha256": digest(contract["packets"]),
            "measurements": [{"report": entry["path"], "sha256": entry["sha256"],
                              "measurement_id": entry["measurement_id"],
                              "status": entry["report"]["status"],
                              "status_counts": entry["report"]["status_counts"]} for entry in checked],
            "pairwise": pairs, "units": unit_spread, "questionnaire_totals": questionnaires,
            "initial_final_deltas": deltas, "imputation": "none", "automatic_stability_verdict": None,
            "limitations": [
                "各轮使用独立任务标识，固定同一份证据；不重跑校园动力学，不让模型看到前轮答案。",
                "独立表示分开请求及缓存，不证明模型随机输出在统计学上独立，也不保证服务器关闭了内部缓存。",
                "一致率只计双方有有效分数的项目；共同弃答、单侧弃答及错误另列，不能把缺失当零分或一致。",
                "每一对比较共享角色与证据，不是独立学生样本；不作显著性检验，不自动判定稳定达标。",
                "小样本相同答案可能来自模板、低温度或模型偏差；稳定不等于有效、真实或政策因果成立。",
                "model-revision 是用户填写的版本标签，不能检测服务端同名模型实际权重是否改变。",
            ]}


def run_repeats(run_dir, *, max_calls=100, request_timeout=180, **options):
    if type(max_calls) is not int or max_calls < 1:
        raise ValueError("total call budget must be positive")
    if type(request_timeout) not in (int, float) or not 1 <= request_timeout <= 600:
        raise ValueError("request timeout must be between 1 and 600")
    plan = preview_repeats(run_dir, **options)
    if plan["required_calls"] > max_calls:
        raise ValueError("study budget is below total uncached task count")
    if not any(row["required_calls"] + row["cache_hits"] + row["responses_to_recheck"] for row in plan["rounds"]):
        raise ValueError("no eligible measurement tasks in the selected scope")
    adapter = _adapter(plan["role"])
    measure = adapter.survey_run if plan["role"] == "surveyor" else adapter.rate_run
    preview = adapter.preview_surveys if plan["role"] == "surveyor" else adapter.preview_ratings
    save = surveyor.save_surveys if plan["role"] == "surveyor" else rater.save_ratings
    paths, calls, hits = [], 0, 0
    failed = budget_exhausted = False
    for planned in plan["rounds"]:
        if calls >= max_calls:
            budget_exhausted = True
            break
        pending = preview(run_dir, **plan["settings"], measurement_id=planned["measurement_id"],
                          model=options.get("model"), model_revision=options.get("model_revision", "unversioned"),
                          max_retries=options.get("max_retries", 2))
        if pending["source_hashes"] != planned["source_hashes"]:
            raise ValueError("frozen experiment changed during repeat study")
        if pending["required_calls"] > max_calls - calls:
            budget_exhausted = True
            break
        report = measure(run_dir, **plan["settings"], max_calls=max_calls - calls,
                         measurement_id=planned["measurement_id"], model=options.get("model"),
                         model_revision=options.get("model_revision", "unversioned"),
                         max_retries=options.get("max_retries", 2), request_timeout=request_timeout)
        paths.append(str(save(run_dir, report)))
        calls += report["measurement_model"]["calls"]
        hits += report["measurement_tasks"]["cache_hits"]
        budget_exhausted |= report["measurement_tasks"]["budget_exhausted"]
        if report["status"] == "needs_review" or budget_exhausted:
            failed = True
            break
    comparison = compare_reports(paths) if len(paths) >= 2 else None
    return {"schema_version": 1, "implementation_version": IMPLEMENTATION_VERSION,
            "generated_at": datetime.now(UTC).isoformat(), "study_id": plan["study_id"], "role": plan["role"],
            "status": "needs_review" if failed else "complete" if len(paths) == plan["repeats"] else "partial",
            "requested_repetitions": plan["repeats"], "reports": paths, "calls": calls, "cache_hits": hits,
            "budget_exhausted": budget_exhausted,
            "comparison": comparison}


def save_study(run_dir, report):
    folder = Path(run_dir) / "measurement-repeats"
    folder.mkdir(exist_ok=True)
    target = folder / f"{report.get('study_id', 'comparison')}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}.json"
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description="固定证据独立重复测量，程序计算一致率与缺失、分数波动")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="调用现有本地模型进行独立测量；同 study-id 可续测")
    run.add_argument("run_dir", type=Path)
    run.add_argument("--role", choices=("surveyor", "rater"), default="surveyor")
    run.add_argument("--repeats", type=int, default=3)
    run.add_argument("--study-id", default="repeat-check")
    run.add_argument("--actor", action="append", dest="actors")
    run.add_argument("--day", type=int, action="append", dest="days")
    run.add_argument("--max-packets", type=int)
    run.add_argument("--episodes-per-packet", type=int, default=1)
    run.add_argument("--model")
    run.add_argument("--model-revision", default="unversioned")
    run.add_argument("--max-output-tokens", type=int)
    run.add_argument("--max-model-calls", type=int, default=100, help="整次执行的总调用上限，含重试")
    run.add_argument("--request-timeout", type=float, default=180)
    run.add_argument("--max-retries", type=int, default=2)
    run.add_argument("--dry-run", action="store_true")
    compare = sub.add_parser("compare", help="只校验比较已有测量报告，不调用模型")
    compare.add_argument("reports", nargs="+", type=Path)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "compare":
            result = compare_reports(args["reports"])
            target = save_study(result["contract"]["run_dir"], result)
            print(json.dumps({"report": str(target), "calls": 0, "n_repetitions": result["n_repetitions"],
                              "pairwise": [{key: value for key, value in pair.items()
                                            if key not in {"changed_items", "by_item_or_dimension"}}
                                           for pair in result["pairwise"]]}, ensure_ascii=False))
            return 0
        dry_run, run_dir = args.pop("dry_run"), args.pop("run_dir")
        args["max_calls"] = args.pop("max_model_calls")
        if dry_run:
            args.pop("max_calls")
            args.pop("request_timeout")
            print(json.dumps(preview_repeats(run_dir, **args), ensure_ascii=False))
            return 0
        result = run_repeats(run_dir, **args)
        target = save_study(run_dir, result)
        print(json.dumps({"implementation_version": IMPLEMENTATION_VERSION, "status": result["status"],
                          "report": str(target), "calls": result["calls"], "cache_hits": result["cache_hits"],
                          "completed_repetitions": len(result["reports"]), "reports": result["reports"],
                          "pairwise": [{key: value for key, value in pair.items()
                                        if key not in {"changed_items", "by_item_or_dimension"}}
                                       for pair in result["comparison"]["pairwise"]] if result["comparison"] else []},
                         ensure_ascii=False))
        return 2 if result["status"] != "complete" else 0
    except MeasurementStoreError as error:
        parser.exit(2, f"重复测量检查点不可用：{error.code}；已有记录保留。\n")
    except (OSError, ValueError, TypeError, KeyError):
        parser.exit(2, "重复测量未完成：请检查源文件、报告版本、任务标识、可比范围或总预算；已有测量报告和检查点保留。\n")


if __name__ == "__main__":
    raise SystemExit(main())
