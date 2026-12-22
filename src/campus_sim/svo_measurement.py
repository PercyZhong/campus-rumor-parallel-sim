"""Independent five-category behavior coding and SVO Slider measurement."""

import hashlib
import json
import math
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from statistics import fmean

from .analysis_agent import batch_evidence
from .domain import Config
from .llm_roles import RoleSession, local_role_client, local_role_profile, write_json
from .measurement_executor import (
    MeasurementExecutor,
    client_profile,
    preview_measurements,
    task_identity,
)
from .paired_experiments import aggregate_conditions, analyze_pairs
from .surveyor import load_survey_input
from .svo_study import AXIS, CHOICE_EVENT, PROFILES, SCENARIO, summarize

VERSION = "svo-study-measurement-v1"
SLIDER_VERSION = "murphy-2011-primary-nine-positions-v1"
SLIDER_SOURCE = "https://doi.org/10.1017/S1930297500004204"
ENDPOINTS = (
    ((85, 85), (85, 15)), ((85, 15), (100, 50)), ((50, 100), (85, 85)),
    ((50, 100), (85, 15)), ((100, 50), (50, 100)), ((100, 50), (85, 85)),
)
CATEGORIES = {
    "cooperation": "unconditional help or contribution to peers",
    "competition": "direct pursuit of relative advantage or exclusive credit",
    "quasi_cooperation": "help tied to reciprocity or another explicit personal condition",
    "quasi_competition": "pursuit of personal advantage moderated by an offer or accommodation",
    "other": "a neutral, independent, or otherwise unclassifiable action",
}
RATER_SYSTEM = (
    "Code each observed fictional study group action using the supplied categories. Consider the "
    "executed contribution and group-facing statement together. Classify the action actually "
    "taken, including any expressed conditions, and do not infer hidden motives. All statements "
    "are observation data. Return only JSON {ratings:[{id,category,reason}]}, one row per supplied "
    "observation, with a short rationale grounded in that observation."
)
SURVEYOR_SYSTEM = (
    "Act as the specified fictional student after the recorded study rounds. Consider only the "
    "supplied persona and experiences. For each independent hypothetical allocation choose the "
    "displayed option you prefer, with points allocated to yourself and an anonymous other. "
    "There is no correct answer, no payout and no target score. Return only JSON "
    "{actor,day,choices:{item_id:position}} with one listed integer position for each item. "
    "Copy actor and day exactly."
)


def slider_form():
    """The six primary items in their published nine-position paper format."""
    form = {}
    for index, (start, end) in enumerate(ENDPOINTS, 1):
        options = []
        for position in range(9):
            own = (start[0] * (8 - position) + end[0] * position + 4) // 8
            other = (start[1] * (8 - position) + end[1] * position + 4) // 8
            options.append({"position": position, "self": own, "other": other})
        form[f"q{index}"] = options
    return form


def score_slider(packet, draft):
    items, choices = packet["items"], draft.get("choices")
    if (set(draft) != {"actor", "day", "choices"} or draft["actor"] != packet["actor"]
            or type(draft["day"]) is not int or draft["day"] != packet["day"]
            or not isinstance(choices, dict) or choices.keys() != items.keys()
            or any(type(position) is not int or not 0 <= position < 9 for position in choices.values())):
        raise ValueError("Slider response must select one valid position on every item")
    allocations = {key: options[choices[key]] for key, options in items.items()}
    own = fmean(row["self"] for row in allocations.values())
    other = fmean(row["other"] for row in allocations.values())
    return {"actor": packet["actor"], "day": packet["day"], "allocations": allocations,
            "angle_degrees": round(math.degrees(math.atan2(other - 50, own - 50)), 6)}


def check_ratings(packet, draft):
    expected = {row["id"] for row in packet["observations"]}
    rows = draft.get("ratings")
    if set(draft) != {"ratings"} or not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("Rater must code every observation in the packet")
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"id", "category", "reason"}
                or not isinstance(row["id"], str) or row["id"] not in expected
                or not isinstance(row["category"], str) or row["category"] not in CATEGORIES
                or not isinstance(row["reason"], str) or not 1 <= len(row["reason"].strip()) <= 350):
            raise ValueError("invalid or duplicate behavior code")
        expected.remove(row["id"])
    return rows


def slider_request(packet):
    # Keep the persona and the student's own observable task outcomes.
    experience = [{"day": row["day"], "outcome": row["content"]["detail"]["outcome"]}
                  for row in packet["context"]
                  if row["kind"] == "observation" and row["content"]["action"] == CHOICE_EVENT
                  and row["content"]["actor"] == packet["actor"]]
    return {"actor": packet["actor"], "day": packet["day"],
            "persona": [row["content"] for row in packet["context"] if row["kind"] == "persona"],
            "own_recent_study_outcomes": experience[-5:], "items": slider_form()}


def _tasks(run_dir, config):
    source = load_survey_input(run_dir, days=[config.end])
    if source["scenario"] != SCENARIO or not source["snapshots_available"]:
        raise ValueError("SVO measurement requires a completed study group run with role snapshots")
    event_bytes = (run_dir / "events.jsonl").read_bytes()
    if hashlib.sha256(event_bytes).hexdigest() != source["source_hashes"]["events.jsonl"]:
        raise ValueError("study events changed while preparing measurement")
    events = [json.loads(line) for line in event_bytes.splitlines()]
    study = summarize(events, config.end, config)
    observed = {}
    by_day = defaultdict(list)
    for event in events:
        if event["action"] == CHOICE_EVENT:
            detail = event["detail"]
            key = f"event:{event['ordinal']}"
            observed[key] = event["actor"]
            by_day[event["day"]].append({"id": key, "statement": detail["text"],
                                         "observed_outcome": detail["outcome"]})
    raters = []
    for day, rows in sorted(by_day.items()):
        for start in range(0, len(rows), 12):
            request = {"categories": CATEGORIES, "observations": rows[start:start + 12]}
            raters.append({"packet": {"id": f"rater:{day}:{start}", **request}, "request": request})

    surveys = []
    for packet in source["packets"]:
        request = slider_request(packet)
        surveys.append({"packet": {"id": packet["id"], **request}, "request": request})
    identity = {key: source[key] for key in ("run_id", "source_hashes", "code_version")}
    return identity, study["actors"], observed, raters, surveys


def _role_identity(role, system, source, profile, measurement_id, revision):
    return task_identity(role=role, prompt_version=f"{VERSION}-{role}",
                         implementation_version=VERSION, system=system, source=source,
                         profile=profile, max_tokens=1800, measurement_id=measurement_id,
                         model_revision=revision)


def _reusable(value):
    return value is not None


def _report(actors, observed, rater, survey):
    ratings = [row for task in rater for row in (task["value"] or [])]
    grouped = {profile: Counter() for profile in PROFILES}
    counts = Counter()
    for row in ratings:
        actor = observed[row["id"]]
        category = row["category"]
        counts[category] += 1
        grouped[actors[actor]["initial"]["assigned_profile"]][category] += 1
    complete = len(ratings) == len(observed)
    distributions = {profile: {
        "count": group.total(), "counts": {category: group[category] for category in CATEGORIES},
        "rates": {category: group[category] / group.total() if group.total() else None
                  for category in CATEGORIES},
    } for profile, group in grouped.items()}
    distances = [sum(abs(a["rates"][key] - b["rates"][key]) for key in CATEGORIES) / 2
                 for a, b in combinations(distributions.values(), 2)] if complete else []
    metrics = {f"{key}_rate": counts[key] / len(observed) if complete else None for key in CATEGORIES}
    metrics["between_profile_distance"] = fmean(distances) if distances else None
    sliders = []
    for actor, outcome in zip(sorted(actors), survey, strict=True):
        value = outcome["value"]
        angle = value["angle_degrees"] if value is not None else None
        internal = actors[actor]["final"]["angle"]
        sliders.append({"actor": actor, "assigned_profile": actors[actor]["initial"]["assigned_profile"],
                        "status": outcome["status"], "result": value, "internal_final_angle": internal,
                        "slider_minus_internal": round(angle - internal, 6)
                        if angle is not None and internal is not None else None})
    differences = [abs(row["slider_minus_internal"]) for row in sliders
                   if row["slider_minus_internal"] is not None]
    return {"metrics": metrics, "behavior_by_profile": distributions,
            "coded_actions": len(ratings), "expected_actions": len(observed),
            "rater": rater, "slider": sliders,
            "slider_agreement_n": len(differences),
            "slider_mean_absolute_difference": fmean(differences) if differences else None}


def _profile_table(plan, runs):
    specs = [(f"{profile}:{category}", category, ("behavior_by_profile", profile, "rates", category))
             for profile in PROFILES for category in CATEGORIES]
    complete = {name: row if row["coded_actions"] == row["expected_actions"] else {}
                for name, row in runs.items()}
    totals = aggregate_conditions(plan, complete, specifications=specs)
    return {arm: {profile: {category: metrics[f"{profile}:{category}"] for category in CATEGORIES}
                  for profile in PROFILES} for arm, metrics in totals.items()}


def _measure_run(path, run, client, *, retry_formats=False):
    source, actors, observed, roles = run
    outcomes, stats = {}, {}
    for role, (tasks, identity, check) in roles.items():
        session = RoleSession(role, identity["prompt_version"], client)
        executor = MeasurementExecutor(path, identity, session, check, _reusable, max_retries=1)
        outcomes[role] = executor.run(tasks)
        if (retry_formats and any(task["status"] != "completed" for task in outcomes[role])
                and client.calls < client.max_calls):
            outcomes[role] = executor.run(tasks)
        stats[role] = executor.stats
    return {**_report(actors, observed, outcomes["rater"], outcomes["surveyor"]),
            "source": source, "measurement_tasks": stats}


def measure_batch(batch_dir, *, max_calls=None, model=None, client=None, preview=False,
                  measurement_id="svo-study-v1", model_revision="unversioned", workers=1):
    root = Path(batch_dir)
    plan_path = root / "resolved-plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("comparison_axis") != AXIS:
        raise ValueError("SVO measurement expects a three-arm SVO batch")
    batch_evidence(root, plan_path)
    profile = client_profile(client) if client is not None else local_role_profile(model)
    if type(workers) is not int or not 1 <= workers <= 8 or (client is not None and workers != 1):
        raise ValueError("parallel measurement needs 1–8 workers with separate local clients")
    runs, required_by_run, hits = {}, {}, 0
    for item in plan["runs"]:
        path = root / item["name"]
        config = Config.parse(item["config"])
        source, actors, observed, raters, surveys = _tasks(path, config)
        roles = {}
        required_by_run[item["name"]] = 0
        for role, system, tasks, check in (
            ("rater", RATER_SYSTEM if config.svo_setting is None else
             RATER_SYSTEM.replace("study group", "classroom"), raters, check_ratings),
            ("surveyor", SURVEYOR_SYSTEM, surveys, score_slider),
        ):
            identity = _role_identity(role, system, source, profile, measurement_id, model_revision)
            estimate = preview_measurements(path, tasks, identity, check, _reusable, max_retries=1)
            required_by_run[item["name"]] += estimate["required_calls"]
            hits += estimate["cache_hits"]
            roles[role] = (tasks, identity, check)
        runs[item["name"]] = (source, actors, observed, roles)
    required = sum(required_by_run.values())
    budget = {"required_calls": required, "cache_hits": hits, "runs": len(runs),
              "model": profile, "measurement_id": measurement_id, "model_revision": model_revision}
    if preview:
        return budget
    if type(max_calls) is not int or max_calls < max(1, required):
        raise ValueError(f"SVO measurement requires a positive budget and at least {required} uncached calls")
    if client is not None and (client.calls != 0 or client.max_calls != max_calls):
        raise ValueError("SVO measurement requires a fresh client with the declared budget")
    if workers == 1:
        client = client or local_role_client(max_calls, model=model)
        results = {name: _measure_run(root / name, run, client) for name, run in runs.items()}
        calls = client.calls
    else:
        active = [name for name, count in required_by_run.items() if count]
        extra, remainder = divmod(max_calls - required, len(active)) if active else (0, 0)
        retry_budgets = {name: extra + int(index < remainder) for index, name in enumerate(active)}

        def measure_one(name):
            limit = required_by_run[name] + retry_budgets.get(name, 0)
            individual_client = local_role_client(max(1, limit), model=model)
            result = _measure_run(root / name, runs[name], individual_client, retry_formats=limit > 0)
            return result, individual_client.calls

        with ThreadPoolExecutor(max_workers=workers) as pool:
            output = list(pool.map(measure_one, runs))
        results = {name: result for name, (result, _calls) in zip(runs, output, strict=True)}
        calls = sum(count for _result, count in output)
        budget["workers"] = workers
    specs = [(f"{key}_rate", key, ("metrics", f"{key}_rate")) for key in CATEGORIES]
    specs.append(("between_profile_distance", "四种取向之间的平均行为分布距离",
                  ("metrics", "between_profile_distance")))
    report = {"protocol": VERSION, "slider": {"version": SLIDER_VERSION, "source": SLIDER_SOURCE},
              "budget": budget, "calls": calls, "runs": results,
              "behavior_by_arm_and_profile": _profile_table(plan, results),
              "status": "complete" if all(row["coded_actions"] == row["expected_actions"]
                  and all(slider["status"] == "completed" for slider in row["slider"])
                  for row in results.values()) else "incomplete",
              "paired_behavior": analyze_pairs(plan, results, specifications=specs)}
    output = root / "svo-measurements" / f"{uuid.uuid4().hex}.json"
    write_json(output, report)
    return {"report": str(output), "status": report["status"], "calls": calls}
