"""Blind, paired Figure 10 retest on new populations in three SVO settings."""

import argparse
import fcntl
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

from . import edumirror_svo as svo
from . import edumirror_svo_balance as balance
from . import edumirror_svo_behavior as behavior
from . import edumirror_svo_calibration as calibration
from . import edumirror_svo_diagnostic as diagnostic
from . import edumirror_svo_giving as giving
from . import edumirror_svo_relative as relative
from . import edumirror_svo_slider_extension as extension
from . import edumirror_svo_slider_repair as repair
from . import edumirror_svo_timing as timing
from .llm_roles import digest, local_role_profile, write_json
from .plan import build
from .surveyor import load_survey_input
from .svo_measurement import slider_form, slider_request
from .svo_settings import COLLABORATION, ELECTION
from .svo_study import CHOICE_EVENT

VERSION = "edumirror-svo-slider-transfer-v1"
SEEDS = (1601, 1613, 1621, 1637, 1657, 1663, 1693, 1697)
SETTINGS = (ELECTION, "study_group", COLLABORATION)
ARMS = ("original_six", "old", "new")
INDIVIDUALISTIC = "individualistic"
HIGH = balance.TARGET
HIGH_FLOOR = 0.85
HIGH_MARGIN = 0.05
BOOTSTRAPS = 5000


def _frozen_config(setting, seed, model):
    config = timing._config(seed, model)
    if setting == "study_group":
        config.pop("svo_setting")
    else:
        config["svo_setting"] = setting
    return config


def _snapshot(root, item, summary):
    path = root / item["name"]
    origin = load_survey_input(path, days=[timing.DAY])
    config = item["config"]
    if (origin["seed"] != config["seed"] or origin["complete_steps"] != config["end"]
            or not origin["snapshots_available"]):
        raise ValueError("incomplete or mismatched transfer simulation snapshot")
    event_bytes = (path / "events.jsonl").read_bytes()
    if hashlib.sha256(event_bytes).hexdigest() != origin["source_hashes"]["events.jsonl"]:
        raise ValueError("transfer simulation events changed")
    events = [json.loads(line) for line in event_bytes.splitlines()]
    states = {event["actor"]: event["detail"]["study_state"] for event in events
              if event["day"] == timing.DAY and event["action"] == CHOICE_EVENT}
    actors = summary["svo_study"]["actors"]
    packets = {packet["actor"]: packet for packet in origin["packets"]}
    if len(states) != timing.STUDENTS or states.keys() != actors.keys() or states.keys() != packets.keys():
        raise ValueError("transfer cohort is missing a committed student state or snapshot")
    setting, seed = item["setting"], config["seed"]
    aliases = {actor: "p" + digest([VERSION, setting, seed, actor])[:12] for actor in states}
    roles = []
    for actor, state in sorted(states.items()):
        row, packet = actors[actor], packets[actor]
        commit = next(r for r in row["trajectory"] if r["day"] == timing.DAY)
        if (state["angle"] != commit["orientation"]["angle_degrees"]
                or state["assigned_profile"] != row["initial"]["assigned_profile"]):
            raise ValueError("the transfer target angle differs from the committed state")
        roles.append({"alias": aliases[actor], "seed": seed, "setting": setting, "source_actor": actor,
                      "profile": state["assigned_profile"], "internal_angle": state["angle"],
                      "evidence_sha256": packet["sha256"],
                      "survey": diagnostic._mask(slider_request(packet), aliases)})
    if Counter(r["profile"] for r in roles) != dict.fromkeys(diagnostic.ORDER, timing.STUDENTS // 4):
        raise ValueError("transfer roster is not balanced across the four assigned profiles")
    return roles, {"run_id": origin["run_id"], "source_hashes": origin["source_hashes"]}


def _simulate_case(root, item, runner_plan, recovery):
    path = root / item["name"]
    status_path = path / "runner-status.json"
    if recovery and status_path.exists() and timing._read(status_path)["status"] == "completed":
        archived = timing._read(path / "runner.json")["contract"]["release"]
        expected = runner_plan.contract.release
        source = archived["scenario_source_sha256"]
        if (source in recovery["previous_source_sha256"]
                and archived == {**expected, "scenario_source_sha256": source}):
            runner_plan = replace(runner_plan, contract=replace(runner_plan.contract, release=archived))
    for attempt in range(3 if recovery else 1):
        try:
            return svo._simulate(root, item, runner_plan)
        except RuntimeError as error:
            if str(error) != "invalid social model decision; audit retained, no rule fallback" or attempt == 2 or not recovery:
                raise


def _simulate(root, plan, workers, recovery):
    root.mkdir(exist_ok=True)
    completed, origins, failures = {}, {}, []
    with ThreadPoolExecutor(max_workers=min(workers, 8)) as pool:
        jobs = {pool.submit(_simulate_case, root, item, build(item["config"]), recovery): item
                for item in plan["runs"]}
        for i, future in enumerate(as_completed(jobs), 1):
            item = jobs[future]
            try:
                completed[item["name"]], origins[item["name"]] = _snapshot(root, item, future.result())
            except (ValueError, RuntimeError, OSError) as error:
                failures.append({"run": item["name"], "reason": str(error)})
            print(f"transfer: {i - len(failures)}/{len(jobs)} scenario runs committed", flush=True)
    roles = [r for name in sorted(completed) for r in completed[name]]
    return roles, origins, failures


def _archive(path):
    manifest = timing._read(path / "study-plan.json")
    report = timing._read(path / "slider-repair.json")
    trained = timing._read(path / "calibrator.json")
    if (manifest["version"] != repair.VERSION or report["status"] != "complete"
            or report["plan_sha256"] != digest(manifest) or not report["holdout"]["gate"]["passed"]
            or manifest["calibrator_sha256"] != digest(trained)
            or manifest["supplement_prompt_sha256"] != digest(repair.CUTOFF)):
        raise ValueError("requires the unchanged, validated Slider repair")
    prior, _, source = repair._prior(Path(manifest["prior"]))
    timing_plan = timing._read(Path(source["source"]) / "study-plan.json")
    old_seeds = {row["seed"] for row in timing_plan["scenarios"]}
    old_seeds.update((prior["holdout_seed"], repair.DEVELOPMENT_SEED, manifest["holdout_seed"]))
    if old_seeds.intersection(SEEDS):
        raise ValueError("transfer seeds overlap the previous cohorts")
    return manifest, trained


def _paired_concordance(rows):
    seeds = sorted({r["seed"] for r in rows})
    settings = sorted({r["setting"] for r in rows})
    profiles = ("prosocial", "altruistic")
    groups = {}
    for row in rows:
        if row["mode"] in ("old", "new") and row["profile"] in profiles:
            key = (row["setting"], row["mode"], row["seed"], row["profile"])
            groups.setdefault(key, []).append(row["slider_angle"])
    cells = {}
    for i in seeds:
        for j in seeds:
            values = []
            for setting in settings:
                counts = []
                for arm in ("old", "new"):
                    lo, hi = groups[setting, arm, i, profiles[0]], groups[setting, arm, j, profiles[1]]
                    counts.append(fmean((a < b) + 0.5 * (a == b) for a in lo for b in hi))
                values.append(counts[1] - counts[0])
            cells[i, j] = fmean(values)
    rng = Random(f"{VERSION}:cluster-bootstrap")
    draws = []
    for _ in range(BOOTSTRAPS):
        weights = Counter(rng.choices(seeds, k=len(seeds)))
        draws.append(sum(cells[i, j] * wi * wj for i, wi in weights.items() for j, wj in weights.items())
                     / len(seeds) ** 2)
    cuts = quantiles(draws, n=40, method="inclusive")
    return {"change": fmean(cells.values()), "paired_bootstrap_95": [cuts[0], cuts[-1]],
            "aggregation": "within-setting concordance, equal weight across settings",
            "resampling_unit": "matched population seed"}


def _summary(rows):
    result = repair._results(rows)
    cells = {arm: [row for row in rows if row["mode"] == arm] for arm in ARMS}
    result["paired"]["by_profile"] = {
        profile: calibration._paired(*[[r for r in cells[arm] if r["profile"] == profile] for arm in ("old", "new")])
        for profile in diagnostic.ORDER
    }
    result["paired"]["high_concordance"] = _paired_concordance(rows)
    settings = sorted({r["setting"] for r in rows})
    macro = {arm: {pair: fmean(behavior._adjacent([r for r in cells[arm] if r["setting"] == setting])[pair]
                              for setting in settings)
                   for pair in result["pair_concordance"][arm]} for arm in ARMS}
    result["within_setting_macro_concordance"] = macro
    criteria = {
        "individualistic_error_lower": result["paired"]["individualistic"]["paired_bootstrap_95_degrees"][1] < 0,
        "high_pair_retained": (macro["new"][HIGH] >= HIGH_FLOOR
                               and result["paired"]["high_concordance"]["paired_bootstrap_95"][0] >= -HIGH_MARGIN),
    }
    result["transfer_criteria"] = {"both_met": all(criteria.values()), **criteria}
    return result


def _protocol(archive, previous, qwen):
    modules = (svo, timing, diagnostic, relative, giving, balance, calibration, extension, repair)
    return {
        "version": VERSION, "prior_repair": str(archive), "prior_plan_sha256": digest(previous),
        "calibrator_sha256": previous["calibrator_sha256"], "models": {"qwen": qwen},
        "source_sha256": {module.__name__: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                          for module in modules},
        "slider_sha256": digest(slider_form()),
        "runs": [{"name": f"{setting}-seed-{seed}", "setting": setting,
                  "config": _frozen_config(setting, seed, qwen["model"])}
                 for setting in SETTINGS for seed in SEEDS],
        "seeds": list(SEEDS), "settings": list(SETTINGS), "frozen_day": timing.DAY,
        "arms": list(ARMS), "behavior_choices_per_role": 24, "planned_roles": len(SEEDS) * len(SETTINGS) * timing.STUDENTS,
        "pairing": "the same 24 realized allocation choices and one original six-item response are shared within a role",
        "blinding": "questionnaires receive an anonymous ID, the estimated preference and the item options only",
        "criteria": {"individualistic": "upper endpoint of the paired 95% MAE change interval below zero",
                     "high_pair_floor": HIGH_FLOOR, "high_pair_noninferiority_margin": HIGH_MARGIN,
                     "high_pair_interval": "lower endpoint of the paired 95% concordance change interval",
                     "bootstrap_draws": BOOTSTRAPS, "cluster_unit": "population seed, paired across the three settings"},
    }


def _recovery(root, plan, requested):
    path = root / "runner-recovery.json"
    if not path.exists() and requested:
        prior = timing._read(root / "slider-transfer.json")
        errors = prior["simulation"]["failures"]
        if (prior["plan_sha256"] != digest(plan) or not errors
                or any(row["reason"] != "invalid social model decision; audit retained, no rule fallback" for row in errors)):
            raise ValueError("format recovery requires a recorded model format failure on the unchanged plan")
        source = {timing._read(p)["contract"]["release"]["scenario_source_sha256"]
                  for p in (root / "simulations").glob("*/runner.json")}
        write_json(path, {"plan_sha256": digest(plan), "previous_source_sha256": sorted(source),
                          "failures": errors, "study_group_format_attempts": 4,
                          "purpose": "retry invalid decisions with a length reminder; preserve accepted runs and study arms"})
    if not path.exists():
        return None
    recovery = timing._read(path)
    if recovery["plan_sha256"] != digest(plan):
        raise ValueError("format recovery record does not match the frozen study")
    return recovery


def run(root, archive, workers, *, recover_formats=False):
    previous, trained = _archive(archive)
    qwen = local_role_profile()
    if qwen != previous["models"]["qwen"]:
        raise ValueError("transfer requires the same configured Qwen as the frozen repair")
    plan = _protocol(archive, previous, qwen)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "study-plan.json"
        if manifest.exists() and digest(timing._read(manifest)) != digest(plan):
            raise ValueError("the transfer plan changed after registration")
        if not manifest.exists():
            write_json(manifest, plan)
        final = root / "slider-transfer.json"
        report = {"status": "incomplete", "plan_sha256": digest(plan), "planned_roles": plan["planned_roles"]}
        recovery = _recovery(root, plan, recover_formats)
        if recovery:
            report["format_recovery"] = recovery
        roles, source, failures = _simulate(root / "simulations", plan, workers, recovery)
        report["simulation"] = {"completed_runs": len(source), "source": source, "failures": failures}
        if failures:
            write_json(final, report)
            return report
        if len(roles) != plan["planned_roles"] or len({r["alias"] for r in roles}) != len(roles):
            raise ValueError("the complete transfer cohort has an unexpected roster")
        write_json(root / "cohort.json", roles)
        report["cohort_sha256"] = digest(roles)
        records, failures = repair._simulate(root / "behavior", plan, "transfer", roles, workers)
        report["behavior"] = {"completed_roles": len(records), "failures": failures}
        if failures:
            write_json(final, report)
            return report
        report["behavior"]["record_sha256"] = digest(records)
        mapping = {}
        for role in roles:
            alias = role["alias"]
            mapping[alias] = role["setting"]
            role["survey"], _ = behavior._fit(role, records[alias])
        rows, failures = repair._measurement_split(root, plan, trained, "transfer", roles, workers)
        for row in rows:
            row["setting"] = mapping[row["alias"]]
        extension._csv(root / "figure10-slider-transfer-points.csv", rows)
        report["measurement"] = {"complete_roles": sum(row["mode"] == "new" for row in rows), "failures": failures}
        if not failures:
            report["pooled"] = _summary(rows)
            report["settings"] = {setting: _summary([r for r in rows if r["setting"] == setting])
                                  for setting in SETTINGS}
            report["status"] = "complete"
        write_json(final, report)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the frozen Qwen Slider protocol on new seeds and settings")
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--recover-formats", action="store_true")
    args = parser.parse_args(argv)
    report = run(args.directory.resolve(), args.prior.resolve(), args.workers, recover_formats=args.recover_formats)
    return int(report["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
