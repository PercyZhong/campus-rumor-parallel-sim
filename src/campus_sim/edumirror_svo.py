"""Parallel execution of the classroom SVO replications."""

import argparse
import asyncio
import fcntl
import json
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .analysis import export
from .analysis_agent import batch_evidence
from .cli import _svo_plan
from .domain import Config
from .llm_roles import write_json
from .paired_experiments import aggregate_conditions
from .plan import build
from .svo_measurement import measure_batch
from .svo_settings import SETTINGS


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _comparison(root, plan, summaries):
    evidence = batch_evidence(root, root / "resolved-plan.json", include_pairs=True)
    return {"by_condition": aggregate_conditions(plan, summaries), "paired_analysis": evidence["paired_analysis"]}


def _simulate(root, item, runner_plan):
    from society0.kernel.runner import run_plan

    path = root / item["name"]
    days = item["config"]["end"]
    if path.exists():
        status = _read(path / "runner-status.json")
        if status["status"] == "completed" and status["complete_step"] == days:
            actual = _read(path / "runner.json")["contract"]
            if (actual["release"] != runner_plan.contract.release
                    or Config.parse(actual["configuration"]["plugins"]["campus"]) != Config.parse(item["config"])):
                raise ValueError("completed SVO simulation differs from the frozen study")
            return export(path)
        archive = root / "failed-attempts"
        archive.mkdir(exist_ok=True)
        path.rename(archive / f"{path.name}-{uuid.uuid4().hex[:8]}")
    asyncio.run(run_plan(path, runner_plan))
    return export(path)


def simulate(root, plan, workers):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        target = root / "resolved-plan.json"
        if target.exists():
            if _read(target) != plan:
                raise ValueError("classroom SVO plan changed after capture")
        else:
            write_json(target, plan)
        runner_plans = [(item, build(item["config"])) for item in plan["runs"]]
        complete, failed = {}, {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(_simulate, root, item, runner_plan): item["name"]
                    for item, runner_plan in runner_plans}
            for future in as_completed(jobs):
                name = jobs[future]
                try:
                    complete[name] = future.result()
                    print(f"{root.name}: {name} completed ({len(complete)}/{len(jobs)})", flush=True)
                except (ValueError, RuntimeError, OSError) as error:
                    failed[name] = type(error).__name__
                    print(f"{root.name}: {name} failed ({type(error).__name__})", flush=True)
        result = {"complete": sorted(complete), "failed": failed}
        if not failed:
            result.update(_comparison(root, plan, complete))
        write_json(root / "classroom-svo-comparison.json", result)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run SVO in classroom collaboration or leader election")
    parser.add_argument("setting", choices=SETTINGS)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--days", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--model-revision", default="local-project-qwen")
    parser.add_argument("--max-model-calls", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--measure", action="store_true")
    mode.add_argument("--measure-only", action="store_true")
    args = parser.parse_args(argv)
    args.model, args.provider, args.temperature = None, "local", None
    if not 1 <= args.workers <= 8:
        parser.error("workers must be 1–8")
    root = args.directory.resolve()
    if args.measure_only:
        plan = _read(root / "resolved-plan.json")
        if any(item["config"].get("svo_setting") != args.setting for item in plan["runs"]):
            raise ValueError("selected setting differs from the archived SVO experiment")
        summaries = {item["name"]: _read(root / item["name"] / "summary.json") for item in plan["runs"]}
        report = {"complete": sorted(summaries), "failed": {}, **_comparison(root, plan, summaries)}
        write_json(root / "classroom-svo-comparison.json", report)
    else:
        plan = _svo_plan(args)
        report = simulate(root, plan, args.workers)
    if report["failed"]:
        return 1
    if args.measure or args.measure_only:
        tag = f"svo-{args.setting}-v1"
        revision = plan.get("model_revision") or args.model_revision
        preview = measure_batch(root, preview=True, measurement_id=tag, model_revision=revision,
                                workers=args.workers)
        report = measure_batch(root, max_calls=max(1, preview["required_calls"] * 3),
                               measurement_id=tag, model_revision=revision, workers=args.workers)
        print(json.dumps(report, ensure_ascii=False), flush=True)
        return int(report["status"] != "complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
