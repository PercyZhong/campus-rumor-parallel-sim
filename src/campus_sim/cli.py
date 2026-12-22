"""Local rule experiments and result export."""

import argparse
import asyncio
import json
from pathlib import Path

from .analysis import export, verify_resume
from .analysis_agent import batch_evidence
from .comparison import completed_gm_conditions, freeze_plan, level, validate_plan
from .models import local_settings
from .naming import run_stem
from .paired_experiments import aggregate_conditions
from .plan import build
from .repeat_plan import expand_plan, reference_condition, repetition_count, validate_revision
from .support_reminder import AXIS as REMINDER_AXIS
from .support_reminder import CHECKPOINT
from .svo_settings import SETTINGS as SVO_SETTINGS
from .svo_study import AXIS as SVO_AXIS
from .svo_study import CONDITIONS as SVO_CONDITIONS
from .svo_study import SCENARIO as SVO_SCENARIO
from .transfer_longitudinal import AXIS as LONGITUDINAL_AXIS


def _config(path, seed=None, days=None, provider=None, model=None, max_calls=None, temperature=None):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if seed is not None:
        config["seed"] = seed
    if days is not None:
        config["end"] = days
    if provider is not None:
        if provider == "local" and model is None:
            model = local_settings()["model"]
        config.update(driver="rule" if config.get("scenario") == SVO_SCENARIO else "llm",
                      model_provider=provider, model_id=model,
                      max_model_calls=max_calls)
        if temperature is not None:
            config["model_temperature"] = temperature
    return config


def _model_options(parser):
    parser.add_argument("--provider", choices=("local", "deepseek", "qwen", "openai", "gemini", "anthropic"))
    parser.add_argument("--model")
    parser.add_argument("--max-model-calls", type=int)
    parser.add_argument("--temperature", type=float, default=None)


def _svo_plan(args):
    provider = args.provider or "local"
    if provider != "local" and args.model is None:
        raise ValueError("an explicit model is required for a non-local SVO provider")
    model = args.model or local_settings()["model"]
    setting = getattr(args, "setting", None)
    students = 8 if setting is not None else 4
    default_calls = students * args.days * 4 if setting is not None else students * args.days + 2
    config = {"scenario": SVO_SCENARIO, "condition": "baseline", "n_students": students,
              "n_staff": 1, "class_size": students, "end": args.days, "driver": "rule",
              "specialized_driver": "llm", "model_provider": provider, "model_id": model,
              "max_model_calls": default_calls if args.max_model_calls is None else args.max_model_calls,
              "model_temperature": 0.2 if args.temperature is None else args.temperature,
              **({"svo_setting": setting} if setting is not None else {})}
    seeds = args.seed or [11, 22, 33]
    plan = {"comparison_axis": SVO_AXIS, "reference_condition": "direct",
            "conditions": list(SVO_CONDITIONS), "seeds": seeds,
            "runs": [{"name": f"svo-{mode}-seed{seed}", "config": {**config, "seed": seed, SVO_AXIS: mode}}
                     for seed in seeds for mode in SVO_CONDITIONS]}
    return freeze_plan(expand_plan(plan, repetitions=args.repetitions, model_revision=args.model_revision))


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--config", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--seed", type=int)
    run.add_argument("--days", type=int)
    run.add_argument("--source")
    run.add_argument("--step", type=int)
    _model_options(run)
    batch = sub.add_parser("batch")
    batch.add_argument("--configs", default="configs")
    batch.add_argument("--plan")
    batch.add_argument("--output", default="runs/experiment")
    batch.add_argument("--repetitions", type=int)
    batch.add_argument("--reference-condition")
    batch.add_argument("--model-revision")
    _model_options(batch)
    svo_plan = sub.add_parser("svo-plan")
    svo_plan.add_argument("--seed", type=int, action="append")
    svo_plan.add_argument("--days", type=int, default=4)
    svo_plan.add_argument("--setting", choices=SVO_SETTINGS)
    svo_plan.add_argument("--repetitions", type=int, default=1)
    svo_plan.add_argument("--model-revision")
    _model_options(svo_plan)
    svo_measure = sub.add_parser("svo-measure")
    svo_measure.add_argument("batch_dir")
    svo_measure.add_argument("--preview", action="store_true")
    svo_measure.add_argument("--model")
    svo_measure.add_argument("--max-model-calls", type=int)
    svo_measure.add_argument("--measurement-id", default="svo-study-v1")
    svo_measure.add_argument("--model-revision", default="unversioned")
    analyzed = sub.add_parser("export")
    analyzed.add_argument("run_dir")
    trajectory = sub.add_parser("trajectory-report")
    trajectory.add_argument("run_dir")
    check = sub.add_parser("verify-resume")
    check.add_argument("original")
    check.add_argument("resumed")
    matrix = sub.add_parser("matrix-report")
    matrix.add_argument("--root", default="runs")
    matrix_run_v069 = sub.add_parser("matrix-run-v069")
    matrix_run_v069.add_argument("--root", default="runs")
    matrix_run_v069.add_argument("--driver", choices=("rule", "qwen", "deepseek"),
                                 default="rule")
    matrix_report_v069 = sub.add_parser("matrix-report-v069")
    matrix_report_v069.add_argument("--root", default="runs")
    matrix_report_v069.add_argument("--driver", choices=("rule", "qwen", "deepseek"),
                                    default="rule")
    matrix_run_v070 = sub.add_parser("matrix-run-v070")
    matrix_run_v070.add_argument("--root", default="runs")
    matrix_run_v070.add_argument("--driver", choices=("rule", "qwen", "deepseek"),
                                 default="rule")
    matrix_report_v070 = sub.add_parser("matrix-report-v070")
    matrix_report_v070.add_argument("--root", default="runs")
    matrix_report_v070.add_argument("--driver", choices=("rule", "qwen", "deepseek"),
                                    default="rule")
    matrix_run_v073 = sub.add_parser("matrix-run-v073")
    matrix_run_v073.add_argument("--root", default="runs")
    matrix_run_v073.add_argument("--driver", choices=("rule", "qwen", "deepseek"), default="rule")
    matrix_report_v073 = sub.add_parser("matrix-report-v073")
    matrix_report_v073.add_argument("--root", default="runs")
    matrix_report_v073.add_argument("--driver", choices=("rule", "qwen", "deepseek"), default="rule")
    web = sub.add_parser("web")
    web.add_argument("--output", default="runs/workbench")
    web.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if args.command == "svo-plan":
        try:
            print(json.dumps(_svo_plan(args), indent=2, ensure_ascii=False))
        except (ValueError, TypeError) as error:
            parser.error(str(error))
        return 0
    if args.command == "svo-measure":
        from .svo_measurement import measure_batch

        if not args.preview and (args.max_model_calls is None or args.max_model_calls < 1):
            parser.error("svo-measure requires --preview or a positive --max-model-calls")
        result = measure_batch(args.batch_dir, model=args.model, max_calls=args.max_model_calls,
                               preview=args.preview, measurement_id=args.measurement_id,
                               model_revision=args.model_revision)
        print(json.dumps(result, ensure_ascii=False))
        return 1 if result.get("status") == "incomplete" else 0
    if args.command in {"run", "batch"}:
        if args.provider is None and (args.model is not None or args.max_model_calls is not None or args.temperature is not None):
            parser.error("--model and --max-model-calls require --provider")
        if args.provider is not None and (args.max_model_calls is None or (
                args.model is None and args.provider != "local")):
            parser.error("--provider requires --max-model-calls; non-local providers also require --model")
    if args.command == "web":
        from .web import serve
        serve(args.output, args.port)
        return 0
    if args.command == "export":
        print(json.dumps(export(args.run_dir), ensure_ascii=False))
        return 0
    if args.command == "trajectory-report":
        from .analysis import trajectory_report
        print(json.dumps(trajectory_report(args.run_dir), ensure_ascii=False))
        return 0
    if args.command == "verify-resume":
        print(json.dumps(verify_resume(args.original, args.resumed)))
        return 0
    if args.command == "matrix-report":
        from .matrix import build_report
        report = build_report(args.root)
        output = Path(args.root) / "v063-matrix-report.json"
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"runs": report["found_runs"], "report": str(output)}, ensure_ascii=False))
        return 0
    if args.command == "matrix-run-v069":
        from .matrix_v069 import run_matrix
        completed = run_matrix(args.root, args.driver)
        print(json.dumps({"driver": args.driver, "runs": len(completed)}, ensure_ascii=False))
        return 0
    if args.command == "matrix-report-v069":
        from .matrix_v069 import build_report
        report = build_report(args.root, args.driver)
        output = Path(args.root) / f"v069-matrix-{args.driver}-report.json"
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")
        print(json.dumps({"driver": args.driver, "runs": report["found_runs"],
                          "report": str(output)}, ensure_ascii=False))
        return 0
    if args.command == "matrix-run-v070":
        from .matrix_v070 import run_matrix
        completed = run_matrix(args.root, args.driver)
        print(json.dumps({"driver": args.driver, "runs": len(completed)}, ensure_ascii=False))
        return 0
    if args.command == "matrix-report-v070":
        from .matrix_v070 import build_report
        report = build_report(args.root, args.driver)
        output = Path(args.root) / f"v070-matrix-{args.driver}-report.json"
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")
        print(json.dumps({"driver": args.driver, "runs": report["found_runs"],
                          "report": str(output)}, ensure_ascii=False))
        return 0
    if args.command == "matrix-run-v073":
        from .matrix_v073 import run_matrix
        completed = run_matrix(args.root, args.driver)
        print(json.dumps({"driver": args.driver, "runs": len(completed)}, ensure_ascii=False))
        return 0
    if args.command == "matrix-report-v073":
        from .matrix_v073 import build_report
        report = build_report(args.root, args.driver)
        output = Path(args.root) / f"v073-matrix-{args.driver}-report.json"
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"driver": args.driver, "runs": report["found_runs"], "report": str(output)}, ensure_ascii=False))
        return 0
    from society0.kernel.runner import run_plan
    if args.command == "run":
        config = _config(args.config, args.seed, args.days,
                         args.provider, args.model, args.max_model_calls, args.temperature)
        result = asyncio.run(run_plan(args.output, build(
            config, gm_audit_path=Path(args.output) / "game-master-audit.jsonl"), source=args.source, step=args.step))
        print(json.dumps({"runner": result, "summary": export(args.output)}, ensure_ascii=False))
        return 0
    root = Path(args.output)
    summaries = []
    if args.plan:
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        conditions = plan["conditions"]
        seeds = plan["seeds"]
        runs = plan["runs"]
        comparison_axis = plan.get("comparison_axis", "policy")
        if comparison_axis == SVO_AXIS and args.provider is not None:
            parser.error("freeze the SVO model settings with svo-plan")
    else:
        comparison_axis = "policy"
        conditions = ("baseline", "outreach", "easier_access", "targeted_outreach")
        seeds = (11, 22, 33)
        runs = []
        for condition in conditions:
            for seed in seeds:
                config = _config(Path(args.configs) / f"{condition}.json", seed,
                                 provider=args.provider, model=args.model,
                                 max_calls=args.max_model_calls, temperature=args.temperature)
                runs.append({"name": run_stem(condition, seed, config), "config": config})
    plan = {**(plan if args.plan else {}), "comparison_axis": comparison_axis,
            "conditions": list(conditions), "seeds": list(seeds), "runs": runs}
    if args.repetitions is not None:
        current = repetition_count(plan)
        if current == 1:
            plan = expand_plan(plan, repetitions=args.repetitions,
                reference=args.reference_condition or plan.get("reference_condition"),
                model_revision=args.model_revision or plan.get("model_revision"))
        elif args.repetitions != current:
            raise ValueError("an expanded plan already declares its repetition count")
    if args.reference_condition is not None:
        plan["reference_condition"] = args.reference_condition
    if args.model_revision is not None:
        plan["model_revision"] = validate_revision(args.model_revision)
    plan = freeze_plan(plan)
    runs = plan["runs"]
    root.mkdir(parents=True, exist_ok=True)
    resolved_plan = root / "resolved-plan.json"
    with resolved_plan.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    gm_checks = []
    checkpoints = {}
    if comparison_axis == REMINDER_AXIS:
        runs = sorted(runs, key=lambda item: item["config"][REMINDER_AXIS] != "none")
    for item in runs:
        path = root / item["name"]
        options, restore = {}, {}
        if comparison_axis == REMINDER_AXIS:
            key = (item["config"]["seed"], item.get("repetition", 1))
            if item["config"][REMINDER_AXIS] == "none":
                def record_checkpoint(day, calls, key=key, path=path):
                    if day == CHECKPOINT:
                        checkpoints[key] = (path, calls)
                options["on_settle"] = record_checkpoint
            else:
                source, calls = checkpoints[key]
                options["model_calls_offset"] = calls
                restore.update(source=source, step=CHECKPOINT)
        plan_for_run = build(item["config"], gm_audit_path=path / "game-master-audit.jsonl", **options)
        asyncio.run(run_plan(path, plan_for_run, **restore))
        summary = export(path)
        summaries.append(summary)
        gm_checks.append({"name": item["name"], **completed_gm_conditions(
            path, item["config"], summary, plan.get("gm_protocol"), require_manifest=comparison_axis == "game_master")})
    aggregate = {}
    for condition in conditions:
        subset = [s for s in summaries if (s["school_bullying"]["teacher_strategy"]
                  if comparison_axis == "bullying_teacher" else level(s, comparison_axis)) == condition]
        aggregate[condition] = {}
        for metric in ("requested_count", "requested_rate", "supported_count", "supported_rate",
                       "completed_wait_mean_days", "low_connection_7d_count",
                       "low_connection_7d_rate"):
            values = [s[metric] for s in subset if s[metric] is not None]
            aggregate[condition][metric] = {"mean": sum(values) / len(values) if values else None,
                                            "min": min(values) if values else None,
                                            "max": max(values) if values else None,
                                            "n_seeds": len(values)}
        for metric in ("stress_change_distribution", "mood_distribution"):
            values = [s[metric]["mean"] for s in subset if metric in s]
            aggregate[condition][metric + "_mean"] = {
                "mean": sum(values) / len(values) if values else None,
                "min": min(values) if values else None,
                "max": max(values) if values else None,
                "n_seeds": len(values),
            }
        if comparison_axis == "bullying_teacher":
            for metric in ("incident_count", "intervention_count"):
                values = [s["school_bullying"][metric] for s in subset]
                aggregate[condition][metric] = {
                    "mean": sum(values) / len(values), "n_seeds": len(values)}
            for key in ("self_esteem", "safety", "belonging"):
                values = [s["school_bullying"]["target_metrics"][key]["mean_change"]
                          for s in subset]
                aggregate[condition][key + "_mean_change"] = {
                    "mean": sum(values) / len(values), "n_seeds": len(values)}
        if subset and subset[0].get("scenario") == "family_economic_pressure":
            for choice in ("connect", "withdraw", "status_compete"):
                values = [s["family_economic_pressure"]["choice_rates"][choice]
                          for s in subset]
                aggregate[condition][choice + "_rate"] = {
                    "mean": sum(values) / len(values), "n_seeds": len(values)}
            for key in ("self_esteem", "social_comparison"):
                values = [s["family_economic_pressure"]["state_metrics"][key]
                          ["mean_change"] for s in subset]
                aggregate[condition][key + "_mean_change"] = {
                    "mean": sum(values) / len(values), "n_seeds": len(values)}
        if subset and subset[0].get("scenario") == "romantic_rejection":
            for key in ("rejection_rate", "rejected_count"):
                values = [s["romantic_rejection"][key] for s in subset]
                aggregate[condition][key] = {
                    "mean": sum(values) / len(values), "n_seeds": len(values)}
            for key in ("self_esteem", "positive_affect", "negative_affect"):
                values = [s["romantic_rejection"]["state_metrics"][key]
                          ["mean_change"] for s in subset]
                aggregate[condition][key + "_mean_change"] = {
                    "mean": sum(values) / len(values), "n_seeds": len(values)}
        if subset and subset[0].get("scenario") == "school_refusal":
            for key in ("avoidance_rate", "absence_rate", "intervention_count"):
                values = [s["school_refusal"][key] for s in subset]
                aggregate[condition][key] = {
                    "mean": sum(values) / len(values) if values else None,
                    "n_seeds": len(values)}
            for key in ("school_anxiety", "low_mood", "social_avoidance", "stress"):
                values = [s["school_refusal"]["state_metrics"][key]["mean_change"]
                          for s in subset]
                aggregate[condition][key + "_mean_change"] = {
                    "mean": sum(values) / len(values) if values else None,
                    "n_seeds": len(values)}
        if subset and subset[0].get("scenario") == "peer_pressure":
            for key in ("conform_risky", "resist", "withdraw"):
                values = [s["peer_pressure"]["choice_rates"][key] for s in subset]
                aggregate[condition][key + "_rate"] = {
                    "mean": sum(values) / len(values), "n_seeds": len(values)}
            for key in ("evaluation_fear", "self_esteem", "stress"):
                values = [s["peer_pressure"]["state_metrics"][key]["mean_change"]
                          for s in subset]
                aggregate[condition][key + "_mean_change"] = {
                    "mean": sum(values) / len(values), "n_seeds": len(values)}
        if subset and subset[0].get("scenario") == "rumor_spread":
            for key in ("unique_reach_rate", "transmission_count"):
                values = [s["rumor_spread"][key] for s in subset]
                aggregate[condition][key] = {
                    "mean": sum(values) / len(values), "n_seeds": len(values)}
            for key in ("loneliness", "stress", "self_esteem", "trust"):
                values = [s["rumor_spread"]["state_metrics"][key]["mean_change"]
                          for s in subset]
                aggregate[condition][key + "_mean_change"] = {
                    "mean": sum(values) / len(values), "n_seeds": len(values)}
    packet = batch_evidence(root, resolved_plan, include_pairs=True)
    if comparison_axis in {REMINDER_AXIS, SVO_AXIS} or repetition_count(plan) > 1 or summaries[0]["scenario"] in {"transfer_integration", "intergroup_bias", "discipline", "academic_integrity"}:
        aggregate = aggregate_conditions(plan, {item["name"]: summary for item, summary in zip(runs, summaries)})
    comparison = {"schema_version": 1, "runs": summaries, "by_condition": aggregate,
                  "repetitions": repetition_count(plan), "reference_condition": reference_condition(plan),
                  "model_revision": plan.get("model_revision"),
                  "executions": [{"name": item["name"], "seed": item["config"]["seed"],
                                  "repetition": item.get("repetition", 1)} for item in runs],
                  "paired_analysis": packet["paired_analysis"],
                  **({"support_reminder_comparison": packet["support_reminder_comparison"]}
                     if comparison_axis == REMINDER_AXIS else {}),
                  **({"transfer_longitudinal_comparison": packet["transfer_longitudinal_comparison"]}
                     if comparison_axis == LONGITUDINAL_AXIS else {}),
                  "captured_versions": packet["metadata"].get("captured_versions"),
                  "resolved_plan": resolved_plan.name,
                  "gm_comparison": {**validate_plan(plan), "runs": gm_checks},
                  "conditions": list(conditions), "seeds": list(seeds),
                  "comparison_axis": comparison_axis,
                  "scenario": summaries[0]["scenario"] if summaries else None,
                  "interpretation": "uncalibrated model-internal scenario results; seed repeats imply no significance"}
    root.mkdir(parents=True, exist_ok=True)
    (root / "comparison.json").write_text(json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"runs": len(summaries), "comparison": str(root / "comparison.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
