"""Freeze matched policy experiments under different contact structures."""

import argparse
import copy
import json
from pathlib import Path

from .comparison import freeze_plan
from .sensitivity import compare_batches

PROFILES = {
    "class_only": {"topology": "campus", "dorm_size": 1, "club_count": 0, "cross_class_friends": 0},
    "residential": {"topology": "campus", "dorm_size": 4, "club_count": 0, "cross_class_friends": 0},
    "connected": {"topology": "campus", "dorm_size": 4, "club_count": 3, "cross_class_friends": 1},
}


def make_plans(plan, profiles):
    base = freeze_plan(plan)
    if (len(base["conditions"]) < 2 or base.get("comparison_axis") == "game_master"
            or not 2 <= len(profiles) <= 3 or len(set(profiles)) != len(profiles)
            or any(profile not in PROFILES for profile in profiles)):
        raise ValueError("select 2 or 3 distinct network profiles for a policy or exposure comparison")
    if len(base["runs"]) * len(profiles) > 200:
        raise ValueError("network study must contain at most 200 runs")
    result = []
    for profile in profiles:
        variant = copy.deepcopy(base)
        for run in variant["runs"]:
            run["config"]["network_config"] = {**run["config"].get("network_config", {}), **PROFILES[profile]}
        result.append({"profile": profile, "plan": freeze_plan(variant)})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="校园关系网络的配对政策实验")
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("plan", type=Path)
    plan.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    plan.add_argument("--output", type=Path, required=True)
    compare = sub.add_parser("compare")
    compare.add_argument("batches", type=Path, nargs="+")
    compare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        variants = make_plans(json.loads(args.plan.read_text(encoding="utf-8")), args.profiles)
        args.output.mkdir(parents=True, exist_ok=False)
        for item in variants:
            (args.output / f"{item['profile']}.json").write_text(
                json.dumps(item["plan"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"profiles": args.profiles, "runs": sum(len(item["plan"]["runs"]) for item in variants)}))
    else:
        report = compare_batches(args.batches, "network_profile")
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        print(json.dumps({"report": str(args.output), "variants": len(report["variants"])}))


if __name__ == "__main__":
    main()
