"""Reproducible offline performance comparison for rule-based rumor diffusion."""

import argparse
import csv
import hashlib
import json
import multiprocessing
import os
import platform
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from .domain import unit
from .rumor_spread import (
    RESPONSES,
    apply_rumor_effect,
    frontier_rumor_signals,
    rule_rumor_reply,
    rumor_adjacency,
    scan_rumor_signals,
)

CLASS_SIZE = 20
DORM_SIZE = 4
CLUB_COUNT = 16
PROCESS_START = "spawn"


@dataclass(frozen=True)
class Workload:
    student_classes: dict[str, int]
    edges: tuple[tuple[str, str], ...]
    class_sizes: dict[int, int]
    targets: dict[int, str]
    initial_exposures: dict[str, str]


def make_workload(size, graph_seed):
    """Build sparse class, dorm and club rings with one cross-class draw per student."""
    rng = random.Random(graph_seed)
    width = max(3, len(str(size - 1)))
    students = [f"s{index:0{width}d}" for index in range(size)]
    classes = [students[i:i + CLASS_SIZE] for i in range(0, size, CLASS_SIZE)]
    dorms = [students[i:i + DORM_SIZE] for i in range(0, size, DORM_SIZE)]
    clubs = [[] for _ in range(CLUB_COUNT)]
    for sid in students:
        clubs[rng.randrange(CLUB_COUNT)].append(sid)
    edges = set()
    for group in classes + dorms + clubs:
        if len(group) > 1:
            edges.update(tuple(sorted((left, right)))
                         for left, right in zip(group, group[1:] + group[:1], strict=True))
    student_classes = {}
    for class_id, group in enumerate(classes):
        start = class_id * CLASS_SIZE
        for sid in group:
            student_classes[sid] = class_id
            if len(group) < size:
                peer_index = rng.randrange(size - len(group))
                if peer_index >= start:
                    peer_index += len(group)
                edges.add(tuple(sorted((sid, students[peer_index]))))
    return Workload(student_classes, tuple(sorted(edges)),
                    {i: len(group) for i, group in enumerate(classes)},
                    {i: group[-1] for i, group in enumerate(classes) if len(group) > 1},
                    {group[0]: group[0] for group in classes if len(group) > 1})


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")


def _student(states, seed, sid):
    if sid not in states:
        states[sid] = {"id": sid, "trust": unit(seed, "benchmark_initial_trust", sid),
                       "loneliness": 0.5, "self_esteem": 0.5, "stress": 0.5, "belonging": 0.5}
    return states[sid]


def simulate(workload, seed, *, days, level, algorithm):
    eligible = {sid for sid, group in workload.student_classes.items() if group in workload.targets}
    lookup = frontier_rumor_signals if algorithm == "frontier" else scan_rumor_signals
    neighbors = None
    states, reached, sharers, correctors = {}, set(), set(), set()
    response_counts = Counter()
    fingerprint = hashlib.sha256()
    signal_seconds = 0.0
    for day in range(1, days + 1):
        started = perf_counter()
        if day == 1:
            exposures = workload.initial_exposures if level > 0 else {}
            corrections = {}
        else:
            if neighbors is None or algorithm == "scan_rebuild":
                neighbors = rumor_adjacency(workload.student_classes, workload.edges,
                                            campus_network=True)
            exposures, corrections = lookup(neighbors, eligible, sharers, correctors)
        signal_seconds += perf_counter() - started

        reached.update(exposures)
        class_counts = Counter(workload.student_classes[sid] for sid in exposures)
        replies = {}
        for sid, source in exposures.items():
            group = workload.student_classes[sid]
            target = workload.targets[group] == sid
            reach = class_counts[group] / workload.class_sizes[group] if day > 1 and target else 0
            student = _student(states, seed, sid)
            reply = rule_rumor_reply(seed, day, student, level, source, corrections.get(sid))
            apply_rumor_effect(student, exposed=True, target=target, response=reply, reach=reach)
            replies[sid] = reply
        # Class-wide reach also affects a target without a direct exposure that day.
        if day > 1:
            for group, count in class_counts.items():
                sid = workload.targets[group]
                if sid not in exposures:
                    apply_rumor_effect(_student(states, seed, sid), exposed=False, target=True,
                                       response="none", reach=count / workload.class_sizes[group])
        sharers = {sid for sid, reply in replies.items() if reply == "share"}
        correctors = {sid for sid, reply in replies.items() if reply == "correct"}
        response_counts.update(replies.values())
        fingerprint.update(_canonical([day, exposures, corrections, replies]))
    fingerprint.update(_canonical(states))
    return {"seed": seed, "sha256": fingerprint.hexdigest(), "unique_reach": len(reached),
            "responses": {reply: response_counts[reply] for reply in RESPONSES},
            "signal_seconds": signal_seconds}


def _init_worker(workload, days, level):
    global _worker_simulate
    _worker_simulate = partial(simulate, workload, days=days, level=level, algorithm="frontier")


def _run_worker(seed):
    return _worker_simulate(seed)


def _trial(workload, seeds, *, days, level, algorithm, workers):
    started = perf_counter()
    if workers == 1:
        results = [simulate(workload, seed, days=days, level=level, algorithm=algorithm)
                   for seed in seeds]
    else:
        with ProcessPoolExecutor(max_workers=workers,
                                 mp_context=multiprocessing.get_context(PROCESS_START),
                                 initializer=_init_worker, initargs=(workload, days, level)) as pool:
            results = list(pool.map(_run_worker, seeds))
    elapsed = perf_counter() - started
    signal_seconds = sum(row.pop("signal_seconds") for row in results)
    return {"wall_seconds": elapsed, "signal_worker_seconds": signal_seconds}, results


def _run_size(size, args):
    workload = make_workload(size, args.graph_seed)
    modes = [("scan_rebuild", 1), ("scan_cached", 1),
             *(("frontier", workers) for workers in args.workers)]
    trials = {mode: [] for mode in modes}
    reference = None
    for repeat in range(args.repeats):
        # Rotate execution order while keeping the complete seed batch fixed.
        shift = repeat % len(modes)
        for algorithm, workers in modes[shift:] + modes[:shift]:
            timing, results = _trial(workload, args.seeds, days=args.days, level=args.level,
                                     algorithm=algorithm, workers=workers)
            if reference is None:
                reference = results
            for expected, actual in zip(reference, results, strict=True):
                if actual != expected:
                    raise ValueError(f"Propagation mismatch for {size} nodes, seed {expected['seed']}, "
                                     f"{algorithm} with {workers} workers on trial {repeat + 1}")
            trials[algorithm, workers].append(timing)
            print(f"{size:>6} nodes | {algorithm:<12} | {workers:>2} workers | "
                  f"trial {repeat + 1}/{args.repeats}: {timing['wall_seconds']:.3f} s", flush=True)

    medians = {mode: median(row["wall_seconds"] for row in timings)
               for mode, timings in trials.items()}
    rows = []
    for (algorithm, workers), timings in trials.items():
        seconds = medians[algorithm, workers]
        rows.append({
            "algorithm": algorithm, "workers": workers, "median_wall_seconds": seconds,
            "min_wall_seconds": min(row["wall_seconds"] for row in timings),
            "max_wall_seconds": max(row["wall_seconds"] for row in timings),
            "median_signal_worker_seconds": median(row["signal_worker_seconds"] for row in timings),
            "seeds_per_second": len(args.seeds) / seconds,
            "speedup_vs_rebuild": medians["scan_rebuild", 1] / seconds,
            "speedup_vs_cached_scan": medians["scan_cached", 1] / seconds,
            "speedup_vs_serial_frontier": medians["frontier", 1] / seconds,
            "trials": timings,
        })
    return {"nodes": size, "edges": len(workload.edges),
            "graph_sha256": hashlib.sha256(
                _canonical([workload.student_classes, workload.edges])).hexdigest(),
            "mean_unique_reach": mean(row["unique_reach"] for row in reference),
            "matched_seed_runs": len(reference) * (len(modes) * args.repeats - 1),
            "seed_results": reference, "measurements": rows}


def _environment():
    cpu_model = platform.processor()
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition(":")
            if name.strip() == "model name":
                cpu_model = value.strip()
                break
    return {"python": platform.python_version(), "platform": platform.platform(),
            "cpu_model": cpu_model, "logical_cpus": os.cpu_count(),
            "process_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for benchmark.json and benchmark.csv")
    parser.add_argument("--sizes", type=int, nargs="+", default=(100, 1_000, 10_000))
    parser.add_argument("--workers", type=int, nargs="+", default=(1, 2, 4, 8))
    parser.add_argument("--days", type=int, default=20)
    parser.add_argument("--level", type=float, default=0.65)
    parser.add_argument("--seeds", type=int, nargs="+", default=tuple(range(11, 27)))
    parser.add_argument("--graph-seed", type=int, default=2026)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if min(args.sizes) < 2 or args.days < 1 or args.repeats < 1 or not 0 <= args.level <= 1:
        parser.error("sizes must be at least 2, days and repeats positive, and level within [0, 1]")
    if min(args.workers) != 1 or max(args.workers) > len(args.seeds):
        parser.error("workers must include 1 and be between 1 and the seed count")
    if any(len(values) != len(set(values)) for values in (args.sizes, args.workers, args.seeds)):
        parser.error("sizes, worker counts and seeds must be distinct within each list")
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"output directory already exists: {args.output}")
    source_dir = Path(__file__).parent
    report = {
        "version": 1, "environment": _environment(),
        "parameters": {"sizes": args.sizes, "workers": args.workers, "days": args.days,
                       "level": args.level, "seeds": args.seeds, "graph_seed": args.graph_seed,
                       "repeats": args.repeats, "class_size": CLASS_SIZE, "dorm_size": DORM_SIZE,
                       "club_count": CLUB_COUNT, "process_start": PROCESS_START},
        "source_sha256": {name: hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
                          for name in ("domain.py", "rumor_spread.py", "rumor_benchmark.py")},
        "results": [_run_size(size, args) for size in args.sizes],
    }
    (args.output / "benchmark.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    rows = [{"nodes": size["nodes"], "edges": size["edges"], "mean_unique_reach": size["mean_unique_reach"],
             **{key: value for key, value in row.items() if key != "trials"}}
            for size in report["results"] for row in size["measurements"]]
    with (args.output / "benchmark.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
