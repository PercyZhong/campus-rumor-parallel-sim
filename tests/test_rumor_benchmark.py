import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from campus_sim.rumor_benchmark import make_workload, simulate
from campus_sim.rumor_spread import frontier_rumor_signals, rumor_adjacency, scan_rumor_signals

PROJECT = Path(__file__).resolve().parents[1]


def test_frontier_preserves_source_priority_and_corrections_for_singleton_class():
    classes = {"a": 0, "b": 0, "c": 1, "d": 1, "e": 2}
    neighbors = rumor_adjacency(classes, [("d", "a"), ("d", "b"), ("c", "d"), ("c", "e")],
                                campus_network=True)
    eligible = set(classes) - {"e"}
    expected = {"d": "a"}, {"a": ["d"], "b": ["d"], "c": ["d"], "d": ["c"], "e": ["c"]}
    for lookup in (scan_rumor_signals, frontier_rumor_signals):
        assert lookup(neighbors, eligible, {"b", "a"}, {"d", "c"}) == expected
        assert lookup(neighbors, eligible, {"c"}, set()) == ({"d": "c"}, {})


@pytest.mark.parametrize("level", [0, 0.65, 1])
def test_simulation_modes_match_with_a_partial_class(level):
    workload = make_workload(81, graph_seed=2026)
    assert workload == make_workload(81, graph_seed=2026)
    fingerprints = {}
    for algorithm in ("scan_rebuild", "scan_cached", "frontier"):
        result = simulate(workload, 17, days=12, level=level, algorithm=algorithm)
        result.pop("signal_seconds")
        fingerprints[algorithm] = result
    assert fingerprints["scan_rebuild"] == fingerprints["scan_cached"] == fingerprints["frontier"]
    assert (fingerprints["frontier"]["unique_reach"] > 0) == (level > 0)


def test_benchmark_cli_runs_in_spawned_processes_and_exports_results(tmp_path):
    output = tmp_path / "benchmark"
    subprocess.run([sys.executable, "-m", "campus_sim.rumor_benchmark", str(output),
                    "--sizes", "41", "--days", "3", "--seeds", "11", "12",
                    "--workers", "1", "2", "--repeats", "1"],
                   cwd=PROJECT, env={**os.environ, "PYTHONPATH": str(PROJECT / "src")},
                   check=True, capture_output=True, text=True)
    report = json.loads((output / "benchmark.json").read_text(encoding="utf-8"))
    size, = report["results"]
    assert size["matched_seed_runs"] == 6
    assert report["parameters"]["process_start"] == "spawn"
    assert [(row["algorithm"], row["workers"]) for row in size["measurements"]] == [
        ("scan_rebuild", 1), ("scan_cached", 1), ("frontier", 1), ("frontier", 2)]
    with (output / "benchmark.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    assert float(rows[2]["speedup_vs_serial_frontier"]) == 1
