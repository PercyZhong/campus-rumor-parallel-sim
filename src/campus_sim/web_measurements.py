"""Bounded Web entry points for existing independent measurement executors."""

import argparse
import json
import re
import sys
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from . import behavior_rater, surveyor
from .llm_roles import safe_failure, write_json
from .measurement_review import load_review_input
from .models import require_key
from .sensitivity import compare_batches
from .web_jobs import ExperimentJobs

FOLDERS = {"rater": "behavior-ratings", "surveyor": "survey-reports"}


class MeasurementWeb:
    def __init__(self, root, project, hidden):
        self.root, self.hidden = root, hidden
        self.folder = root / ".measurement-jobs"
        self.jobs = ExperimentJobs(self.folder, project)

    def target(self, name):
        if (not isinstance(name, str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*(/[A-Za-z0-9][A-Za-z0-9_.-]*)?", name)
                or name in self.hidden() or name.split("/")[0] in self.hidden()):
            raise ValueError("invalid or hidden measurement target")
        target = (self.root / name).resolve()
        if not target.is_relative_to(self.root) or not (target / "summary.json").is_file():
            raise ValueError("completed run required")
        return target

    def get(self, path, query):
        if path == "/api/measurements":
            run = self.target(query.get("name", [""])[0])
            relative = query.get("file", [None])[0]
            return verified_report(run, relative) if relative else {"reports": reports(run)}
        job = query.get("job", [""])[0]
        if not re.fullmatch(r"measure-[a-f0-9]{32}", job):
            raise ValueError("invalid measurement job")
        status = json.loads((self.folder / f"{job}.status.json").read_text(encoding="utf-8"))
        self.target(status["run"])
        result = self.folder / f"{job}.result.json"
        return {"status": status["status"], "can_cancel": self.jobs.can_cancel(job),
                "result": json.loads(result.read_text(encoding="utf-8")) if result.is_file() else None}

    def post(self, path, data):
        if path == "/api/sensitivity":
            names = data.get("batches")
            if not isinstance(names, list) or not 2 <= len(names) <= 5:
                raise ValueError("select 2 to 5 completed batches")
            for name in names:
                if (not isinstance(name, str) or not re.fullmatch(r"batch-[A-Za-z0-9_-]+", name)
                        or name in self.hidden()
                        or not (self.root / name).resolve().is_relative_to(self.root)):
                    raise ValueError("invalid or hidden batch")
            return compare_batches([self.root / name for name in names], data.get("parameter"))
        if path == "/api/measurement-cancel":
            return self.jobs.cancel(data.get("job"))
        run = self.target(data.get("name"))
        checked = preview(run, data)
        if data.get("action", "preview") == "preview":
            return checked
        if data.get("action") != "start":
            raise ValueError("invalid measurement action")
        budget = data.get("max_calls", 20)
        if type(budget) is not int or not 1 <= budget <= 500 or budget < checked["required_calls"]:
            raise ValueError("measurement budget must cover the preview and be between 1 and 500")
        key = data.get("api_key")
        if key is not None and (not isinstance(key, str) or not key.strip()
                               or len(key) > 512 or not key.isprintable()):
            raise ValueError("invalid local API key")
        if not key and checked["required_calls"]:
            require_key("local")
        role, settings = options(data)
        request = {"run": str(run), "role": role, "max_calls": budget,
                   "measurement_id": settings["measurement_id"], "model_revision": settings["model_revision"],
                   "max_packets": settings["max_packets"], "actor": data.get("actor", "s000")}
        self.folder.mkdir(exist_ok=True)
        job = f"measure-{uuid.uuid4().hex}"
        request_path = self.folder / f"{job}.request.json"
        result_path = self.folder / f"{job}.result.json"
        write_json(request_path, request)
        self.jobs.start([sys.executable, "-m", "campus_sim.web_measurements", str(request_path), str(result_path)],
                        job, key_env="CAMPUS_SIM_LOCAL_API_KEY", api_key=key.strip() if key else None,
                        metadata={"run": data["name"]})
        return {"job": job, "status": "running"}


def options(data):
    role = data.get("role")
    if role not in FOLDERS:
        raise ValueError("choose rater or surveyor")
    result = {"measurement_id": data.get("measurement_id", "web-check"),
              "model_revision": data.get("model_revision", "unversioned"),
              "max_output_tokens": 6000 if role == "rater" else 4096}
    count = data.get("max_packets", 1)
    if type(count) is not int or not 1 <= count <= 100:
        raise ValueError("measurement packet count must be between 1 and 100")
    result["max_packets"] = count
    if role == "rater":
        result["max_episodes"] = 1
    else:
        actor = data.get("actor", "s000")
        if not isinstance(actor, str):
            raise TypeError("actor must be a student ID")
        result["actors"] = [actor]
        # The existing Surveyor defaults to the initial and final snapshot.
    return role, result


def preview(run, data):
    role, settings = options(data)
    function = behavior_rater.preview_ratings if role == "rater" else surveyor.preview_surveys
    return function(run, **settings)


def reports(run):
    result = []
    for role, folder in FOLDERS.items():
        for path in sorted((run / folder).glob("*.json"), reverse=True)[:100]:
            result.append({"role": role, "file": f"{folder}/{path.name}"})
    return result


def verified_report(run, relative):
    path = (run / relative).resolve()
    if (path.parent.parent != run.resolve() or path.parent.name not in FOLDERS.values()
            or path.suffix != ".json"):
        raise ValueError("invalid measurement report path")
    source = load_review_input(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    role = source["source_kind"]
    if role == "surveyor":
        statistics = surveyor._statistics(report["results"], report["scope"]["complete_steps"])
        rows = [{"actor": row["actor"], "day": row["day"], "total": row["score"]["total"],
                 "responses": row["responses"]} for row in report["results"]]
        counts = Counter(item["status"] for row in rows for item in row["responses"])
    else:
        rows = report["ratings"]
        counts = Counter(row["status"] for row in rows)
        values = defaultdict(list)
        for row in rows:
            if row["status"] == "evidence_linked":
                values[row["dimension"]].append(row["score"])
        statistics = {key: {"n_scored": len(numbers), "mean": fmean(numbers)}
                      for key, numbers in values.items()}
    return {"role": role, "file": relative, "sha256": source["source_report_sha256"],
            "status": report["status"], "scope": report["scope"],
            "model": report["measurement_model"], "prompt_version": report["prompt_version"],
            "statistics": statistics, "status_counts": dict(counts), "rows": rows,
            "limitations": report["limitations"], "validation": "source_audit_and_program_scoring"}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text(encoding="utf-8"))
    try:
        role, settings = options(request)
        module = behavior_rater if role == "rater" else surveyor
        measure = module.rate_run if role == "rater" else module.survey_run
        save = module.save_ratings if role == "rater" else module.save_surveys
        report = measure(request["run"], **settings, max_calls=request["max_calls"], request_timeout=180)
        path = save(request["run"], report)
        write_json(args.result, {"status": report["status"], "file": f"{path.parent.name}/{path.name}"})
        return 0
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        write_json(args.result, {"status": "failed", **safe_failure(error)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
