"""Own only experiment child processes started by this Web server instance."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path


def _read_record(path):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def _previous_process_matches(pid, target, *, batch):
    """Return None if the identity of a previous server's child cannot be checked."""
    if sys.platform != "linux" or type(pid) is not int or pid <= 0:
        return None
    process = Path("/proc") / str(pid)
    try:
        args = os.fsdecode((process / "cmdline").read_bytes()).split("\0")
        module = args.index("-m") + 1
        if args[module:module + 2] != ["campus_sim.cli", "batch" if batch else "run"]:
            return False
        output = Path(args[args.index("--output", module + 2) + 1])
        if not output.is_absolute():
            output = (process / "cwd").resolve(strict=True) / output
        return output.resolve() == target.resolve()
    except (FileNotFoundError, IndexError, ValueError):
        return False
    except OSError:
        return None


class ExperimentJobs:
    def __init__(self, root, project):
        self.root = root
        self.project = project
        self.lock = threading.RLock()
        self.jobs = {}

    def _save(self, name, status):
        path = self.root / f"{name}.status.json"
        temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(status), encoding="utf-8")
            # Windows can briefly deny replacement while a reader has the file open.
            for attempt in range(10):
                try:
                    os.replace(temporary, path)
                    break
                except PermissionError:
                    if os.name != "nt" or attempt == 9:
                        raise
                    time.sleep(0.02)
        finally:
            temporary.unlink(missing_ok=True)

    def can_cancel(self, name):
        with self.lock:
            job = self.jobs.get(name)
            return bool(job and job["process"].poll() is None)

    def resolve_status(self, name, record, progress, *, batch=False, comparison_ready=False):
        """Infer a display state for work left by a previous server, without writing to disk."""
        status = record["status"]
        if status not in {"running", "cancelling"}:
            return status
        with self.lock:
            if name in self.jobs:
                return status
        run = self.root / name
        alive = _previous_process_matches(record.get("pid"), run, batch=batch)
        if alive:
            return status
        if batch and comparison_ready:
            return "complete"
        runner = {} if batch else _read_record(run / "runner-status.json")
        if runner.get("status") == "failed":
            return "failed"
        all_days = progress["total"] > 0 and progress["completed"] == progress["total"]
        engine_finished = runner.get("status") == "completed"
        if all_days or (engine_finished and not progress["total"]):
            step = runner.get("complete_step")
            if engine_finished and type(step) is int and step > 0:
                summary = _read_record(run / "summary.json")
                protocol = _read_record(run / "intervention-protocol.json")
                files = ("daily_metrics.csv", "events.jsonl", "replay.json")
                if (summary.get("complete_steps") == step and protocol.get("sha256")
                        and all((run / file).is_file() for file in files)):
                    return "complete"
            return "export_pending"
        if alive is False:
            return "interrupted"
        return "untracked" if runner or batch else status

    @staticmethod
    def _signal(process, force=False):
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
        elif force:
            process.kill()
        else:
            process.terminate()

    def start(self, command, name, started_at=None, key_env=None, api_key=None, metadata=None):
        environment = os.environ.copy()
        if api_key:
            environment[key_env] = api_key
        with self.lock:
            if name in self.jobs:
                raise ValueError("experiment already registered")
            process = subprocess.Popen(command, cwd=self.project, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, errors="replace", env=environment,
                                       start_new_session=os.name == "posix")
            status = {**(metadata or {}), "status": "running", "pid": process.pid,
                      "started_at": started_at if started_at is not None else time.time()}
            job = {"process": process, "status": status, "cancel_requested": False}
            self.jobs[name] = job
            try:
                self._save(name, status)
            except OSError:
                self._signal(process, force=True)
                process.communicate()
                del self.jobs[name]
                raise

        def work():
            _, error = process.communicate()
            if api_key:
                error = error.replace(api_key, "[REDACTED]")
            with self.lock:
                final = ("complete" if process.returncode == 0 else
                         "cancelled" if job["cancel_requested"] else "failed")
                status.update(status=final, returncode=process.returncode, finished_at=time.time(),
                              error=error[-3000:] if final == "failed" else None)
                self._save(name, status)
                del self.jobs[name]

        threading.Thread(target=work, daemon=True).start()

    def cancel(self, name):
        with self.lock:
            job = self.jobs.get(name)
            if job is None or job["process"].poll() is not None:
                raise ValueError("experiment is finished or belongs to a previous Web server; inspect its PID")
            if job["cancel_requested"]:
                return dict(job["status"])
            try:
                self._signal(job["process"])
            except ProcessLookupError:
                raise ValueError("experiment has already exited") from None
            job["cancel_requested"] = True
            job["status"].update(status="cancelling", cancel_requested_at=time.time())
            self._save(name, job["status"])

        def force_if_needed():
            with self.lock:
                if self.jobs.get(name) is job and job["process"].poll() is None:
                    try:
                        self._signal(job["process"], force=True)
                    except ProcessLookupError:
                        pass

        timer = threading.Timer(5, force_if_needed)
        timer.daemon = True
        timer.start()
        return dict(job["status"])
