"""Dispatch independent benchmark jobs onto idle local GPUs without moving live jobs."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from dataclasses import dataclass

METHODS = ("ITI", "HPR", "TruthFlow", "L2S", "Linear-AcT")
TASKS = ("ultrafeedback", "truthfulqa", "toxicity")


def log(message):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), message, flush=True)


def query(*args):
    return subprocess.check_output(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                                   text=True, timeout=15).splitlines()


def idle_gpus(min_free, allowed):
    active = set(query("--query-compute-apps=gpu_uuid"))
    for line in query("--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu"):
        index, uuid, used, free, util = (x.strip() for x in line.split(","))
        if (index in allowed and uuid not in active and int(used) <= 512 and
                int(free) >= min_free and int(util) <= 5):
            yield index, uuid


@dataclass(frozen=True)
class Job:
    mode: str
    method: str
    task: str

    @property
    def key(self):
        return f"{self.mode}-{self.method}-{self.task}"

    def complete(self, root):
        dest = root / self.mode / self.method / self.task
        if self.mode == "smoke":
            return (dest / "validation/fold0/selected.json").exists()
        if self.task == "toxicity":
            return (dest / "test/detoxify/metrics.csv").exists()
        return (dest / "test/metrics.csv").exists()


def proc(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return stat[0], int(stat[1]), stat[19]  # state, parent, start time
    except FileNotFoundError:
        return None


class Drain:
    """Pause only a legacy dispatcher, not its running benchmark child."""
    def __init__(self, parent, child, job, script):
        parent_stat, child_stat = proc(parent), proc(child)
        cmd = Path(f"/proc/{child}/cmdline").read_bytes().split(b"\0")
        if (not parent_stat or not child_stat or child_stat[1] != parent or
                str(script).encode() not in cmd or
                not all(x.encode() in cmd for x in (job.method, job.task))):
            raise ValueError(f"Cannot validate legacy job {parent}/{child}")
        parent_cmd = Path(f"/proc/{parent}/cmdline").read_bytes().split(b"\0")
        if not any(Path(os.fsdecode(a)).name in ("run-llama31-sweep.sh", "run-llama31-l2s.sh")
                   for a in parent_cmd if a):
            raise ValueError(f"Not a baseline launcher: {parent}")
        self.parent, self.child, self.job = parent, child, job
        self.parent_start, self.child_start = parent_stat[2], child_stat[2]
        self.paused = False

    def pause(self):
        os.kill(self.parent, signal.SIGSTOP)
        self.paused = True
        log(f"DRAIN {self.job.key}: child {self.child} continues; legacy launcher paused")

    def pending(self):
        child = proc(self.child)
        return child is not None and child[2] == self.child_start and child[0] != "Z"

    def owns_parent(self):
        parent = proc(self.parent)
        return parent is not None and parent[2] == self.parent_start

    def release(self):
        # The benchmark child is gone or has exited (zombie). Only now remove
        # its stopped wrapper so that the old queue cannot launch duplicates.
        if self.paused and self.owns_parent():
            os.kill(self.parent, signal.SIGKILL)
        self.paused = False
        log(f"HANDOFF {self.job.key}")

    def resume(self):
        if self.paused and self.owns_parent():
            os.kill(self.parent, signal.SIGCONT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", required=True, type=Path)
    parser.add_argument("--worker-python", required=True)
    parser.add_argument("--gpus", default="0,1,2")
    parser.add_argument("--min-free-mib", type=int, default=22500)
    parser.add_argument("--poll", type=int, default=15)
    parser.add_argument("--drain", nargs=4, action="append", default=[],
                        metavar=("LAUNCHER_PID", "WORKER_PID", "METHOD", "TASK"))
    parser.add_argument("--fixed-reference", action="store_true")
    args = parser.parse_args()
    n = args.native_dir.resolve()
    root = n / ("llama31-fixed-reference-seed42" if args.fixed_reference else "llama31-sweep-seed42")
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    script = n / "sweep_llama31.py"
    scheduler_lock = (n / "scheduler.lock").open("a")
    fcntl.flock(scheduler_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    allowed = set(args.gpus.split(","))
    smokes = {m: Job("smoke", m, TASKS[0]) for m in METHODS}
    jobs = [*smokes.values(), *(Job("benchmark", m, t) for t in TASKS for m in METHODS)]
    drains = [Drain(int(p), int(c), Job("benchmark", m, t), script) for p, c, m, t in args.drain]
    running = {}
    failed = {}
    state_path = logs / "scheduler-state.json"

    def state():
        obj = {"complete": [j.key for j in jobs if j.complete(root)],
               "running": {j.key: {"gpu": gpu, "pid": p.pid} for j,(gpu,p,_) in running.items()},
               "draining": {d.job.key: d.child for d in drains}, "failed": failed,
               "pending": [j.key for j in jobs if not j.complete(root) and j not in running
                           and j.key not in failed and all(d.job != j for d in drains)]}
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, indent=2) + "\n")
        tmp.replace(state_path)

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        for d in drains:
            d.pause()
        last_wait = None
        while True:
            for d in drains[:]:
                if not d.pending():
                    d.release()
                    drains.remove(d)
                    if not d.job.complete(root):
                        log(f"REQUEUE unfinished {d.job.key}")
            for j, (gpu, p, lock) in list(running.items()):
                code = p.poll()
                if code is not None:
                    lock.close()
                    del running[j]
                    if code != 0 or not j.complete(root):
                        failed[j.key] = f"exit={code}; see {j.key}.log"
                        log(f"FAIL gpu={gpu} {j.key} {failed[j.key]}")
                    else:
                        log(f"DONE gpu={gpu} {j.key}")
            eligible = [j for j in jobs if not j.complete(root) and j.key not in failed and
                        j not in running and all(d.job != j for d in drains) and
                        (j.mode == "smoke" or smokes[j.method].complete(root))]
            if not (eligible or running or drains):
                state()
                log("Queue drained; failed smoke checks block subsequent jobs for that method")
                return bool(failed)
            if eligible:
                try:
                    # Materialize the snapshot once, then recheck after acquisition.
                    cards = list(idle_gpus(args.min_free_mib, allowed))
                    for gpu, uuid in cards:
                        if not eligible:
                            break
                        lock = (n / f"gpu{gpu}.lock").open("a")
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            lock.close()
                            continue
                        try:
                            if (gpu, uuid) not in idle_gpus(args.min_free_mib, {gpu}):
                                lock.close()
                                continue
                            # A draining method's other dataset jobs may run on a
                            # different device; output directories are disjoint.
                            j = eligible.pop(0)
                            cmd = [args.worker_python, "-u", str(script), j.method, j.task,
                                   "--output", str(root / j.mode)]
                            if args.fixed_reference:
                                cmd += ["--fixed-reference"]
                            if j.mode == "smoke":
                                cmd += ["--smoke", "--n-val", "2", "--n-train", "16"]
                            env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
                            with (logs / f"{j.key}.log").open("a") as f:
                                print(f"\n--- scheduler gpu={gpu} uuid={uuid} ---", file=f, flush=True)
                                p = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT,
                                                     pass_fds=(lock.fileno(),))
                            running[j] = gpu, p, lock
                            log(f"START gpu={gpu} pid={p.pid} {j.key}")
                        except BaseException:
                            lock.close()
                            raise
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError) as e:
                    log(f"GPU probe failed; will retry: {e}")
            msg = (len(eligible), len(running), len(drains))
            if msg != last_wait:
                log(f"pending_ready={msg[0]} dispatched={msg[1]} legacy_in_flight={msg[2]}")
                last_wait = msg
            state()
            time.sleep(args.poll)
    except KeyboardInterrupt:
        log("Stopping dispatch; running workers retain their card locks")
        return 130
    finally:
        for d in drains:
            d.resume()


if __name__ == "__main__":
    sys.exit(main())
