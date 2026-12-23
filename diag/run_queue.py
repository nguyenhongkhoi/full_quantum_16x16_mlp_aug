"""Run the jobs of exps/gap1/jobs.json with a fixed number of parallel processes on one GPU.

--smoke-first: run one short job (1 epoch per task) for every model/optimizer/arm first; stop if any fails.
A job counts as done when main.py exits 0 and status.json reports all tasks; done jobs are skipped on restart.
At the end the gap-1 summary is written and QUEUE_ALL_DONE is logged.
"""
import argparse
import json
import os
import subprocess
import sys
import time

PY = sys.executable


def log(path, text):
    line = "{} {}".format(time.strftime("%Y-%m-%d %H:%M:%S"), text)
    print(line, flush=True)
    with open(path, "a") as f:
        f.write(line + "\n")


def done(job, out_dir):
    status = os.path.join(out_dir, "status.json")
    if not os.path.exists(os.path.join(out_dir, "exit.txt")) or not os.path.exists(status):
        return False
    with open(os.path.join(out_dir, "exit.txt")) as f:
        if f.read().strip() != "0":
            return False
    with open(status) as f:
        return json.load(f).get("done_tasks") == job["tasks"]


def run_all(jobs, parallel, qlog, extra, out_root=None):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    pending = []
    for job in jobs:
        out_dir = job["out_dir"] if out_root is None else os.path.join(out_root, job["name"])
        if done(job, out_dir):
            continue
        pending.append((job, out_dir))
    log(qlog, "pending {} of {} jobs, {} in parallel".format(len(pending), len(jobs), parallel))
    running, failed = [], []
    while pending or running:
        while pending and len(running) < parallel:
            job, out_dir = pending.pop(0)
            os.makedirs(out_dir, exist_ok=True)
            out = open(os.path.join(out_dir, "run.log"), "w")
            err = open(os.path.join(out_dir, "run.err"), "w")
            cmd = [PY, "-u", "main.py", "--config", job["config"], "--out-dir", out_dir, "--device", "0"] + extra
            proc = subprocess.Popen(cmd, stdout=out, stderr=err, env=env)
            running.append((job, out_dir, proc, out, err, time.time()))
            log(qlog, "START {} pid {}".format(job["name"], proc.pid))
        time.sleep(5)
        still = []
        for job, out_dir, proc, out, err, start in running:
            code = proc.poll()
            if code is None:
                still.append((job, out_dir, proc, out, err, start))
                continue
            out.close()
            err.close()
            with open(os.path.join(out_dir, "exit.txt"), "w") as f:
                f.write(str(code))
            ok = code == 0 and done(job, out_dir)
            log(qlog, "{} {} exit {} {:.1f} min".format("DONE" if ok else "FAIL", job["name"], code,
                                                        (time.time() - start) / 60))
            if not ok:
                failed.append(job["name"])
        running = still
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="exps/gap1/jobs.json")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--log", default="survey_gap1/queue.log")
    ap.add_argument("--smoke-first", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    with open(args.jobs) as f:
        jobs = json.load(f)
    if args.smoke_first:
        picked, seen = [], set()
        for job in jobs:
            key = job["name"].split("_m")[0].replace("_s0", "") + ("_reinit" if job["name"].endswith("reinit") else "")
            if job["name"].startswith("cap_") or ("_m300_s0_" in job["name"] and key not in seen):
                seen.add(key)
                picked.append(job)
        log(args.log, "SMOKE {} jobs".format(len(picked)))
        failed = run_all(picked, args.parallel, args.log, ["--smoke-epochs", "1"], out_root="survey_gap1/smoke")
        if failed:
            log(args.log, "SMOKE_FAIL " + " ".join(failed))
            sys.exit(1)
        log(args.log, "SMOKE_PASS")
    failed = run_all(jobs, args.parallel, args.log, [])
    code = subprocess.call([PY, "diag/summarize_gap1.py", "--jobs", args.jobs, "--out", "survey_gap1/summary"])
    log(args.log, "SUMMARY exit {}".format(code))
    if failed:
        log(args.log, "FAILED_JOBS " + " ".join(failed))
    log(args.log, "QUEUE_ALL_DONE")


if __name__ == "__main__":
    main()
