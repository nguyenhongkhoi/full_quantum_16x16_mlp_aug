"""Gap-1 summary: accuracy matrix metrics, plasticity gap PG(t), capacity check.

Per run (from acc_matrix.csv, test set; probe.csv, held-out training images used as validation):
  a(i, j)          accuracy on task j after training task i
  final_acc        mean_j a(T-1, j)
  avg_inc_acc      mean_i mean_{j<=i} a(i, j)
  forgetting       mean_{j<T-1} [max_{j<=i<T-1} a(i, j) - a(T-1, j)]
  bwt              mean_{j<T-1} [a(T-1, j) - a(j, j)]
  new_acc(t)       a(t, t)
Plasticity gap, paired by model, optimizer, memory and seed:
  PG(t) = a_reinit(t, t) - a_cont(t, t)        (PG(0) = 0 is a sanity check: both arms are identical at task 0)
Decision fixed before the runs: plasticity loss if the mean over seeds of PG averaged over tasks 2-4 is
>= 3 points and its 95% t-interval over the 3 seeds excludes 0.
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def matrix(out_dir):
    rows = read_csv(os.path.join(out_dir, "acc_matrix.csv"))
    n = max(int(r["after_task"]) for r in rows) + 1
    a = np.full((n, n), np.nan)
    for r in rows:
        a[int(r["after_task"]), int(r["group"])] = float(r["acc"])
    return a


def run_metrics(a):
    n = a.shape[0]
    out = {"final_acc": float(np.nanmean(a[-1])),
           "avg_inc_acc": float(np.mean([np.nanmean(a[i, :i + 1]) for i in range(n)]))}
    if n > 1:
        out["forgetting"] = float(np.mean([np.nanmax(a[j:n - 1, j]) - a[n - 1, j] for j in range(n - 1)]))
        out["bwt"] = float(np.mean([a[n - 1, j] - a[j, j] for j in range(n - 1)]))
    for t in range(n):
        out["new_acc_t{}".format(t)] = float(a[t, t])
    return out


def ci(values):
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), float("nan"), float("nan")
    half = T95.get(len(v) - 1, 2.0) * v.std(ddof=1) / math.sqrt(len(v))
    return float(v.mean()), float(v.mean() - half), float(v.mean() + half)


def parse(name):
    # gap1_<model>_<opt>_m<mem>_s<seed>_<arm>
    _, model, opt, mem, seed, arm = name.split("_")
    return model, opt, int(mem[1:]), int(seed[1:]), arm


def fisher_summary(jobs, missing):
    """Seed means of fisher.csv, and each value divided by the same run's value after task 0 (descriptive only)."""
    acc = defaultdict(list)
    for job in jobs:
        path = os.path.join(job["out_dir"], "fisher.csv")
        if not job["name"].startswith("gap1_") or job["name"] in missing or not os.path.exists(path):
            continue
        model, opt, mem, _seed, arm = parse(job["name"])
        rows = read_csv(path)
        metrics = [k for k in rows[0] if k.startswith(("fisher_tr_", "grad_l2_", "weight_l2_"))] + ["probe_loss"]
        for r in rows:
            ref = next(q for q in rows if q["task"] == "0" and q["when"] == "after" and q["probe"] == r["probe"])
            values = {m: float(r[m]) for m in metrics}
            for m in metrics:
                base = float(ref[m])
                values[m + "_rel"] = float(r[m]) / base if base > 0 else float("nan")
            acc[(model, opt, mem, arm, r["probe"], r["when"], int(r["task"]))].append(values)
    out = []
    for key, vals in sorted(acc.items()):
        row = dict(zip(("model", "optimizer", "memory_per_class", "arm", "probe", "when", "task"), key), seeds=len(vals))
        row.update({m: float(np.mean([v[m] for v in vals])) for m in vals[0]})
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="exps/gap1/jobs.json")
    ap.add_argument("--out", default="survey_gap1/summary")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(args.jobs) as f:
        jobs = json.load(f)
    runs, cap, matrices, missing = [], [], {}, []
    for job in jobs:
        d = job["out_dir"]
        if not os.path.exists(os.path.join(d, "acc_matrix.csv")) or not os.path.exists(os.path.join(d, "status.json")):
            missing.append(job["name"])
            continue
        with open(os.path.join(d, "status.json")) as f:
            if json.load(f).get("done_tasks") != job["tasks"]:
                missing.append(job["name"])
                continue
        a = matrix(d)
        probe = read_csv(os.path.join(d, "probe.csv"))
        if job["name"].startswith("cap_"):
            _, model, opt = job["name"].split("_")
            cap.append({"model": model, "optimizer": opt, "test_acc": float(np.nanmean(a[-1])),
                        "probe_acc": float(probe[-1]["probe_acc_seen"])})
            continue
        model, opt, mem, seed, arm = parse(job["name"])
        matrices[(model, opt, mem, seed, arm)] = a
        row = {"model": model, "optimizer": opt, "memory_per_class": mem, "seed": seed, "arm": arm,
               "probe_acc_final": float(probe[-1]["probe_acc_seen"])}
        row.update(run_metrics(a))
        runs.append(row)

    pg_rows, groups = [], defaultdict(list)
    for (model, opt, mem, seed, arm), a in matrices.items():
        if arm != "cont" or (model, opt, mem, seed, "reinit") not in matrices:
            continue
        b = matrices[(model, opt, mem, seed, "reinit")]
        pg = [float(b[t, t] - a[t, t]) for t in range(a.shape[0])]
        pg_rows.append({"model": model, "optimizer": opt, "memory_per_class": mem, "seed": seed,
                        **{"pg_t{}".format(t): v for t, v in enumerate(pg)}, "pg_late_mean": float(np.mean(pg[2:]))})
        groups[(model, opt, mem)].append(pg)

    summary = []
    for (model, opt, mem), pgs in sorted(groups.items()):
        pgs = np.array(pgs)
        late = pgs[:, 2:].mean(axis=1)
        mean, low, high = ci(late)
        row = {"model": model, "optimizer": opt, "memory_per_class": mem, "seeds": len(pgs),
               "pg_late_mean": mean, "pg_late_ci_low": low, "pg_late_ci_high": high,
               "plasticity_loss": bool(len(pgs) >= 3 and mean >= 3 and low > 0)}
        for t in range(pgs.shape[1]):
            m, lo, hi = ci(pgs[:, t])
            row["pg_t{}".format(t)] = m
            row["pg_t{}_ci".format(t)] = "[{:.2f}; {:.2f}]".format(lo, hi)
        for metric in ("final_acc", "avg_inc_acc", "forgetting", "bwt"):
            for arm in ("cont", "reinit"):
                vals = [r[metric] for r in runs if (r["model"], r["optimizer"], r["memory_per_class"], r["arm"]) ==
                        (model, opt, mem, arm) and metric in r]
                if vals:
                    row["{}_{}_mean".format(metric, arm)] = float(np.mean(vals))
        summary.append(row)

    write_csv(os.path.join(args.out, "capacity.csv"), cap)
    write_csv(os.path.join(args.out, "runs.csv"), runs)
    write_csv(os.path.join(args.out, "pg_per_seed.csv"), pg_rows)
    write_csv(os.path.join(args.out, "pg_summary.csv"), summary)
    write_csv(os.path.join(args.out, "fisher_summary.csv"), fisher_summary(jobs, set(missing)))
    np.savez(os.path.join(args.out, "matrices.npz"), **{"_".join(map(str, k)): v for k, v in matrices.items()})
    with open(os.path.join(args.out, "missing.txt"), "w") as f:
        f.write("\n".join(missing))
    print("GAP1_SUMMARY_DONE runs {} missing {}".format(len(runs), len(missing)))


if __name__ == "__main__":
    main()
