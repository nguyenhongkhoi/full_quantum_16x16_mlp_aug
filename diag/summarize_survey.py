"""Summarize the parameter survey of one or more runs (output of models/replay_probe.py).

Thresholds, fixed before the runs:
  low learning   : path of a coordinate in task t < r x median path of its tensor in task t
  drop at switch : first-epoch mean |grad| in task t < r x last-epoch mean |grad| in task t-1
  activity drop  : path in task t < r x path in task t-1
with r = 0.1 (main) and 0.01 (strict). The fc head grows each task, so cross-task metrics use the
feature extractor (convnet) only.

usage: python diag/summarize_survey.py --runs run1=path1 run2=path2 --out summary_dir
"""
import argparse
import csv
import os

import numpy as np


def spearman(a, b):
    """Rank correlation (ties broken by order; fine for continuous gradient magnitudes)."""
    ra = np.empty(len(a)); ra[np.argsort(a, kind="stable")] = np.arange(len(a))
    rb = np.empty(len(b)); rb[np.argsort(b, kind="stable")] = np.arange(len(b))
    return float(np.corrcoef(ra, rb)[0, 1])

RATIOS = (0.1, 0.01)


def scope_of(name):
    if name.startswith("fc."):
        return "fc"
    if "bn" in name:
        return "bn"
    if name.startswith("convnet.conv_1"):
        return "conv_stem"
    for stage in ("stage_1", "stage_2", "stage_3"):
        if stage in name:
            return "conv_" + stage
    return "other"


def load_task(path):
    z = np.load(path, allow_pickle=False)
    names, sizes = list(z["names"]), list(z["sizes"])
    out = {"names": names, "sizes": sizes}
    for key in ("mean_abs_grad", "first_epoch_abs_grad", "last_epoch_abs_grad", "path",
                "displacement", "displacement_first_epoch", "wsc_score"):
        arr = z[key]
        parts, start = {}, 0
        for n, s in zip(names, sizes):
            parts[n] = arr[start:start + s]
            start += s
        out[key] = parts
    return out


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def top_share(values, q=0.2):
    v = np.sort(values)[::-1]
    k = max(1, int(round(q * len(v))))
    total = v.sum()
    return float(v[:k].sum() / total) if total > 0 else float("nan")


def summarize_run(label, folder):
    files = sorted(f for f in os.listdir(folder) if f.startswith("task") and f.endswith("_params.npz"))
    tasks = [load_task(os.path.join(folder, f)) for f in files]
    param_rows = []
    low_history = {}
    for t, cur in enumerate(tasks):
        prev = tasks[t - 1] if t > 0 else None
        scopes = {}
        for n in cur["names"]:
            scopes.setdefault(scope_of(n), []).append(n)
        scopes["all_convnet"] = [n for n in cur["names"] if not n.startswith("fc.")]
        for scope, members in sorted(scopes.items()):
            path = np.concatenate([cur["path"][n] for n in members])
            row = {"run": label, "task": t, "scope": scope, "coordinates": int(path.size),
                   "path_median": float(np.median(path)), "path_top20_share": top_share(path),
                   "score_top20_share": top_share(np.concatenate([cur["wsc_score"][n] for n in members])),
                   "zero_path_frac": float((path == 0).mean())}
            for r in RATIOS:
                low = np.concatenate([cur["path"][n] < r * max(np.median(cur["path"][n]), 1e-30) for n in members])
                row["low_learn_frac_r{}".format(r)] = float(low.mean())
                if scope == "all_convnet" and t >= 1:
                    low_history[r] = low if r not in low_history else (low_history[r] & low)
                    row["low_learn_every_task_since_1_r{}".format(r)] = float(low_history[r].mean())
            if prev is not None and scope != "fc" and all(n in prev["path"] and prev["path"][n].size == cur["path"][n].size for n in members):
                first = np.concatenate([cur["first_epoch_abs_grad"][n] for n in members])
                last_prev = np.concatenate([prev["last_epoch_abs_grad"][n] for n in members])
                path_prev = np.concatenate([prev["path"][n] for n in members])
                grad_now = np.concatenate([cur["mean_abs_grad"][n] for n in members])
                grad_prev = np.concatenate([prev["mean_abs_grad"][n] for n in members])
                for r in RATIOS:
                    row["drop_at_switch_frac_r{}".format(r)] = float((first < r * last_prev).mean())
                    row["activity_drop_frac_r{}".format(r)] = float((path < r * path_prev).mean())
                row["first_over_last_prev_grad_median"] = float(np.median(first / np.maximum(last_prev, 1e-30)))
                row["spearman_mean_abs_grad_vs_prev_task"] = spearman(grad_now, grad_prev)
            param_rows.append(row)

    acc = read_csv(os.path.join(folder, "acc_matrix.csv"))
    n_tasks = max(int(a["after_task"]) for a in acc) + 1
    table = np.full((n_tasks, n_tasks), np.nan)
    for a in acc:
        table[int(a["after_task"]), int(a["group"])] = float(a["acc"])
    final = table[-1]
    forgetting = float(np.mean([np.nanmax(table[:, g]) - final[g] for g in range(n_tasks - 1)])) if n_tasks > 1 else 0.0
    acc_rows = [{"run": label, "after_task": i, **{"group{}".format(g): table[i, g] for g in range(n_tasks)},
                 "mean_seen": float(np.nanmean(table[i, :i + 1]))} for i in range(n_tasks)]
    headline = {"run": label, "tasks": n_tasks, "final_mean_acc": float(np.nanmean(final)), "forgetting": forgetting,
                "new_task_acc_mean": float(np.mean([table[i, i] for i in range(n_tasks)]))}
    task_rows = [{"run": label, **r} for r in read_csv(os.path.join(folder, "tasks.csv"))]
    epochs = read_csv(os.path.join(folder, "epochs.csv"))
    for r in task_rows:
        sel = [e for e in epochs if e["task"] == r["task"]]
        r["grad_norm_mean"] = float(np.mean([float(e["grad_norm_mean"]) for e in sel]))
        r["grad_norm_first_epoch"] = float(sel[0]["grad_norm_mean"])
        r["train_acc_last_epoch"] = float(sel[-1]["train_acc"])
    dormant = [{"run": label, **r} for r in read_csv(os.path.join(folder, "dormant.csv"))]
    return param_rows, acc_rows, headline, task_rows, dormant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="label=folder")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    collected = [[], [], [], [], []]
    for item in args.runs:
        label, folder = item.split("=", 1)
        parts = summarize_run(label, folder)
        for store, part in zip(collected, parts):
            if isinstance(part, dict):
                store.append(part)
            else:
                store.extend(part)
    for name, rows in zip(("params", "accuracy", "headline", "tasks", "dormant"), collected):
        write_csv(os.path.join(args.out, "summary_{}.csv".format(name)), rows)
    print("SUMMARY_DONE")


if __name__ == "__main__":
    main()
