"""Analyze saved S1 checkpoints after Mammoth confirms each write."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def compare(root, stage, task):
    def panel(checkpoint):
        with np.load(root / f"s1_er_after{checkpoint}" / f"task_{task}.npz") as data:
            return data["indices"], data["labels"], data["logits"].argmax(1), data["margin"]

    ids, labels, old, margin = panel(stage - 1)
    new_ids, new_labels, new, new_margin = panel(stage)
    assert np.array_equal(ids, new_ids) and np.array_equal(labels, new_labels)
    good, retained = old == labels, new == labels
    groups = {"all_correct": good, "low": good & (margin < .5), "high": good & (margin >= .5)}
    if stage >= task + 2:
        earlier_ids, earlier_labels, earlier, earlier_margin = panel(stage - 2)
        assert np.array_equal(ids, earlier_ids) and np.array_equal(labels, earlier_labels)
        stable = good & (earlier == labels)
        groups["falling"] = stable & (margin < earlier_margin)
        groups["other"] = stable & (margin >= earlier_margin)
    rows = []
    for name, mask in groups.items():
        rows.append((name, "all", mask.sum(), (mask & ~retained).sum()))
        for label in np.unique(labels):
            subset = mask & (labels == label)
            rows.append((name, label, subset.sum(), (subset & ~retained).sum()))
    print("CHANGE", stage, task, "accuracy_pp", 100 * (retained.mean() - good.mean()),
          "margin", (new_margin - margin).mean(), "gained", (~good & retained).sum(), [row for row in rows if row[1] == "all"])
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--end", type=int, default=5)
    args = parser.parse_args()
    for stage in range(2, args.end + 1):
        checkpoint = Path(f"{args.prefix}_{stage - 1}.pt")
        out = args.root / f"s1_er_after{stage}"
        print("WAIT", checkpoint)
        deadline = time.monotonic() + 4 * 3600
        while True:
            log = args.log.read_text(encoding="utf-8", errors="replace")
            if checkpoint.exists() and f"Checkpoint for task {stage - 1} saved at" in log and checkpoint.stem in log:
                break
            if "Traceback (most recent call last)" in log or time.monotonic() > deadline:
                raise RuntimeError(f"Missing checkpoint {checkpoint}")
            time.sleep(90)
        if not (out / "complete").exists():
            subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("fashion_margins.py")),
                            "--checkpoint", str(checkpoint), "--data", str(args.data), "--out", str(out),
                            "--backbone", "s1", "--tasks", *map(str, range(1, stage + 1)),
                            "--seed", "0", "--per-class", "50", "--batch-size", "10"], check=True)
            (out / "complete").touch()
        with (out / "forgetting.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["after_task", "evaluated_task", "group", "label", "previously_correct", "lost"])
            for task in range(1, stage):
                for row in compare(args.root, stage, task):
                    writer.writerow([stage, task, *row])
    print("WATCH_DONE")


if __name__ == "__main__":
    main()
