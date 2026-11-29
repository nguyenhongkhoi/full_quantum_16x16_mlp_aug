"""Gom kết quả 4 phần "S1 có hơn CNN ở khía cạnh nào" thành bảng (Markdown + CSV).

  (1) ít dữ liệu: các run có config.json args.train_samples > 0 trong --runs (QCNN) và --cnn-runs (CNN; giữ lr có
      MAX val cao nhất mỗi (dataset, widths, N)); so QCNN với CNN cùng dataset và N.
  (2) attack, (3) calib, (4) corrupt: các file <label>_<part>.json của robust_eval.py trong --robust-dir.
      --pair QLABEL:CLABEL thêm dòng hiệu (QCNN - CNN) cho từng cặp.

Ngưỡng chốt trước (một seed; xem command.txt mục 6): QCNN hơn nếu acc >= CNN + 0,30 điểm (phần 1, 2, 4),
ECE thấp hơn ít nhất 0,50 điểm phần trăm (phần 3). Báo đủ mọi dòng, kể cả dòng thua.

  python .\\robust_summary.py --runs .\\runs --cnn-runs .\\classical_cnn\\runs --robust-dir .\\robust `
      --pair S1_mnist_s1:CNN1420_mnist --out .\\robust\\summary
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

THRESHOLD_ACC = 0.30   # điểm phần trăm
THRESHOLD_ECE = 0.50   # điểm phần trăm


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def little_data_runs(root: Path, kind: str) -> list[dict]:
    rows = []
    if not root.exists():
        return rows
    for config_path in root.rglob("config.json"):
        if any(part.startswith("_smoke") for part in config_path.relative_to(root).parts):
            continue
        config = read_json(config_path) or {}
        args = config.get("args", {})
        n = args.get("train_samples") or 0
        summary = read_json(config_path.with_name("summary.json"))
        if not n or summary is None:
            continue
        rows.append({"kind": kind, "run": config_path.parent.name, "dataset": args.get("dataset", "mnist"),
                     "n": int(n), "lr": args.get("lr"),
                     "widths": tuple(config.get("widths") or args.get("widths") or ()),
                     "max": summary["best_val_acc"] * 100, "ck": summary["ck_val_acc"] * 100,
                     "epochs": summary.get("total_epochs")})
    return rows


def verdict(delta: float, threshold: float, lower_is_better: bool = False) -> str:
    d = -delta if lower_is_better else delta
    if d >= threshold:
        return "QCNN HƠN"
    if d <= -threshold:
        return "CNN hơn"
    return "ngang"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="./runs")
    parser.add_argument("--cnn-runs", default="./classical_cnn/runs")
    parser.add_argument("--robust-dir", default="./robust")
    parser.add_argument("--pair", nargs="*", default=[], metavar="QLABEL:CLABEL")
    parser.add_argument("--out", default="./robust/summary", help="Prefix: writes <out>.md and <out>_*.csv")
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    md = ["# S1 vs CNN cùng cỡ: các khía cạnh ngoài accuracy (validation)", "",
          f"Ngưỡng chốt trước (một seed): acc ±{THRESHOLD_ACC:.2f} điểm; ECE ±{THRESHOLD_ECE:.2f} điểm %.", ""]

    # ---- (1) little data
    q_rows = little_data_runs(Path(args.runs), "qcnn")
    c_rows = little_data_runs(Path(args.cnn_runs), "cnn")
    best_cnn = {}
    for row in c_rows:
        key = (row["dataset"], row["widths"], row["n"])
        if key not in best_cnn or row["max"] > best_cnn[key]["max"]:
            best_cnn[key] = row
    md += ["## (1) Ít dữ liệu (MAX / CK val, 10.000 ảnh val)", "",
           "| dataset | N train | QCNN run | QCNN MAX / CK | CNN (lr tốt nhất) | CNN MAX / CK | Δ MAX | kết luận |",
           "|---|---:|---|---:|---|---:|---:|---|"]
    table1 = []
    for q in sorted(q_rows, key=lambda r: (r["dataset"], r["n"], r["run"])):
        for key, c in sorted(best_cnn.items()):
            if key[0] != q["dataset"] or key[2] != q["n"]:
                continue
            delta = q["max"] - c["max"]
            md.append(f"| {q['dataset']} | {q['n']} | {q['run']} | {q['max']:.2f} / {q['ck']:.2f} | {c['run']} | "
                      f"{c['max']:.2f} / {c['ck']:.2f} | {delta:+.2f} | {verdict(delta, THRESHOLD_ACC)} |")
            table1.append({"dataset": q["dataset"], "n": q["n"], "qcnn_run": q["run"], "qcnn_max": q["max"],
                           "qcnn_ck": q["ck"], "cnn_run": c["run"], "cnn_lr": c["lr"], "cnn_max": c["max"],
                           "cnn_ck": c["ck"], "delta_max": delta})
    if not table1:
        md.append("| (chưa có run) | | | | | | | |")
    md += ["", "Mọi run CNN (mọi lr): " + ", ".join(f"{r['run']} {r['max']:.2f}" for r in
                                                   sorted(c_rows, key=lambda r: r["run"])), ""]

    # ---- (2)-(4)
    robust = {}
    for path in Path(args.robust_dir).glob("*_*.json"):
        data = read_json(path)
        if data and "label" in data and "part" in data:
            robust[(data["label"], data["part"])] = data
    labels = sorted({label for label, _ in robust})
    pairs = [p.split(":", 1) for p in args.pair if ":" in p]

    def section(part: str, title: str, keys_of, value_of, fmt, lower_is_better=False, threshold=THRESHOLD_ACC,
                verdict_keys=None):
        nonlocal md
        present = [l for l in labels if (l, part) in robust]
        md += [f"## {title}", ""]
        if not present:
            md += ["(chưa có kết quả)", ""]
            return []
        keys = keys_of(robust[(present[0], part)])
        md += ["| model | " + " | ".join(keys) + " |", "|---|" + "---:|" * len(keys)]
        rows = []
        for label in present:
            data = robust[(label, part)]
            values = [value_of(data, k) for k in keys]
            md.append(f"| {label} | " + " | ".join(fmt(v) for v in values) + " |")
            rows.append({"model": label, **dict(zip(keys, values))})
        for q, c in pairs:
            if (q, part) in robust and (c, part) in robust:
                deltas = [value_of(robust[(q, part)], k) - value_of(robust[(c, part)], k) for k in keys]
                md.append(f"| Δ {q} − {c} | " + " | ".join(
                    f"{d:+.3f}" + (f" ({verdict(d, threshold, lower_is_better)})"
                                   if verdict_keys is None or k in verdict_keys else "")
                    for k, d in zip(keys, deltas)) + " |")
                rows.append({"model": f"delta {q} - {c}", **dict(zip(keys, deltas))})
        md.append("")
        return rows

    pct = lambda v: f"{v:.2f}"
    t2 = section("attack", "(2) Tấn công đối kháng L-inf (acc %, ảnh val đầu)",
                 lambda d: list(d["acc"].keys()), lambda d, k: d["acc"][k] * 100, pct)
    t3 = section("calib", "(3) Calibration (10.000 ảnh val sạch; ECE, MCE theo điểm %; NLL, Brier)",
                 lambda d: ["acc", "mean_conf", "ece", "mce", "nll", "brier"],
                 lambda d, k: d[k] * 100 if k in ("acc", "mean_conf", "ece", "mce") else d[k],
                 lambda v: f"{v:.3f}" if abs(v) < 2 else f"{v:.2f}", lower_is_better=True, threshold=THRESHOLD_ECE,
                 verdict_keys=("ece",))
    t4 = section("corrupt", "(4) Dữ liệu lệch (acc %, ảnh val đầu; xoay TB ±, dịch TB 4 hướng)",
                 lambda d: list(d["acc"].keys()), lambda d, k: d["acc"][k] * 100, pct)

    (out.parent / f"{out.name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for name, rows in (("little_data", table1), ("attack", t2), ("calib", t3), ("corrupt", t4)):
        if rows:
            with (out.parent / f"{out.name}_{name}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
    print("\n".join(md))
    print(f"Saved {out.parent / (out.name + '.md')}")


if __name__ == "__main__":
    main()
