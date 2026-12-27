"""Hàng đợi: chạy lần lượt mọi phép thử, bỏ qua cái đã có DONE, chạy tiếp được sau khi tắt máy.

1. Dò lr cho S1 (seed 100, 8 epoch): 1e-3 / 3e-3 / 1e-2, chọn theo val loss cuối; mọi nhóm S1 dùng chung lr đó.
2. CNN 3 cỡ x 3 lr x 5 seed (rẻ).
3. Nhóm S1, 30 epoch: seed 0 cho mọi nhóm trước (xem xu hướng), rồi seed 1 2, rồi seed 3 4. Ba nhóm chạy cùng lúc
   (đo 28/12: nhanh gấp ~1,75 lần chạy lần lượt).
4. Đo bên trong (do_ben_trong.py) sau mỗi nhóm, mỗi lúc chỉ một phép đo.
"""
import argparse
import csv
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
S1_GROUPS = ["s1", "wide", "kappa_free", "unshare", "front_cnn", "kappa1.1"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--jobs", type=int, default=3, help="số nhóm S1 chạy cùng lúc")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    log_lock, measure_lock = threading.Lock(), threading.Lock()

    def say(*text):
        line = " ".join(map(str, (time.strftime("%d/%m %H:%M:%S"), *text)))
        with log_lock, (out / "hang_doi.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def call(name, *args):
        with (out / f"{name}.log").open("a", encoding="utf-8") as f:
            child = subprocess.Popen([sys.executable, *map(str, args)], cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
            say("START", name, "pid", child.pid)
            code = child.wait()
        say("OK" if code == 0 else "LOI", name, code)
        return code == 0

    def train(name, group, seeds, lrs, epochs):
        extra = ["--limit-steps", 3] if a.smoke else []
        if not (out / name / "DONE").exists():
            call(name, "run_fashion.py", "--group", group, "--name", name, "--seeds", *seeds, "--lr", *lrs,
                 "--epochs", 1 if a.smoke else epochs, "--data", a.data, "--out", out, *extra)
        if (out / name / "DONE").exists() and not (out / name / "do.csv").exists() and not name.startswith("lr_"):
            with measure_lock:
                call(name + "_do", "do_ben_trong.py", "--data", a.data, "--out", out, "--names", name,
                     *(["--limit", 2000] if a.smoke else []))

    lrs = [1e-3, 3e-3, 1e-2]
    for size in ("cnn9k", "cnn12k", "cnn33k"):
        for lr in lrs:
            train(f"{size}_lr{lr:g}", size, range(5), [lr], 30)
    train("lr_s1", "s1", [100, 100, 100], lrs, 8)
    with (out / "lr_s1" / "history.csv").open() as f:
        rows = [r for r in csv.DictReader(f)]
    last = [r for r in rows if r["epoch"] == rows[-1]["epoch"]]
    pick = min(last, key=lambda r: float(r["val_loss"]))["lr"]
    say("LR_S1", pick, [(r["lr"], r["val_loss"], r["val_acc"]) for r in last])
    for tag, seeds in (("s0", [0]), ("s12", [1, 2]), ("s34", [3, 4])):
        with ThreadPoolExecutor(a.jobs) as pool:
            jobs = [pool.submit(train, f"{group}_{tag}", group, seeds, [pick], 30) for group in S1_GROUPS]
            for job in jobs:
                job.result()
        say("WAVE_DONE", tag)
    say("ALL_DONE")


if __name__ == "__main__":
    main()
