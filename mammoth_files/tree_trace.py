"""Passive S1 tree audit. No resets, extra forward passes or sampling."""
import csv
from pathlib import Path
import itertools

import numpy as np
import torch


OUT = Path("logs")


def append(file, fields, rows):
    with (OUT / file).open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not f.tell():
            writer.writerow(fields.split())
        writer.writerows(rows)


def vector(params):
    return torch.cat([p.detach().flatten() for p in params]).cpu().numpy().astype(float)


def moments(opt, params):
    states = [opt.state[p] for p in params]
    b1, b2 = opt.param_groups[0]["betas"]
    steps = vector([torch.as_tensor(s["step"]) for s in states])
    assert steps.min() == steps.max() and steps.min() > 0
    m = vector([s["exp_avg"] for s in states]) / (1 - b1 ** steps[0])
    v = vector([s["exp_avg_sq"] for s in states]) / (1 - b2 ** steps[0])
    return m, v, abs(m) * v


def coordinates(model):
    for order, core in zip(model.orders, model.cores):
        for name, p in core.named_parameters():
            gate, _, key = name.rpartition(".")
            for idx in np.ndindex(tuple(p.shape)):
                if not gate:
                    yield order, "reupload", key, idx[0], "", "scale"
                    continue
                i, j = idx
                kind = "diag" if i == j else "real" if key == "raw_real" else "imag"
                if i > j:
                    kind = "mirror"
                elif i == j and key == "raw_imag":
                    kind = "null"
                yield order, gate, key, i, j, kind


def physical(model):
    """Generator coefficients and unitaries, computed in double precision on CPU."""
    pauli = dict(I=np.eye(2), X=np.array([[0, 1], [1, 0]]),
                 Y=np.array([[0, -1j], [1j, 0]]), Z=np.diag([1, -1]))
    result, gates = {}, {}
    for order, core in zip(model.orders, model.cores):
        for i, s in enumerate(core.reupload_scale.detach().cpu().tolist()):
            result[order, "reupload", str(i)] = s
        for name, gate in core.named_modules():
            if not hasattr(gate, "raw_real"):
                continue
            assert gate.param_scale == 1
            a = gate.raw_real.detach().cpu().double().numpy() + 1j * gate.raw_imag.detach().cpu().numpy()
            h = (a + a.conj().T) / 2
            vals, vecs = np.linalg.eigh(h)
            gates[order, name] = (vecs * np.exp(1j * vals)) @ vecs.conj().T
            for letters in itertools.product(pauli, repeat=1 if len(h) == 2 else 2):
                if set(letters) == {"I"}:
                    continue
                op = pauli[letters[0]]
                if len(letters) == 2:
                    op = np.kron(op, pauli[letters[1]])
                result[order, name, "".join(letters)] = -2 * np.trace(op @ h).real / len(h)
    assert len(result) == 2202 and len(gates) == 222
    return result, gates


def distance(a, b):
    return np.arccos(np.clip(abs(np.vdot(a, b)) / len(a), 0, 1))


class TreeTrace:
    def __init__(self, model):
        self.model = model
        self.params = list(model.cores.parameters())
        self.names = list(coordinates(model))
        self.initial = self.prev = vector(self.params)
        assert len(self.names) == len(self.prev) == 4824
        self.initial_c, self.initial_g = physical(model)
        self.c, self.g = self.initial_c, self.initial_g
        self.history = []
        self.travel = []
        append("columns.csv", "id tree gate tensor i j kind",
               ((i, *key) for i, key in enumerate(self.names)))
        self.save_physical(0)
        self.write_step(0, 0)

    def start(self, task):
        self.task = task
        self.base = self.prev
        self.path = np.zeros_like(self.base)

    def write_step(self, task, step):
        with (OUT / "steps.csv").open("a", encoding="ascii") as f:
            if not f.tell():
                f.write("task,step," + ",".join(map(str, range(len(self.prev)))) + "\n")
            f.write(f"{task},{step}," + ",".join("%.9g" % x for x in self.prev) + "\n")

    def record(self, opt, step):
        x = vector(self.params)
        self.path += abs(x - self.prev)
        self.prev = x
        self.write_step(self.task, step)
        if step == 100:
            self.snapshot(opt, step, "warm")

    def snapshot(self, opt, step, stage):
        m, v, score = moments(opt, self.params)
        assert np.isfinite(score).all() and np.isfinite(self.prev).all()
        append("parameters.csv", "task step stage id tree gate tensor i j kind init before value delta drift path m_hat v_hat score",
               ((self.task, step, stage, i, *key, self.initial[i], self.base[i], self.prev[i],
                 self.prev[i]-self.base[i], self.prev[i]-self.initial[i], self.path[i], m[i], v[i], score[i])
                for i, key in enumerate(self.names)))
        return score

    def save_physical(self, task):
        c, g = physical(self.model)
        append("angles.csv", "task tree gate axis unit init before value delta drift",
               ((task, *key, "scale" if key[1] == "reupload" else "rad", self.initial_c[key], self.c[key],
                 x, x-self.c[key], x-self.initial_c[key]) for key, x in c.items()))
        append("gates.csv", "task tree gate rad_from_previous rad_from_init",
               ((task, *key, distance(x, self.g[key]), distance(x, self.initial_g[key])) for key, x in g.items()))
        self.c, self.g = c, g

    def finish(self, opt, steps):
        self.history.append(self.snapshot(opt, steps, "end"))
        self.travel.append(self.path)
        self.save_physical(self.task)
        self.report()
        print(f"[TRACE] task={self.task} steps={steps} saved", flush=True)

    def report(self):
        scores = np.array(self.history)
        travel = np.array(self.travel)
        lines = [f"# S1 sau {self.task}/20 tác vụ", "",
                 "[CSV] parameters.csv, angles.csv, gates.csv. Một seed, chỉ quan sát, không reset.",
                 "So sánh riêng trong từng cây, loại phần tử lặp và đường chéo ảo.",
                 "Top 20% tính theo điểm cuối tác vụ. Tỷ trọng cao riêng lẻ chưa chứng minh tính bền.", ""]
        for tree in self.model.orders:
            idx = [i for i, key in enumerate(self.names) if key[0] == tree and key[-1] not in ("null", "mirror")]
            x = scores[:, idx]
            k = int(np.ceil(len(idx) / 5))
            share = np.sort(x[-1])[-k:].sum() / max(x[-1].sum(), 1e-40)
            lines.append(f"- {tree} · top 20% chiếm {share:.2%} tổng điểm tác vụ {self.task}.")
            append("summary.csv", "task tree n top_share median_score median_path",
                   [(self.task, tree, len(idx), share, np.median(x[-1]), np.median(travel[-1, idx]))])
        if self.task == 20:
            lines.extend(["", "## Kiểm tra trên nửa sau", "",
                          "Trong từng cây và loại, xếp theo điểm trung bình tác vụ 1–10. "
                          "So trung vị nhóm cao và thấp (mỗi nhóm 20%) trên tác vụ 11–20. "
                          "Đạt khi tỷ số điểm ≥ 3 và tỷ số quãng đường ≥ 1,5. "
                          "Dấu hiệu bền nếu đạt ở cả ba cây cho cùng loại. Đây là quy ước thăm dò.", ""])
            found = []
            for kind in ("diag", "real", "imag", "scale"):
                votes = 0
                for tree in self.model.orders:
                    ids = np.array([i for i, key in enumerate(self.names) if key[0] == tree and key[-1] == kind])
                    rank = ids[np.argsort(scores[:10, ids].mean(0))]
                    k = int(np.ceil(len(rank)/5))
                    def compare(a):
                        y = a[10:].mean(0)
                        lo, hi = np.median(y[rank[:k]]), np.median(y[rank[-k:]])
                        return lo, hi, hi / max(lo, 1e-40)
                    sl, sh, sr = compare(scores)
                    pl, ph, pr = compare(travel)
                    ok = sr >= 3 and pr >= 1.5
                    votes += int(ok)
                    append("holdout.csv", "tree kind group_size score_low score_high score_ratio path_low path_high path_ratio pass",
                           [(tree, kind, k, sl, sh, sr, pl, ph, pr, int(ok))])
                    lines.append(f"- {tree} {kind} (n={k}/nhóm) · điểm ×{sr:.3g}, quãng đường ×{pr:.3g}.")
                if votes == 3:
                    found.append(kind)
            verdict = ("Có dấu hiệu phân hóa bền ở " + ", ".join(found) if found else
                       "Chưa đủ bằng chứng phân hóa bền theo tiêu chí đã đặt")
            lines.extend(["", verdict + ". Không suy ra tham số vô dụng hoặc reset cải thiện độ chính xác."])
        else:
            lines.append("\nGiữa run, chưa kết luận.")
        (OUT / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
