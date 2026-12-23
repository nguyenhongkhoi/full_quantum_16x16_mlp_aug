"""Replay learner with per-parameter diagnostics (parameter survey).

Training is the same as models/replay.py: same optimizer, learning rates, epochs, milestones, batch size,
weight decay and herding exemplars. Only measurements are added:
  - per coordinate, for each task: mean |grad|, mean |grad| of the first and last epoch, path length
    sum |delta theta|, displacement |theta_end - theta_start|, displacement after the first epoch,
    and the upstream WSC score EMA|g| * EMA g^2 at the end of the task;
  - per epoch: loss, train accuracy, gradient norm, update norm, test accuracy every eval_every epochs;
  - per task: tau-dormant channels on a fixed probe set (training images outside the training subset),
    measured before and after training the task, and accuracy per task group.
  - per task, before and after training: empirical Fisher trace, batch gradient L2 and weight L2 on fixed
    64-image probes, split into backbone and head (fisher.csv).
memory_per_class = 0 gives the run without old data (no exemplars are stored).
"""
import json
import logging
import os

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

import models.base as base_module
import models.replay as base_replay
from models.replay import Replay
from torch import optim
from utils.inc_net import IncrementalNet
from utils import data as data_module
from utils.data_manager import DummyDataset
from utils.toolkit import accuracy

BETA_ABS, BETA_SQ = 0.9, 0.999
TAUS = (0.0, 0.1)
FISHER_N = 64  # probe size used by arXiv:2511.17228


class ReplayProbe(Replay):
    def __init__(self, args):
        super().__init__(args)
        self.out_dir = args.get("out_dir", "survey_out")
        os.makedirs(self.out_dir, exist_ok=True)
        self.eval_every = int(args.get("eval_every", 10))
        self.epoch_rows = []
        self.task_rows = []
        self._dm = None
        if args.get("smoke_epochs"):  # smoke test only: shorten every task, keep everything else
            base_replay.init_epoch = base_replay.epochs = int(args["smoke_epochs"])
        if "num_workers" in args:  # 0 avoids re-spawning loader processes on Windows; data are tiny
            base_replay.num_workers = base_module.NUM_WORKERS = int(args["num_workers"])
        if args.get("torch_threads"):
            torch.set_num_threads(int(args["torch_threads"]))
        self.reinit = bool(args.get("reinit_each_task", False))

    # ------------------------------------------------------------------ bookkeeping
    def _evaluate(self, y_pred, y_true):
        ret = {}
        grouped = accuracy(y_pred.T[0], y_true, self._known_classes, increment=self.args["increment"])
        ret["grouped"] = grouped
        ret["top1"] = grouped["total"]
        # trainer.py always reads "top5"; with fewer than 5 seen classes it holds top-(number of classes)
        ret["top5"] = np.around(
            (y_pred.T == np.tile(y_true, (self.topk, 1))).sum() * 100 / len(y_true), decimals=2)
        return ret

    def build_rehearsal_memory(self, data_manager, per_class):
        if not per_class:
            logging.info("memory_per_class = 0: no exemplars stored")
            return
        super().build_rehearsal_memory(data_manager, per_class)

    def incremental_train(self, data_manager):
        self._dm = data_manager
        if self.reinit and self._cur_task >= 0:
            # reference arm for the plasticity gap: a fresh network (backbone and head) for every task,
            # trained on exactly the data the continual run sees at this task (new classes + exemplars)
            self._network = IncrementalNet(self.args, False)
        super().incremental_train(data_manager)
        self.topk = min(5, self._total_classes)  # upstream top-5 fails while fewer than 5 classes are seen

    def _tracked(self):
        return [(n, p) for n, p in self._network.named_parameters()
                if p.requires_grad and not n.startswith("convnet.fc.")]

    # ------------------------------------------------------------------ optimizer
    def _train(self, train_loader, test_loader):
        self._network.to(self._device)
        first = self._cur_task == 0
        milestones = base_replay.init_milestones if first else base_replay.milestones
        gamma = base_replay.init_lr_decay if first else base_replay.lrate_decay
        name = self.args.get("optimizer", "sgd")
        if name == "sgd":  # upstream settings
            lr = base_replay.init_lr if first else base_replay.lrate
            wd = base_replay.init_weight_decay if first else base_replay.weight_decay
            optimizer = optim.SGD(self._network.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
        elif name == "adam":  # same schedule shape, lr and weight decay from the config
            optimizer = optim.Adam(self._network.parameters(), lr=float(self.args["adam_lr"]),
                                   weight_decay=float(self.args.get("adam_wd", 0.0)))
        else:
            raise ValueError(name)
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=milestones, gamma=gamma)
        if first:
            self._init_train(train_loader, test_loader, optimizer, scheduler)
        else:
            self._update_representation(train_loader, test_loader, optimizer, scheduler)

    # ------------------------------------------------------------------ dormant channels
    def _probe_loader(self):
        trsf = transforms.Compose([*self._dm._test_trsf, *self._dm._common_trsf])
        data = data_module.PROBE["data"]
        return DataLoader(DummyDataset(data, np.zeros(len(data), dtype=np.int64), trsf, False),
                          batch_size=250, shuffle=False, num_workers=0)

    def _dormant(self, tag):
        convnet = self._network.convnet
        sums, counts, hooks = {}, {}, []
        if not hasattr(convnet, "bn_1"):  # channel dormancy is defined for the ResNet backbone only
            return [], {}

        def hook(name, relu):
            def fn(_module, _inputs, output):
                act = F.relu(output) if relu else output
                value = act.detach().abs().mean(dim=(2, 3)).sum(dim=0)
                sums[name] = sums.get(name, 0) + value
                counts[name] = counts.get(name, 0) + act.shape[0]
            return fn

        hooks.append(convnet.bn_1.register_forward_hook(hook("bn_1", True)))
        for stage_name in ("stage_1", "stage_2", "stage_3"):
            for index, block in enumerate(getattr(convnet, stage_name)):
                prefix = "{}.{}".format(stage_name, index)
                hooks.append(block.bn_a.register_forward_hook(hook(prefix + ".a", True)))
                hooks.append(block.register_forward_hook(hook(prefix + ".out", False)))
        was_training = self._network.training
        self._network.eval()
        with torch.no_grad():
            for _, inputs, _ in self._probe_loader():
                self._network(inputs.to(self._device))
        for h in hooks:
            h.remove()
        self._network.train(was_training)
        rows, channel_means = [], {}
        for name in sums:
            mean = (sums[name] / counts[name]).cpu().numpy()
            channel_means[name] = mean
            score = mean / max(mean.mean(), 1e-12)
            row = {"task": self._cur_task, "when": tag, "layer": name, "channels": len(mean)}
            for tau in TAUS:
                row["dormant_tau{}".format(tau)] = float((score <= tau).mean()) if tau > 0 else float((mean <= 1e-8).mean())
            rows.append(row)
        return rows, channel_means

    # ------------------------------------------------------------------ Fisher trace (Chen & Zhang, arXiv:2511.17228)
    def _fisher_sets(self):
        """Fixed probe subsets: FISHER_N held-out images of task 0 (as in arXiv:2511.17228) and of the
        current task. Same images for every task and every arm (rng seeded from the split seed)."""
        order = list(self._dm._class_order)
        labels = np.array([order.index(int(y)) for y in data_module.PROBE["targets"]])
        sets = {}
        for name, low, high in (("task0", 0, self.args["init_cls"]), ("cur", self._known_classes, self._total_classes)):
            idx = np.where((labels >= low) & (labels < high))[0]
            rng = np.random.RandomState(int(self.args.get("split_seed", 0)) + 7 + low)
            sets[name] = np.sort(rng.permutation(idx)[:FISHER_N])
        return sets, labels

    def _fisher(self, tag):
        with torch.random.fork_rng():  # the probe loader draws a seed; keep the training stream unchanged
            return self._fisher_rows(tag)

    def _fisher_rows(self, tag):
        """Empirical Fisher trace Tr(F) = mean_x ||grad_theta log p(y|x)||^2 (per-sample gradients),
        gradient L2 of the mean loss on the same fixed batch, and weight L2 norms; split into
        backbone (convnet.*) and head (fc.*). Network in eval mode (BN running statistics)."""
        sets, labels = self._fisher_sets()
        trsf = transforms.Compose([*self._dm._test_trsf, *self._dm._common_trsf])
        named = [(n, p) for n, p in self._network.named_parameters() if p.requires_grad]
        params = [p for _, p in named]
        is_head = [n.startswith("fc.") for n, _ in named]
        was_training = self._network.training
        self._network.eval()
        rows = []
        for probe_name, idx in sets.items():
            if len(idx) == 0:
                continue
            data = data_module.PROBE["data"][idx]
            ys = torch.as_tensor(labels[idx], dtype=torch.long)
            loader = DataLoader(DummyDataset(data, np.zeros(len(data), dtype=np.int64), trsf, False),
                                batch_size=len(idx), shuffle=False, num_workers=0)
            xs = torch.cat([inputs for _, inputs, _ in loader])
            xs, ys = xs.to(self._device), ys.to(self._device)
            tr = {"all": 0.0, "backbone": 0.0, "head": 0.0}
            for i in range(len(idx)):
                logp = F.log_softmax(self._network(xs[i:i + 1])["logits"], dim=1)[0, ys[i]]
                grads = torch.autograd.grad(logp, params, allow_unused=True)
                for g, h in zip(grads, is_head):
                    if g is None:
                        continue
                    s = float((g * g).sum())
                    tr["all"] += s
                    tr["head" if h else "backbone"] += s
            loss = F.cross_entropy(self._network(xs)["logits"], ys)
            grads = torch.autograd.grad(loss, params, allow_unused=True)
            gl2 = {"all": 0.0, "backbone": 0.0, "head": 0.0}
            for g, h in zip(grads, is_head):
                if g is None:
                    continue
                s = float((g * g).sum())
                gl2["all"] += s
                gl2["head" if h else "backbone"] += s
            with torch.no_grad():
                w_bb = sum(float((p * p).sum()) for p, h in zip(params, is_head) if not h) ** 0.5
                w_hd = sum(float((p * p).sum()) for p, h in zip(params, is_head) if h) ** 0.5
            row = {"task": self._cur_task, "when": tag, "probe": probe_name, "n": len(idx)}
            for k in ("all", "backbone", "head"):
                row["fisher_tr_" + k] = tr[k] / len(idx)
            for k in ("all", "backbone", "head"):
                row["grad_l2_" + k] = gl2[k] ** 0.5
            row["weight_l2_backbone"], row["weight_l2_head"] = w_bb, w_hd
            row["probe_loss"] = float(loss)
            rows.append(row)
        self._network.train(was_training)
        return rows

    # ------------------------------------------------------------------ training loops
    def _init_train(self, train_loader, test_loader, optimizer, scheduler):
        self._run(base_replay.init_epoch, train_loader, test_loader, optimizer, scheduler)

    def _update_representation(self, train_loader, test_loader, optimizer, scheduler):
        self._run(base_replay.epochs, train_loader, test_loader, optimizer, scheduler)

    def _run(self, n_epochs, train_loader, test_loader, optimizer, scheduler):
        task = self._cur_task
        named = self._tracked()
        names = [n for n, _ in named]
        params = [p for _, p in named]
        zeros = lambda: [torch.zeros_like(p) for p in params]
        theta0 = [p.detach().clone() for p in params]
        sum_abs, m_abs, v_sq, path, epoch_abs = zeros(), zeros(), zeros(), zeros(), zeros()
        first_abs = last_abs = disp_first = None
        steps_total = 0

        dormant_rows, before_means = self._dormant("before")
        fisher_rows = self._fisher("before")
        memory = self._get_memory()
        n_memory = 0 if memory is None else len(memory[1])
        n_samples = len(train_loader.dataset)

        for epoch in range(n_epochs):
            self._network.train()
            losses, correct, total, steps = 0.0, 0, 0, 0
            grad_norms = []
            theta_epoch = [p.detach().clone() for p in params]
            for _, inputs, targets in train_loader:
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                logits = self._network(inputs)["logits"]
                loss = F.cross_entropy(logits, targets)
                optimizer.zero_grad()
                loss.backward()
                with torch.no_grad():
                    norm_sq = 0.0
                    for i, p in enumerate(params):
                        if p.grad is None:
                            continue
                        g = p.grad
                        a = g.abs()
                        sum_abs[i] += a
                        epoch_abs[i] += a
                        m_abs[i].mul_(BETA_ABS).add_(a, alpha=1 - BETA_ABS)
                        v_sq[i].mul_(BETA_SQ).addcmul_(g, g, value=1 - BETA_SQ)
                        norm_sq += float((g * g).sum())
                    grad_norms.append(norm_sq ** 0.5)
                    before = [p.detach().clone() for p in params]
                optimizer.step()
                with torch.no_grad():
                    for i, p in enumerate(params):
                        path[i] += (p.detach() - before[i]).abs()
                losses += loss.item()
                correct += int((logits.argmax(1) == targets).sum())
                total += len(targets)
                steps += 1
            steps_total += steps
            scheduler.step()
            with torch.no_grad():
                update_norm = sum(float(((p - t) ** 2).sum()) for p, t in zip(params, theta_epoch)) ** 0.5
                if epoch == 0:
                    first_abs = [e / steps for e in epoch_abs]
                    disp_first = [(p.detach() - t).abs() for p, t in zip(params, theta0)]
                if epoch == n_epochs - 1:
                    last_abs = [e / steps for e in epoch_abs]
                for e in epoch_abs:
                    e.zero_()
            test_acc = ""
            if (epoch + 1) % self.eval_every == 0 or epoch == n_epochs - 1 or epoch == 0:
                test_acc = float(self._compute_accuracy(self._network, test_loader))
            row = {"task": task, "epoch": epoch + 1, "lr": optimizer.param_groups[0]["lr"],
                   "steps": steps, "train_loss": losses / steps, "train_acc": 100.0 * correct / total,
                   "grad_norm_mean": float(np.mean(grad_norms)), "update_norm": update_norm, "test_acc": test_acc}
            self.epoch_rows.append(row)
            logging.info("Task {} epoch {}/{} loss {:.4f} train {:.2f} test {} grad {:.4f} update {:.4f}".format(
                task, epoch + 1, n_epochs, row["train_loss"], row["train_acc"], test_acc,
                row["grad_norm_mean"], update_norm))

        after_rows, after_means = self._dormant("after")
        dormant_rows += after_rows
        fisher_rows += self._fisher("after")
        with torch.no_grad():
            disp = [(p.detach() - t).abs() for p, t in zip(params, theta0)]
            score = [m * v for m, v in zip(m_abs, v_sq)]
            mean_abs = [s / steps_total for s in sum_abs]

        def flat(tensors):
            return torch.cat([t.detach().reshape(-1).float().cpu() for t in tensors]).numpy()

        sizes = [p.numel() for p in params]
        np.savez_compressed(
            os.path.join(self.out_dir, "task{:02d}_params.npz".format(task)),
            names=np.array(names), sizes=np.array(sizes), shapes=np.array([str(tuple(p.shape)) for p in params]),
            mean_abs_grad=flat(mean_abs), first_epoch_abs_grad=flat(first_abs), last_epoch_abs_grad=flat(last_abs),
            path=flat(path), displacement=flat(disp), displacement_first_epoch=flat(disp_first),
            wsc_score=flat(score), theta_start=flat(theta0), theta_end=flat(params),
            **{"dormant_before/" + k: v for k, v in before_means.items()},
            **{"dormant_after/" + k: v for k, v in after_means.items()})
        self.task_rows.append({"task": task, "classes": "{}-{}".format(self._known_classes, self._total_classes - 1),
                               "train_samples": n_samples, "memory_samples": n_memory,
                               "new_samples": n_samples - n_memory, "epochs": n_epochs, "sgd_steps": steps_total,
                               "theta_displacement_l2": float(np.sqrt((flat(disp) ** 2).sum())),
                               "path_l1": float(flat(path).sum())})
        self._write_csv("dormant.csv", dormant_rows, append=task > 0)
        self._write_csv("fisher.csv", fisher_rows, append=task > 0)
        self._write_csv("epochs.csv", self.epoch_rows)
        self._write_csv("tasks.csv", self.task_rows)

    def after_task(self):
        y_pred, y_true = self._eval_cnn(self.test_loader)
        pred = y_pred.T[0]
        inc = self.args["increment"]
        rows = []
        for start in range(0, self._total_classes, inc):
            mask = (y_true >= start) & (y_true < start + inc)
            rows.append({"after_task": self._cur_task, "group": start // inc,
                         "acc": float((pred[mask] == y_true[mask]).mean() * 100)})
        self._write_csv("acc_matrix.csv", rows, append=self._cur_task > 0)
        self._write_csv("probe.csv", [self._probe_accuracy()], append=self._cur_task > 0)
        super().after_task()
        with open(os.path.join(self.out_dir, "status.json"), "w") as f:
            json.dump({"done_tasks": self._cur_task + 1, "exemplars": self.exemplar_size}, f)

    def _probe_accuracy(self):
        """Accuracy on the held-out probe images (training images outside the subset): a validation set."""
        order = list(self._dm._class_order)
        labels = np.array([order.index(int(y)) for y in data_module.PROBE["targets"]])
        loader = self._probe_loader()
        preds = []
        self._network.eval()
        with torch.no_grad():
            for _, inputs, _ in loader:
                preds.append(self._network(inputs.to(self._device))["logits"].argmax(1).cpu().numpy())
        pred = np.concatenate(preds)
        seen = labels < self._total_classes
        row = {"after_task": self._cur_task, "probe_acc_seen": float((pred[seen] == labels[seen]).mean() * 100)}
        inc = self.args["increment"]
        for start in range(0, self._dm.get_total_classnum(), inc):  # fixed columns; unseen groups left empty
            mask = (labels >= start) & (labels < start + inc)
            seen_group = start < self._total_classes
            row["group{}".format(start // inc)] = float((pred[mask] == labels[mask]).mean() * 100) if seen_group else ""
        return row

    def _write_csv(self, name, rows, append=False):
        if not rows:
            return
        path = os.path.join(self.out_dir, name)
        keys = list(rows[0].keys())
        mode = "a" if append and os.path.exists(path) else "w"
        with open(path, mode) as f:
            if mode == "w":
                f.write(",".join(keys) + "\n")
            for r in rows:
                f.write(",".join(str(r[k]) for k in keys) + "\n")
