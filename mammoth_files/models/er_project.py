"""ER with optional partial projection against replay from the preceding task."""
import csv
import copy
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector

from models import er_s1


def margin(logits, labels):
    probs = logits.softmax(1)
    correct = probs.gather(1, labels[:, None]).flatten()
    rival = probs.scatter(1, labels[:, None], -torch.inf).amax(1)
    return correct - rival


class ErProject(er_s1.ErS1):
    NAME = "er-project"

    @staticmethod
    def get_parser(parser):
        parser = er_s1.ErS1.get_parser(parser)
        parser.add_argument("--projection_strength", type=float, choices=[0.0, 0.5, 1.0], required=True)
        parser.add_argument("--variant", choices=["standard", "adaptive", "drop", "penalty", "agem",
                                                  "mir", "adam_loss", "adam_margin", "bzero"],
                            default="standard")
        parser.add_argument("--retention", type=float, default=0.9)
        parser.add_argument("--candidates", type=int, default=64)
        parser.add_argument("--margin_adaptive", action="store_true")
        return parser

    def begin_task(self, dataset):
        self.variant = "adaptive" if self.args.margin_adaptive else self.args.variant
        self.started = time.monotonic()
        self.reference_rng = torch.Generator().manual_seed(self.args.seed + self.current_task)
        self.stats = torch.zeros(6, device=self.device)
        self.steps = 0
        self.references = 0
        self.attempts = self.corrections = 0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    @torch.no_grad()
    def put(self, values):
        for p, value in zip(self.net.parameters(), values):
            p.copy_(value)

    def select_replay(self, x, y):
        """MIR on a new-only virtual update. Restore parameters, BN and optimizer."""
        size = self.args.minibatch_size
        if not self.current_task or self.variant not in ("mir", "adam_loss", "adam_margin"):
            return self.buffer.get_data(size, transform=self.transform, device=self.device)
        pool = self.buffer.get_data(self.args.candidates, transform=self.transform, device=self.device)
        images, targets = pool[:2]
        params = list(self.net.parameters())
        initial = [p.detach().clone() for p in params]
        bn = [(b, b.clone()) for name, b in self.net.named_buffers()
              if name.endswith(("running_mean", "running_var", "num_batches_tracked"))]
        training = self.net.training
        def predict():
            return torch.cat([self.net(b) for b in images.split(size)])
        try:
            self.opt.zero_grad(set_to_none=True)
            self.loss(self.net(x), y).backward()
            self.net.eval()
            with torch.no_grad():
                for b, v in bn:
                    b.copy_(v)
                before = predict()
                if self.variant == "mir":
                    for p in params:
                        if p.grad is not None:
                            p.add_(p.grad, alpha=-self.opt.param_groups[0]["lr"])
                else:
                    # Same parameter objects, independent Adam history.
                    virtual = torch.optim.Adam(params)
                    virtual.load_state_dict(copy.deepcopy(self.opt.state_dict()))
                    virtual.step()
                after = predict()
                if self.variant == "adam_margin":
                    def gap(z):
                        return (z.gather(1, targets[:, None]).flatten()
                                - z.scatter(1, targets[:, None], -torch.inf).amax(1))
                    m, n = gap(before), gap(after)
                    score = m - n
                    score += ((m > 0) & (n <= 0)) * (2*score.abs().max()+1)
                else:
                    score = (F.cross_entropy(after, targets, reduction="none")
                             - F.cross_entropy(before, targets, reduction="none"))
                chosen = score.topk(size).indices
                self.attempts += 1
                return tuple(a[chosen] for a in pool)
        finally:
            self.put(initial)
            self.net.train(training)
            self.opt.zero_grad(set_to_none=True)

    def project_step(self, images, labels, tasks):
        """Protect one previously correct old pair. Keep the real Adam moments."""
        params = list(self.net.parameters())
        start = [p.detach().clone() for p in params]
        self.opt.step()
        if not self.current_task:
            return
        self.attempts += 1
        end = [p.detach().clone() for p in params]
        training = self.net.training
        self.net.eval()
        try:
            with torch.no_grad():
                z1 = self.net(images)
                self.put(start)
                z0 = self.net(images)
                m0 = z0.gather(1, labels[:, None])-z0
                m1 = z1.gather(1, labels[:, None])-z1
                valid = (tasks < self.current_task) & (z0.argmax(1) == labels)
                violation = (self.args.retention*m0-m1).masked_fill(~valid[:, None], -torch.inf)
                violation.scatter_(1, labels[:, None], -torch.inf)
                if violation.max() <= 0:
                    return
                i, j = divmod(violation.argmax().item(), z0.shape[1])
            logits = self.net(images[i:i+1])
            a = torch.autograd.grad(logits[0, labels[i]]-logits[0, j], params)
            with torch.no_grad():
                group = self.opt.param_groups[0]
                beta = group["betas"][1]
                directions = []
                for p, grad in zip(params, a):
                    state = self.opt.state[p]
                    v = state["exp_avg_sq"] / (1-beta**float(state["step"]))
                    directions.append(grad / (v.sqrt()+group["eps"]))
                # The common learning rate cancels in the single-constraint solution.
                av = parameters_to_vector(a)
                dv = parameters_to_vector(directions)
                delta = parameters_to_vector(end)-parameters_to_vector(start)
                deficit = (self.args.retention-1)*m0[i, j]-av.dot(delta)
                denom = av.dot(dv)
                if deficit > 0 and denom > 1e-12:
                    scale = deficit/denom
                    if not torch.isfinite(scale):
                        raise FloatingPointError("invalid B0 step")
                    for value, direction in zip(end, directions):
                        value.add_(scale*direction)
                    self.corrections += 1
        finally:
            self.put(end)
            self.net.train(training)

    def reference_gradient(self):
        if not self.current_task or not self.args.projection_strength:
            return None
        if self.variant == "agem":
            indices = torch.arange(len(self.buffer))
        else:
            previous = self.buffer.task_labels[:len(self.buffer)] == self.current_task - 1
            indices = previous.nonzero().flatten().cpu()
        if not len(indices):
            return None
        order = torch.randperm(len(indices), generator=self.reference_rng)
        chosen = indices[order[:self.args.minibatch_size]]
        images = self.buffer.examples[chosen].to(self.device)
        labels = self.buffer.labels[chosen].to(self.device)
        self.opt.zero_grad()
        logits = self.net(images)
        self.strength = self.args.projection_strength
        loss = self.loss(logits, labels)
        if self.variant == "agem":
            self.strength = 1.0
        elif self.variant == "adaptive":
            self.strength = (1 - margin(logits.detach(), labels).mean() / 0.5).clamp(0, 1)
        elif self.variant == "drop":
            stored = self.buffer.logits[chosen, 0].to(self.device)
            weights = (stored - margin(logits.detach(), labels)).clamp_min(0)
            # Replace only the CE term, preserving S1's router balancing loss.
            ce = F.cross_entropy(logits, labels, reduction="none")
            total = weights.sum()
            weighted = weights.dot(ce) / total.clamp_min(1e-8)
            loss = loss + torch.where(total > 1e-8, weighted - ce.mean(), 0.0)
        loss.backward()
        return parameters_to_vector([p.grad for p in self.net.parameters() if p.grad is not None])

    @torch.no_grad()
    def adjust(self, reference):
        gradients = [p.grad for p in self.net.parameters() if p.grad is not None]
        current = parameters_to_vector(gradients)
        before = current.norm()
        self.stats[0] += before
        if reference is None:
            self.stats[1] += before
            return
        dot = current.dot(reference)
        squared = reference.dot(reference)
        cosine = dot / (before * squared.sqrt() + 1e-12)
        self.stats[5] += self.strength
        scale = self.strength * dot.clamp_max(0) / (squared + 1e-12)
        current.sub_(reference * scale)
        offset = 0
        for grad in gradients:
            grad.copy_(current[offset:offset + grad.numel()].view_as(grad))
            offset += grad.numel()
        self.stats[1] += current.norm()
        self.stats[2] += cosine
        self.stats[3] += (dot < 0)
        self.stats[4] += squared.sqrt()
        self.references += 1

    def observe(self, inputs, labels, not_aug_inputs, epoch=None):
        original = labels
        reference = self.reference_gradient()
        self.opt.zero_grad()
        replay = self.variant != "agem" and not self.buffer.is_empty()
        if replay:
            sample = self.select_replay(inputs, labels)
            images, targets = sample[:2]
            inputs = torch.cat((inputs, images))
            labels = torch.cat((labels, targets))
        outputs = self.net(inputs)
        loss = self.loss(outputs, labels)
        if self.variant == "penalty" and replay:
            replay_margin = margin(outputs[len(original):], targets)
            loss = loss + 0.5 * (0.5 - replay_margin).clamp_min(0).square().mean()
        loss.backward()
        self.adjust(reference)
        if replay and self.variant == "bzero":
            self.project_step(images, targets, sample[2])
        else:
            self.opt.step()
        if self.variant != "agem":
            slots = torch.zeros(len(original), 1, device=self.device) if self.variant == "drop" else None
            self.buffer.add_data(examples=not_aug_inputs, labels=original, logits=slots,
                                 task_labels=torch.full_like(original, self.current_task))
        self.steps += 1
        if self.steps == 1 or self.steps % 100 == 0:
            print(f"[ER] task={self.current_task + 1} step={self.steps} refs={self.references} "
                  f"seconds={time.monotonic() - self.started:.1f}", flush=True)
        return loss.item()

    @torch.no_grad()
    def save_margins(self):
        # Store one end-of-task value per retained sample in its reservoir slot.
        current = self.buffer.task_labels[:len(self.buffer)] == self.current_task
        training = self.net.training
        self.net.eval()
        try:
            for ids in current.nonzero().flatten().split(self.args.minibatch_size):
                if ids.numel():
                    logits = self.net(self.buffer.examples[ids].to(self.device))
                    labels = self.buffer.labels[ids].to(self.device)
                    self.buffer.logits[ids, 0] = margin(logits, labels).cpu()
        finally:
            self.net.train(training)

    def end_task(self, dataset):
        print(f"[INTERVENTION] variant={self.variant} attempts={self.attempts} corrections={self.corrections}", flush=True)
        if self.variant == "drop":
            self.save_margins()
        elif self.variant == "agem":
            # Reserve an equal budget per task, drawn from the shuffled training subset.
            remaining = self.args.buffer_size // (self.args.stop_after or dataset.N_TASKS)
            for _, labels, images in dataset.train_loader:
                count = min(remaining, len(labels))
                self.buffer.add_data(examples=images[:count], labels=labels[:count])
                remaining -= count
                if not remaining or self.args.debug_mode:
                    break
        if self.current_task and self.args.projection_strength and not self.references:
            raise RuntimeError("No previous-task reference gradients")
        path = Path("logs") / (os.environ["FASHION_RUN"] + "_grad.csv")
        before, after, cosine, conflicts, ref_norm, strength = self.stats.tolist()
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if handle.tell() == 0:
                writer.writerow(["task", "steps", "references", "norm_before", "norm_after",
                                 "cosine", "conflict_fraction", "ref_norm", "mean_strength", "train_seconds", "peak_mib"])
            means = [x / self.references if self.references else None for x in (cosine, conflicts, ref_norm, strength)]
            writer.writerow([self.current_task + 1, self.steps, self.references, before / self.steps,
                             after / self.steps, *means, time.monotonic() - self.started,
                             torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0])
