"""ER with optional partial projection against replay from the preceding task."""
import csv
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
        parser.add_argument("--variant", choices=["standard", "adaptive", "drop", "penalty", "agem"],
                            default="standard")
        parser.add_argument("--margin_adaptive", action="store_true")
        return parser

    def begin_task(self, dataset):
        self.variant = "adaptive" if self.args.margin_adaptive else self.args.variant
        self.started = time.monotonic()
        self.reference_rng = torch.Generator().manual_seed(self.args.seed + self.current_task)
        self.stats = torch.zeros(6, device=self.device)
        self.steps = 0
        self.references = 0
        torch.cuda.reset_peak_memory_stats()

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
            images, targets = self.buffer.get_data(
                self.args.minibatch_size, transform=self.transform, device=self.device)[:2]
            inputs = torch.cat((inputs, images))
            labels = torch.cat((labels, targets))
        outputs = self.net(inputs)
        loss = self.loss(outputs, labels)
        if self.variant == "penalty" and replay:
            replay_margin = margin(outputs[len(original):], targets)
            loss = loss + 0.5 * (0.5 - replay_margin).clamp_min(0).square().mean()
        loss.backward()
        self.adjust(reference)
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
                             torch.cuda.max_memory_allocated() / 2**20])
