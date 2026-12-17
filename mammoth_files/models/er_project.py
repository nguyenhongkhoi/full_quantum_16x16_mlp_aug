"""ER with optional partial projection against replay from the preceding task."""
import csv
import os
import time
from pathlib import Path

import torch
from torch.nn.utils import parameters_to_vector

from models import er_s1


class ErProject(er_s1.ErS1):
    NAME = "er-project"

    @staticmethod
    def get_parser(parser):
        parser = er_s1.ErS1.get_parser(parser)
        parser.add_argument("--projection_strength", type=float, choices=[0.0, 0.5], required=True)
        parser.add_argument("--margin_adaptive", action="store_true")
        return parser

    def begin_task(self, dataset):
        self.started = time.monotonic()
        self.reference_rng = torch.Generator().manual_seed(self.args.seed + self.current_task)
        self.stats = torch.zeros(6, device=self.device)
        self.steps = 0
        self.references = 0
        torch.cuda.reset_peak_memory_stats()

    def reference_gradient(self):
        if not self.current_task or not self.args.projection_strength:
            return None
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
        if self.args.margin_adaptive:
            probs = logits.detach().softmax(1)
            correct = probs.gather(1, labels[:, None]).flatten()
            rival = probs.scatter(1, labels[:, None], -torch.inf).amax(1)
            self.strength = (1 - (correct - rival).mean() / 0.5).clamp(0, 1)
        self.loss(logits, labels).backward()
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
        if not self.buffer.is_empty():
            images, targets, _ = self.buffer.get_data(
                self.args.minibatch_size, transform=self.transform, device=self.device)
            inputs = torch.cat((inputs, images))
            labels = torch.cat((labels, targets))
        loss = self.loss(self.net(inputs), labels)
        loss.backward()
        self.adjust(reference)
        self.opt.step()
        self.buffer.add_data(examples=not_aug_inputs, labels=original,
                             task_labels=torch.full_like(original, self.current_task))
        self.steps += 1
        if self.steps == 1 or self.steps % 100 == 0:
            print(f"[ER] task={self.current_task + 1} step={self.steps} refs={self.references} "
                  f"seconds={time.monotonic() - self.started:.1f}", flush=True)
        return loss.item()

    def end_task(self, dataset):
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
