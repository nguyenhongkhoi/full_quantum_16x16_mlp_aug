# Parameter survey on Fashion-MNIST (added to the upstream WSC code)

Upstream: https://github.com/umamicode/weight-space-consolidation (commit 026c54e, built on PyCIL).

Added:
- `utils/data.py`: `fashionmnist` and `mnist` datasets. 28x28 images padded to 32x32, a fixed subset of
  `train_per_class` images per class (seed `split_seed`) and a disjoint probe set of `probe_per_class` images.
- `utils/inc_net.py`: backbone `resnet32mnist` (upstream ResNet-32 with one input channel).
- `models/replay_probe.py`: the upstream `replay` learner with the same training, plus per-parameter
  measurements (gradient, path, displacement, WSC score, dormant channels) saved per task.
- `diag/summarize_survey.py`: summary CSVs (accuracy matrix, forgetting, low-learning and drop fractions).
- `trainer.py`: CPU device fix (`--device -1`) and dataset settings from the config; `main.py`: optional
  `--data-root`, `--out-dir`, `--smoke-epochs`, `--device`.

Runs (class-IL, 5 tasks x 2 classes, 1000 new images per task, ResNet-32, upstream replay hyperparameters):
- `exps/fashion_survey/run1_no_old.json`: no old data (`memory_per_class` 0).
- `exps/fashion_survey/run2_old60.json`: 300 exemplars per old class = 60% of its 500 images (herding).

```
powershell -ExecutionPolicy Bypass -File run_fashion_survey.ps1 -Python <python.exe> -Data <folder with FashionMNIST/raw> -Device 0
```

## Gap 1: plasticity gap with quantum and classical backbones (added 2026-12-24)

- `convs/quantum_backbones.py`: `vqc_su4` (11-qubit FRQI + 8 ladders of SU(4) gates, 1,200 angles),
  `vqc_free` (same shape, free real 4x4 matrices, 1,280), `mlp16` (1,231). Plain PyTorch.
- `models/replay_probe.py`: `reinit_each_task` (fresh network every task, same data: reference arm for
  PG(t) = a_reinit(t,t) - a_cont(t,t)), `optimizer` sgd (upstream) or adam (`adam_lr`, `adam_wd`),
  `num_workers`, probe accuracy (`probe.csv`, held-out training images, used as validation).
- `trainer.py`: `init_seed` sets the torch/numpy seed (upstream fixed 1; class order still from `seed`).
- `diag/make_jobs.py`, `diag/run_queue.py`, `diag/summarize_gap1.py`, `diag/check_backbones.py`, `run_gap1.ps1`:
  91 jobs (7 capacity checks, 84 gap-1 runs: 4 backbones, sgd and adam for the small ones, memory 0 and
  300 per class, seeds 0-2, arms cont and reinit), run in parallel with a smoke pass first.

```
powershell -ExecutionPolicy Bypass -File run_gap1.ps1 -Python <python.exe> -Data <folder with FashionMNIST/raw> -Parallel 6
```

## Fisher trace (added 2026-12-24)

`fisher.csv` in each run: per task, before and after training, on two fixed probes of 64 held-out training images
(`task0` = classes of the first task, as in arXiv:2511.17228; `cur` = classes of the current task):
Tr(F) = mean_x ||grad log p(y|x)||^2, gradient L2 of the mean loss on the same batch, weight L2.
Each is split into backbone (`convnet.*`) and head (`fc.*`). Network in eval mode; the training random stream is not changed.
`summary/fisher_summary.csv`: seed means; `_rel` columns divide by the same run's value after task 0.
Correctness check against the closed form of the linear head: `python diag/check_fisher.py`.
