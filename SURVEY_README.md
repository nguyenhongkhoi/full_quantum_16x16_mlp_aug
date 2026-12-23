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
