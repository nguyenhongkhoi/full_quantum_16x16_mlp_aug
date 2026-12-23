"""Write the job list for the overnight queue: capacity check, then gap 1 (plasticity gap, class-IL 5 tasks).

Models: resnet32mnist (upstream backbone), vqc_su4 (quantum), vqc_free (same circuit, no unitarity), mlp16.
Optimizers: sgd = upstream (lr 0.1, momentum 0.9, weight decay 5e-4 then 2e-4); adam = lr 0.01, no weight decay,
same schedule shape (small models only).
Capacity: one task with all 10 classes (500 images each), 200 epochs, seed 0.
Gap 1: 5 tasks x 2 classes, 1000 new images per task, memory 0 or 300 exemplars per old class (60%),
init seeds 0, 1, 2, arms cont (continual) and reinit (fresh network every task, same data).
Jobs are ordered capacity first, then by seed, so seed 0 of every setting finishes first.
"""
import json
import os

COMMON = {"dataset": "fashionmnist", "shuffle": True, "seed": [1993], "train_per_class": 500,
          "probe_per_class": 100, "split_seed": 0, "model_name": "replay_probe", "fixed_memory": True,
          "num_workers": 0, "torch_threads": 2, "eval_every": 10, "device": ["0"]}
MODELS = [("resnet32mnist", ["sgd"]), ("vqc_su4", ["sgd", "adam"]), ("vqc_free", ["sgd", "adam"]),
          ("mlp16", ["sgd", "adam"])]
OPTIM = {"sgd": {"optimizer": "sgd"}, "adam": {"optimizer": "adam", "adam_lr": 0.01, "adam_wd": 0.0}}
SHORT = {"resnet32mnist": "resnet", "vqc_su4": "vqc", "vqc_free": "free", "mlp16": "mlp"}


def main(root="exps/gap1", out="survey_gap1", data_root="./data"):
    os.makedirs(root, exist_ok=True)
    jobs = []

    def add(name, cfg, tasks):
        cfg = dict(COMMON, **cfg, prefix=name, out_dir="{}/{}".format(out, name), data_root=data_root)
        path = "{}/{}.json".format(root, name)
        with open(path, "w") as f:
            json.dump(cfg, f, indent=2)
        jobs.append({"name": name, "config": path, "out_dir": cfg["out_dir"], "tasks": tasks})

    for model, optims in MODELS:
        for opt in optims:
            add("cap_{}_{}".format(SHORT[model], opt),
                dict(convnet_type=model, init_cls=10, increment=10, memory_size=0, memory_per_class=0,
                     init_seed=0, **OPTIM[opt]), 1)
    for seed in (0, 1, 2):
        for model, optims in MODELS:
            for opt in optims:
                for mem in (0, 300):
                    for arm in ("cont", "reinit"):
                        add("gap1_{}_{}_m{}_s{}_{}".format(SHORT[model], opt, mem, seed, arm),
                            dict(convnet_type=model, init_cls=2, increment=2, memory_size=10 * mem,
                                 memory_per_class=mem, init_seed=seed, reinit_each_task=(arm == "reinit"),
                                 **OPTIM[opt]), 5)
    with open("{}/jobs.json".format(root), "w") as f:
        json.dump(jobs, f, indent=1)
    print(len(jobs), "jobs")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="./data")
    main(data_root=ap.parse_args().data_root)
