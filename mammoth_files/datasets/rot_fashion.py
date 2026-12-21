"""Domain-IL with identical Fashion-MNIST rotations across all runs."""
import os

import numpy as np
from torchvision import transforms
from torchvision.datasets import FashionMNIST
from torchvision.transforms.functional import rotate

from datasets import rot_mnist
from datasets.utils.continual_dataset import fix_class_names_order, store_masked_loaders


class ReplayFashion(FashionMNIST):
    @property
    def raw_folder(self):
        return os.path.join(self.root, "FashionMNIST", "raw")

    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        return image, label, image


class RotatedFashion(rot_mnist.RotatedMNIST):
    NAME = "rot-fashion"

    def get_data_loaders(self):
        task = len(self.test_loaders)
        angles = np.random.RandomState(self.args.seed).uniform(0, 180, self.N_TASKS)
        angle = float(angles[task])
        print(f"[ROTATION] {angle:.8f}", flush=True)
        transform = transforms.Compose([
            transforms.Lambda(lambda image: rotate(image, angle)),
            transforms.ToTensor(),
        ])
        root = os.environ["FASHION_ROOT"]
        train = ReplayFashion(root, train=True, transform=transform)
        valid = FashionMNIST(root, train=False, transform=transform)
        loaders = store_masked_loaders(train, valid, self)
        if os.getenv("S1_TRACE"):
            data = loaders[0].dataset
            assert self.args.validation == 10 and len(data) == 54000
            if os.environ["S1_TRACE"] == "15000":
                rng = np.random.RandomState(self.args.seed)
                # Same plan each time. Only the task slice changes.
                plan = np.stack([
                    rng.choice(np.flatnonzero(np.asarray(data.targets) == c), 1500, replace=False)
                    for c in range(10)]).reshape(10, 20, 75).transpose(1, 0, 2).reshape(20, 750)
                ids = np.asarray(data.indexes)[plan]
                assert np.unique(ids).size == 15000
                assert not np.intersect1d(ids, loaders[1].dataset.indexes).size
                if os.getenv("S1_CONTRIB"):
                    ids = ids[:int(os.environ["S1_CONTRIB"])]
                    val = loaders[1].dataset
                    sel = np.concatenate([np.flatnonzero(np.asarray(val.targets) == c)[:10]
                                          for c in range(10)])
                    for key in ("data", "targets", "indexes"):
                        setattr(val, key, getattr(val, key)[sel])
                    assert len(val) == 100
                path = "logs/train_ids.csv"
                if os.path.exists(path):
                    assert np.array_equal(np.loadtxt(path, dtype=int, delimiter=","), ids)
                else:
                    np.savetxt(path, ids, fmt="%d", delimiter=",")
                idx = plan[task]
                for key in ("data", "targets", "indexes"):
                    setattr(data, key, getattr(data, key)[idx])
                assert len(data) == 750 and len(loaders[0]) == 24
                assert not loaders[0].drop_last
            print(f"[SUBSET] n={len(data)} batches={len(loaders[0])} val={len(loaders[1].dataset)}", flush=True)
        return loaders

    def get_class_names(self):
        return fix_class_names_order(list(FashionMNIST.classes), self.args)
