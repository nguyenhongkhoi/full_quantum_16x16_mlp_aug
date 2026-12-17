"""Domain-IL with identical Fashion-MNIST rotations across all runs."""
import os

import numpy as np
import torch
from torchvision import transforms
from torchvision.datasets import FashionMNIST
from torchvision.transforms.functional import rotate

from datasets import rot_mnist
from datasets.utils.continual_dataset import fix_class_names_order, store_masked_loaders


def limit_batches(loader, per_class, seed):
    # Keep Mammoth's train/validation split and its dataset wrappers intact.
    labels = torch.as_tensor(loader.dataset.targets)
    rng = torch.Generator().manual_seed(seed)
    selected = []
    for label in range(10):
        ids = torch.where(labels == label)[0]
        assert len(ids) >= per_class
        selected.append(ids[torch.randperm(len(ids), generator=rng)[:per_class]])
    indexes = torch.cat(selected)
    order = torch.randperm(len(indexes), generator=rng)
    loader.batch_sampler.sampler = indexes[order].tolist()
    print(f"[FAST] samples={len(indexes)} batches={len(loader)}", flush=True)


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
        if os.environ.get("FASHION_FAST") == "1":
            limit_batches(loaders[0], 500, self.args.seed)
            limit_batches(loaders[1], 100, self.args.seed)
        return loaders

    def get_class_names(self):
        return fix_class_names_order(list(FashionMNIST.classes), self.args)
