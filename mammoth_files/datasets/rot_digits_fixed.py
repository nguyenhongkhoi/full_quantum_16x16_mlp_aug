"""Domain-IL with identical MNIST rotations across all runs."""
import os

import numpy as np
from torchvision import transforms
from torchvision.datasets import MNIST
from torchvision.transforms.functional import rotate

from datasets import rot_mnist
from datasets.utils.continual_dataset import fix_class_names_order, store_masked_loaders


class ReplayDigits(MNIST):
    @property
    def raw_folder(self):
        return os.path.join(self.root, "MNIST", "raw")

    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        return image, label, image


class RotatedDigitsFixed(rot_mnist.RotatedMNIST):
    NAME = "rot-digits-fixed"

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
        train = ReplayDigits(root, train=True, transform=transform)
        valid = MNIST(root, train=False, transform=transform)
        return store_masked_loaders(train, valid, self)

    def get_class_names(self):
        return fix_class_names_order(list(MNIST.classes), self.args)
