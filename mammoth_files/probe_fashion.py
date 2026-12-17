"""Check the CUDA environment, model registration and local Fashion files."""
from argparse import Namespace
import os

import torch
from torchvision.datasets import FashionMNIST

from backbone import get_backbone
from datasets.rot_fashion import ReplayFashion
from datasets import get_dataset_class
from models import get_model_class

assert torch.cuda.is_available()
matrix = torch.ones(2, 2, device="cuda")
assert (matrix @ matrix)[0, 0].item() == 2
assert get_dataset_class(Namespace(dataset="rot-fashion")).N_TASKS == 20
assert get_model_class(Namespace(model="er-project")).NAME == "er-project"
for name, expected in [("qcnn-s1", 9389), ("qcnn-fusion20", 3030)]:
    model = get_backbone(Namespace(backbone=name, num_classes=10))
    counts = model.model.count_parameters()
    print(name, counts)
    assert counts["total_free"] == expected
root = os.environ["FASHION_ROOT"]
FashionMNIST.mirrors = ["https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"] + list(FashionMNIST.mirrors)
FashionMNIST(root, download=True)
assert len(ReplayFashion(root)) == 60000
