"""SmallCNN parameter and gradient checks."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from models import EXPECTED, PRESETS, build_model


def test_counts():
    print("[-] Parameter counts")
    for name, (a, b) in PRESETS.items():
        counts = build_model({"preset": name}).count_parameters()
        formula = 12 * a + 9 * a * b + 16 * b * b + 14 * b + 10
        print(f"    {name:7s} widths ({a:2d}, {b:2d}): {counts}")
        assert counts["total"] == EXPECTED[name] == formula, (name, counts, formula)
    counts = build_model({"widths": [16, 28]}).count_parameters()
    assert counts["total"] == 17170, counts
    counts = build_model({"preset": "cnn5k", "hidden": 32}).count_parameters()
    assert counts["total"] == 1296 + 256 * 32 + 32 + 32 * 10 + 10, counts
    print("    [PASS] cnn1k 934 ... cnn5k 5,578, cnn17k 17,170, cnn19k 19,060, cnn85k 85,258")


def test_forward_backward():
    print("[-] Forward and backward")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name in ("cnn14x20", "cnn1k", "cnn17k", "cnn85k"):
        model = build_model({"preset": name}).to(device).train()
        images = torch.rand(4, 1, 28, 28, device=device)
        logits = model(images)
        assert logits.shape == (4, 10), logits.shape
        F.cross_entropy(logits, torch.tensor([1, 3, 5, 7], device=device)).backward()
        assert all(p.grad is not None for p in model.parameters()), name


if __name__ == "__main__":
    test_counts()
    test_forward_backward()
    print("SmallCNN checks passed")
