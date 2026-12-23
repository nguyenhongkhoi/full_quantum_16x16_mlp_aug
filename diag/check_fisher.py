"""Checks ReplayProbe._fisher against the closed form for the linear head:
grad of log p(y|x) w.r.t. (W, b) is (e_y - p) (h, 1)^T, so its squared norm is |e_y - p|^2 (|h|^2 + 1).
Also: weights, .grad, train mode and the random stream must be unchanged by the measurement."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.replay_probe import ReplayProbe  # noqa: E402
from utils import data as data_module  # noqa: E402
from utils.data_manager import DummyDataset  # noqa: E402
from utils.inc_net import IncrementalNet  # noqa: E402

rng = np.random.RandomState(0)
data_module.PROBE["data"] = rng.randint(0, 256, (400, 28, 28), dtype=np.uint8)
data_module.PROBE["targets"] = np.repeat(np.arange(4), 100)
idata = data_module.iFashionMNIST()
dm = SimpleNamespace(_class_order=[2, 0, 3, 1], _test_trsf=idata.test_trsf, _common_trsf=idata.common_trsf)
for name in ("mlp16", "vqc_su4", "vqc_free", "resnet32mnist"):
    torch.manual_seed(0)
    args = {"convnet_type": name, "init_cls": 2, "split_seed": 0, "dataset": "fashionmnist"}
    net = IncrementalNet(args, False)
    net.update_fc(4)
    net.train()
    me = SimpleNamespace(args=args, _dm=dm, _network=net, _known_classes=2, _total_classes=4, _cur_task=1,
                         _device=torch.device("cpu"))
    me._fisher_sets = lambda: ReplayProbe._fisher_sets(me)
    me._fisher_rows = lambda tag: ReplayProbe._fisher_rows(me, tag)
    before, state = [p.detach().clone() for p in net.parameters()], torch.get_rng_state()
    rows = ReplayProbe._fisher(me, "before")
    assert torch.equal(state, torch.get_rng_state()), "random stream moved"
    assert all(torch.equal(a, b) for a, b in zip(before, net.parameters())) and net.training
    assert all(p.grad is None for p in net.parameters())
    sets, labels = me._fisher_sets()
    trsf = transforms.Compose([*dm._test_trsf, *dm._common_trsf])
    net.eval()
    for row in rows:
        idx = sets[row["probe"]]
        ds = DummyDataset(data_module.PROBE["data"][idx], labels[idx], trsf, False)
        with torch.no_grad():
            out = net(torch.stack([ds[i][1] for i in range(len(ds))]))
            err = torch.eye(4)[labels[idx]] - out["logits"].softmax(1)
            exact = float(((err ** 2).sum(1) * ((out["features"] ** 2).sum(1) + 1)).mean())
        assert row["n"] == 64
        assert abs(exact - row["fisher_tr_head"]) < 1e-3 * exact, (name, exact, row)
        assert abs(row["fisher_tr_all"] - row["fisher_tr_head"] - row["fisher_tr_backbone"]) < 1e-4 * row["fisher_tr_all"]
        assert row["fisher_tr_backbone"] > 0
        print(name, row["probe"], "head", row["fisher_tr_head"], "closed form", exact, "backbone", row["fisher_tr_backbone"])
print("FISHER_CHECKS_PASS")
