import numpy as np
from torchvision import datasets, transforms
from utils.toolkit import split_images_labels


class iData(object):
    train_trsf = []
    test_trsf = []
    common_trsf = []
    class_order = None


class iCIFAR10(iData):
    use_path = False
    train_trsf = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=63 / 255),
        transforms.ToTensor(),
    ]
    test_trsf = [transforms.ToTensor()]
    common_trsf = [
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010)
        ),
    ]

    class_order = np.arange(10).tolist()

    def download_data(self):
        train_dataset = datasets.cifar.CIFAR10("./data", train=True, download=True)
        test_dataset = datasets.cifar.CIFAR10("./data", train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )


class iCIFAR100(iData):
    use_path = False
    train_trsf = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=63 / 255),
        transforms.ToTensor()
    ]
    test_trsf = [transforms.ToTensor()]
    common_trsf = [
        transforms.Normalize(
            mean=(0.5071, 0.4867, 0.4408), std=(0.2675, 0.2565, 0.2761)
        ),
    ]

    class_order = np.arange(100).tolist()

    def download_data(self):
        train_dataset = datasets.cifar.CIFAR100("./data", train=True, download=True)
        test_dataset = datasets.cifar.CIFAR100("./data", train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )


class iImageNet1000(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=63 / 255),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    class_order = np.arange(1000).tolist()

    def download_data(self):
        assert 0, "You should specify the folder of your dataset"
        train_dir = "[DATA-PATH]/train/"
        test_dir = "[DATA-PATH]/val/"

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)


class iImageNet100(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    class_order = np.arange(1000).tolist()

    def download_data(self):
        #assert 0, "You should specify the folder of your dataset"
        #train_dir = "[DATA-PATH]/train/" #/[$YOUR_PATH]/.cache/kagglehub/datasets/ambityga/imagenet100/versions/8/train
        #test_dir = "[DATA-PATH]/val/" #/[$YOUR_PATH]/.cache/kagglehub/datasets/ambityga/imagenet100/versions/8/test
        train_dir = "[$YOUR_PATH]/.cache/kagglehub/datasets/ambityga/imagenet100/train/" 
        test_dir = "[$YOUR_PATH]/.cache/kagglehub/datasets/ambityga/imagenet100/test/" 


        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)
        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)


# ---------------------------------------------------------------------------
# MNIST / Fashion-MNIST (added for the parameter survey). Settings come from the
# JSON config through trainer.py: data_root, train_per_class, probe_per_class, split_seed.
CONFIG = {"data_root": "./data", "train_per_class": None, "probe_per_class": 100, "split_seed": 0}
PROBE = {}


def _grey_split(targets, per_class, probe_per_class, seed):
    """Fixed subset of per_class training images per class, plus a disjoint probe set."""
    rng = np.random.RandomState(seed)
    train_idx, probe_idx = [], []
    for c in np.unique(targets):
        idx = rng.permutation(np.where(targets == c)[0])
        n = len(idx) if per_class is None else per_class
        assert n + probe_per_class <= len(idx), "not enough images in class {}".format(c)
        train_idx.append(np.sort(idx[:n]))
        probe_idx.append(np.sort(idx[n:n + probe_per_class]))
    return np.concatenate(train_idx), np.concatenate(probe_idx)


class _iGrey(iData):
    use_path = False
    source = None
    mean, std = 0.5, 0.5
    flip = False

    def __init__(self):
        pad = [transforms.Pad(2)]  # 28x28 -> 32x32, the size resnet32 expects
        aug = [transforms.RandomCrop(32, padding=4)]
        if self.flip:
            aug.append(transforms.RandomHorizontalFlip())
        self.train_trsf = pad + aug + [transforms.ToTensor()]
        self.test_trsf = pad + [transforms.ToTensor()]
        self.common_trsf = [transforms.Normalize((self.mean,), (self.std,))]
        self.class_order = np.arange(10).tolist()

    def download_data(self):
        root = CONFIG["data_root"]
        train = self.source(root, train=True, download=False)
        test = self.source(root, train=False, download=False)
        x, y = train.data.numpy(), np.array(train.targets)
        keep, probe = _grey_split(y, CONFIG["train_per_class"], CONFIG["probe_per_class"], CONFIG["split_seed"])
        self.train_data, self.train_targets = x[keep], y[keep]
        self.test_data, self.test_targets = test.data.numpy(), np.array(test.targets)
        PROBE["data"], PROBE["targets"], PROBE["train_index"] = x[probe], y[probe], keep


class iFashionMNIST(_iGrey):
    source = datasets.FashionMNIST
    mean, std = 0.2860, 0.3530
    flip = True


class iMNIST(_iGrey):
    source = datasets.MNIST
    mean, std = 0.1307, 0.3081
