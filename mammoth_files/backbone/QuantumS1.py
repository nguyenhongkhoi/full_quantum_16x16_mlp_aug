"""S1 and the matching 16x16 CNN for Mammoth Rotated MNIST."""

from backbone import register_backbone
from backbone.QuantumCL import SmallCNN, WrappedBackbone, _check_classes
from qcnn.moe.model import MoEQCNN


class S1Backbone(WrappedBackbone):
    def aux_loss(self):
        return self.model.aux_loss(balance_weight=0.01)


@register_backbone("qcnn-s1")
def qcnn_s1(num_classes: int) -> S1Backbone:
    _check_classes(num_classes)
    return S1Backbone(MoEQCNN(
        num_classes=num_classes,
        front="qconv4x3",
        orders=("row", "column", "morton"),
        side_level=32,
        expert_head="samebasis",
        router="quantum",
        dropout=0.0,
    ))


@register_backbone("cnn-14-20")
def cnn_14_20(num_classes: int) -> WrappedBackbone:
    _check_classes(num_classes)
    return WrappedBackbone(SmallCNN((14, 20), num_classes))


@register_backbone("cnn-14-20-dropout04")
def cnn_14_20_dropout04(num_classes: int) -> WrappedBackbone:
    _check_classes(num_classes)
    return WrappedBackbone(SmallCNN((14, 20), num_classes, dropout=0.4))


@register_backbone("cnn-85k-dropout04")
def cnn_85k_dropout04(num_classes: int) -> WrappedBackbone:
    _check_classes(num_classes)
    return WrappedBackbone(SmallCNN((32, 64), num_classes, dropout=0.4))
