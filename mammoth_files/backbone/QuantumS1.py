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



@register_backbone("qcnn-fusion20")
def qcnn_fusion20(num_classes: int) -> WrappedBackbone:
    _check_classes(num_classes)
    return WrappedBackbone(MoEQCNN(
        num_classes=num_classes, front="qconv4x3", side_level=32,
        orders=("row", "column", "morton"), dropout=0.0,
        share_tree=True, share_gates=True, router="none",
        expert_head="tensor-fusion", head_activation="gelu", head_rank=20, hidden=20,
    ))
