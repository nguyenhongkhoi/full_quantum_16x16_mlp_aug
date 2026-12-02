"""Mammoth Experience Replay with the S1 router balancing loss."""

from models import er


class ErS1(er.Er):
    NAME = "er-s1"

    def __init__(self, backbone, loss, args, transform, dataset=None):
        auxiliary_loss = getattr(backbone, "aux_loss", None)
        if auxiliary_loss is None:
            objective = loss
        else:
            def objective(outputs, labels):
                return loss(outputs, labels) + auxiliary_loss()

        super().__init__(backbone, objective, args, transform, dataset)
