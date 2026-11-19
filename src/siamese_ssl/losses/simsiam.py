from typing import Literal

import torch.nn.functional as F
from torch import Tensor, nn

from siamese_ssl.loggers import logger


class SimSiamLoss(nn.Module):
    """Symmetric SimSiam loss between predictions and projections from two views.

    The per-sample loss is:

        L = -0.5 * (cos(p1, z2) + cos(p2, z1))

    Here, p1 and p2 are predictions, and z1 and z2 are projections from the corresponding views.
    Both directions are averaged for each sample before applying the reduction.
    The caller must apply stop-gradient to z1 and z2 before passing them to this loss.

    For inputs of shape (batch_size, projection_dim) and dim=1, reduction="none" returns shape (batch_size,).
    The default reduction="mean" averages these per-sample losses; reduction="sum" sums them. Both return a scalar.
    """

    def __init__(self, dim: int = 1, eps: float = 1e-8, reduction: Literal["mean", "sum", "none"] = "mean") -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.reduction = reduction

        if self.reduction not in ["mean", "sum", "none"]:
            msg = (
                f"Invalid Value for arg `reduction`: '{self.reduction}\n. "
                f"Supported reduction modes: `mean`, `sum`, `none`"
            )
            logger.error(msg)
            raise ValueError(msg)

    def forward(self, p1: Tensor, p2: Tensor, z1: Tensor, z2: Tensor) -> Tensor:
        loss_12 = F.cosine_similarity(p1, z2, self.dim, self.eps)
        loss_21 = F.cosine_similarity(p2, z1, self.dim, self.eps)

        loss = -0.5 * (loss_12 + loss_21)

        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()

        return loss
