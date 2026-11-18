from typing import Literal

import torch.nn.functional as F
from torch import Tensor, nn

from siamese_ssl.loggers import logger


class BYOLLoss(nn.Module):
    """Symmetric BYOL loss between online predictions and target projections.

    The per-sample loss is:

        L = (2 - 2 * cos(p0, z1)) + (2 - 2 * cos(p1, z0))

    Here, p0 and p1 are online predictions, and z0 and z1 are target projections from the corresponding views.
    Both directions are summed for each sample before applying the reduction.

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

    def forward(self, p0: Tensor, p1: Tensor, z0: Tensor, z1: Tensor) -> Tensor:
        loss_01 = 2 - 2 * F.cosine_similarity(p0, z1, self.dim, self.eps)
        loss_10 = 2 - 2 * F.cosine_similarity(p1, z0, self.dim, self.eps)
        loss = loss_01 + loss_10

        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()

        return loss
