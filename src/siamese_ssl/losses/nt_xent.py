import torch
import torch.nn.functional as F
from torch import Tensor, nn

from siamese_ssl.loggers import logger


class NTXentLoss(nn.Module):
    """Normalized temperature-scaled cross-entropy loss for SimCLR.

    Both inputs contain projections of shape (batch_size, projection_dim). Matching rows must represent two augmented
    views of the same image. Projections are L2-normalized internally. The loss is averaged over both views, using the
    other images in the batch as negatives.

    By default, forward returns only the loss. Set return_details=True to also return logits and targets.
    """

    def __init__(self, temperature: float = 0.5) -> None:
        super().__init__()
        if temperature <= 0:
            msg = "Temperature must be positive."
            logger.error(msg)
            raise ValueError(msg)
        self.temperature = temperature

    def compute_logits_and_targets(self, z1: Tensor, z2: Tensor) -> tuple[Tensor, Tensor]:
        if z1.ndim != 2 or z1.shape != z2.shape:
            msg = "Both projections must have the same shape (batch_size, projection_dim)."
            logger.error(msg)
            raise ValueError(msg)

        batch_size = z1.shape[0]
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        z = torch.cat((z1, z2), dim=0)

        # similarities = F.cosine_similarity(
        #     z.unsqueeze(1),  # [2B, 1, D]
        #     z.unsqueeze(0),  # [1, 2B, D]
        #     dim=-1,
        #     eps=1e-12,
        # )  # [2B, 2B]
        # logits = similarities / self.temperature

        logits = (z @ z.T) / self.temperature
        # A view cannot be compared with itself; its other view remains a candidate.
        logits.fill_diagonal_(float("-inf"))

        # In [z1, z2], each positive pair is separated by batch_size rows.
        targets = (torch.arange(2 * batch_size, device=z.device) + batch_size) % (2 * batch_size)
        return logits, targets

    def forward(
        self, z1: Tensor, z2: Tensor, *, return_details: bool = False
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        logits, targets = self.compute_logits_and_targets(z1, z2)
        loss = F.cross_entropy(logits, targets)
        if return_details:
            return loss, logits, targets
        return loss
