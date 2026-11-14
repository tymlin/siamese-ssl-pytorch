"""Compare NT-Xent values and gradients with Lightly (requires the lightly package)."""

import torch
from lightly.loss import NTXentLoss as LightlyNTXentLoss

from siamese_ssl.loggers import logger
from siamese_ssl.losses import NTXentLoss
from siamese_ssl.utils.torch_utils import seed_everything

SEED: int = 42
BATCH_SIZE: int = 32
PROJECTION_DIM: int = 128
TEMPERATURE: float = 0.5
DTYPE: torch.dtype = torch.float32
ATOL: float = 1e-6
RTOL: float = 1e-6

if __name__ == "__main__":
    seed_everything(SEED)
    z1 = torch.randn(BATCH_SIZE, PROJECTION_DIM, dtype=DTYPE, requires_grad=True)
    z2 = torch.randn(BATCH_SIZE, PROJECTION_DIM, dtype=DTYPE, requires_grad=True)

    loss_fn = NTXentLoss(temperature=TEMPERATURE)
    reference_loss_fn = LightlyNTXentLoss(temperature=TEMPERATURE, memory_bank_size=0, gather_distributed=False)
    loss = loss_fn(z1, z2)
    reference_loss = reference_loss_fn(z1, z2)
    gradients = torch.autograd.grad(loss, (z1, z2))
    reference_gradients = torch.autograd.grad(reference_loss, (z1, z2))

    logger.info(
        f"Batch size: {BATCH_SIZE}, projection dim: {PROJECTION_DIM}, temperature: {TEMPERATURE}, dtype: {DTYPE}"
    )
    logger.info(f"Our loss: {loss.item():.10f}; Lightly loss: {reference_loss.item():.10f}")
    logger.info(f"Loss absolute difference: {(loss - reference_loss).abs().item():.3e}")
    logger.info(
        f"Losses match (atol={ATOL}, rtol={RTOL}): {torch.allclose(loss, reference_loss, atol=ATOL, rtol=RTOL)}"
    )

    for name, gradient, reference_gradient in zip(("z1", "z2"), gradients, reference_gradients, strict=True):
        max_difference = (gradient - reference_gradient).abs().max().item()
        matches = torch.allclose(gradient, reference_gradient, atol=ATOL, rtol=RTOL)
        logger.info(f"{name} gradients match: {matches}; max absolute difference: {max_difference:.3e}")
