"""Compute BYOL loss for online predictions and target projections from two views."""

import torch

from siamese_ssl.loggers import logger
from siamese_ssl.losses.byol import BYOLLoss
from siamese_ssl.utils.torch_utils import seed_everything

SEED: int = 42
BATCH_SIZE: int = 32
PROJECTION_DIM: int = 256
DTYPE: torch.dtype = torch.float32

if __name__ == "__main__":
    seed_everything(SEED)
    p0 = torch.randn(BATCH_SIZE, PROJECTION_DIM, dtype=DTYPE)
    p1 = torch.randn(BATCH_SIZE, PROJECTION_DIM, dtype=DTYPE)
    z0 = torch.randn(BATCH_SIZE, PROJECTION_DIM, dtype=DTYPE)
    z1 = torch.randn(BATCH_SIZE, PROJECTION_DIM, dtype=DTYPE)

    loss_fn = BYOLLoss()
    loss = loss_fn(p0, p1, z0, z1)

    logger.info(f"Batch size: {BATCH_SIZE}, projection dim: {PROJECTION_DIM}, dtype: {DTYPE}")
    logger.info(f"BYOL loss: {loss.item():.10f}")
