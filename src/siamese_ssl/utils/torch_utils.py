import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from siamese_ssl.loggers import logger


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch with the experiment seed."""
    logger.info(f"Setting seed to {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_ssl_encoder_weights(backbone: nn.Module, checkpoint_path: str | Path) -> None:
    """Load online encoder parameters and buffers from an SSL Lightning checkpoint.

    Only entries with the ``model.encoder.`` prefix are loaded. The destination backbone must match the encoder
    architecture. Classification heads, SSL heads, target networks and optimizer states are not restored.

    :param backbone: Backbone into which to load the encoder state.
    :param checkpoint_path: Path to the SSL checkpoint.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    prefix = "model.encoder."
    encoder_state = {
        key.removeprefix(prefix): value for key, value in checkpoint["state_dict"].items() if key.startswith(prefix)
    }
    backbone.load_state_dict(encoder_state, strict=True)
    logger.info(f"Loaded SSL encoder weights from '{checkpoint_path}'")
