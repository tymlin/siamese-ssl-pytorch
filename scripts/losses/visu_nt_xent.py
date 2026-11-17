"""Visualize NT-Xent targets and logits."""

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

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

    # z1 = torch.randn(BATCH_SIZE, PROJECTION_DIM, dtype=DTYPE, requires_grad=True)
    # z2 = torch.randn(BATCH_SIZE, PROJECTION_DIM, dtype=DTYPE, requires_grad=True)

    base = torch.randn(BATCH_SIZE, PROJECTION_DIM, dtype=DTYPE)
    noise_std = 0.5
    z1 = base + noise_std * torch.randn_like(base)
    z2 = base + noise_std * torch.randn_like(base)

    loss_fn = NTXentLoss(temperature=TEMPERATURE)
    loss, logits, targets = loss_fn(z1, z2, return_details=True)

    logger.info(f"Shape logits: {logits.shape}, shape targets: {targets.shape}")

    num_views = logits.shape[0]
    diagonal_mask = np.eye(num_views, dtype=bool)
    targets_ohe = F.one_hot(targets, num_classes=num_views).detach().cpu().numpy()
    targets_plot = np.ma.array(targets_ohe, mask=diagonal_mask)
    logits_plot = np.ma.masked_invalid(logits.detach().cpu().numpy())

    negative_color = "#c23b3b"
    positive_color = "#2a9d50"
    ignored_color = "lightgray"
    targets_cmap = ListedColormap([negative_color, positive_color]).with_extremes(bad=ignored_color)
    logits_cmap = plt.get_cmap("coolwarm").with_extremes(bad=ignored_color)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharex=True, sharey=True, layout="constrained")
    fig.suptitle(f"NT-Xent | batch size={BATCH_SIZE} | temperature={TEMPERATURE} | loss={loss.item():.4f}")

    axes[0].imshow(targets_plot, cmap=targets_cmap, vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_title("Targets")
    axes[0].legend(
        handles=[
            Patch(facecolor=positive_color, label="Positive pair"),
            Patch(facecolor=negative_color, label="Negative pair"),
            Patch(facecolor=ignored_color, label="Self-pair (ignored)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=3,
        frameon=False,
    )

    logits_image = axes[1].imshow(
        logits_plot,
        cmap=logits_cmap,
        vmin=-1 / TEMPERATURE,
        vmax=1 / TEMPERATURE,
        interpolation="nearest",
    )
    axes[1].set_title("Logits")
    fig.colorbar(logits_image, ax=axes[1], label="Cosine similarity / temperature", shrink=0.85)

    view_centers = [(BATCH_SIZE - 1) / 2, BATCH_SIZE + (BATCH_SIZE - 1) / 2]
    for ax in axes:
        ax.axhline(BATCH_SIZE - 0.5, color="black", linewidth=0.8)
        ax.axvline(BATCH_SIZE - 0.5, color="black", linewidth=0.8)
        ax.set_xticks(view_centers, labels=["z1", "z2"])
        ax.set_yticks(view_centers, labels=["z1", "z2"])
        ax.set_xlabel("Candidate view (column)")
        ax.set_ylabel("Anchor view (row)")
        ax.tick_params(labelleft=True)

    plt.show()
    plt.close(fig)
