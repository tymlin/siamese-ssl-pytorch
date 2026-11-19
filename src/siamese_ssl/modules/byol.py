from __future__ import annotations

import math
from typing import Any

import lightning as L
import torch
from torch import Tensor

from siamese_ssl.config import OptimizerConfig, SchedulerConfig
from siamese_ssl.loggers import logger
from siamese_ssl.losses import BYOLLoss
from siamese_ssl.models import BYOL


class BYOLLightningModule(L.LightningModule):
    name: str

    def __init__(
        self,
        model: BYOL,
        optimizer_config: OptimizerConfig | dict[str, Any],
        scheduler_config: SchedulerConfig | dict[str, Any],
    ) -> None:
        super().__init__()
        self.model = model
        self.optimizer_config = OptimizerConfig.model_validate(optimizer_config)
        self.scheduler_config = SchedulerConfig.model_validate(scheduler_config)

        self.loss_fn = BYOLLoss()

        self.save_hyperparameters(
            {
                "optimizer_config": self.optimizer_config.model_dump(mode="json"),
                "scheduler_config": self.scheduler_config.model_dump(mode="json"),
            }
        )

        self.base_momentum: float = 0.99

    @property
    def name(self) -> str:
        return self.__class__.__name__

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        y, z, p = self.model(x)
        return y, z, p

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.optimizer_config.lr,
            weight_decay=self.optimizer_config.weight_decay,
        )
        config: dict[str, Any] = {"optimizer": optimizer}
        if not self.scheduler_config.enabled:
            return config

        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.optimizer_config.lr,
            total_steps=self.trainer.estimated_stepping_batches,
            pct_start=0.02,
            anneal_strategy="cos",
            cycle_momentum=False,
            final_div_factor=2,
        )

        config.update(
            {
                "lr_scheduler": {
                    "scheduler": lr_scheduler,
                    "interval": "step",
                },
            }
        )
        return config

    def _common_step(self, batch, mode="train") -> dict[str, Tensor]:
        (view1, view2), labels = batch
        y1, _, p1 = self.forward(view1)
        z1 = self.model.forward_target(view1)
        y2, _, p2 = self.forward(view2)
        z2 = self.model.forward_target(view2)
        loss = self.loss_fn(p1, p2, z1, z2)

        output = {"loss": loss}
        if mode == "train":
            output.update(
                {
                    "features": torch.cat((y1.detach(), y2.detach()), dim=0),
                    "labels": labels.repeat(2),
                }
            )

        self.log(f"{mode}_loss", loss, prog_bar=True, on_epoch=True)

        return output

    def training_step(self, batch, batch_idx) -> dict[str, Tensor]:
        output = self._common_step(batch, mode="train")
        return output

    def validation_step(self, batch, batch_idx) -> dict[str, Tensor]:
        output = self._common_step(batch, mode="val")
        return output

    def test_step(self, batch, batch_idx) -> dict[str, Tensor]:
        output = self._common_step(batch, mode="test")
        return output

    def get_ema_momentum(self, base_momentum: float, max_momentum: float = 1.0) -> float:
        step = self.global_step
        total_steps = self.trainer.estimated_stepping_batches

        momentum = max_momentum - (max_momentum - base_momentum) * (1 + math.cos(math.pi * step / total_steps)) / 2
        return momentum

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None) -> None:
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)

        # update target networks after optimizer step
        momentum = self.get_ema_momentum(base_momentum=self.base_momentum)
        self.model.update_target(momentum)

    def on_fit_start(self) -> None:
        # Initial EMA momentum presets based on the original BYOL ImageNet experiments
        # https://github.com/google-deepmind/deepmind-research/blob/master/byol/configs/byol.py#L19
        epochs = self.trainer.max_epochs

        if epochs <= 40:
            self.base_momentum = 0.97
        elif epochs <= 300:
            self.base_momentum = 0.99
        else:
            self.base_momentum = 0.996
