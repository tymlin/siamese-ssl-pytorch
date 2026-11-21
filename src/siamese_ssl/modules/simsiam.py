from __future__ import annotations

import math
from typing import Any

import lightning as L
import torch
from lightly.loss import NegativeCosineSimilarity
from lightly.utils.benchmarking import OnlineLinearClassifier, knn_predict
from lightly.utils.benchmarking.topk import mean_topk_accuracy
from torch import Tensor
from torch.nn import functional as F

from siamese_ssl.config import OptimizerConfig, SchedulerConfig
from siamese_ssl.loggers import logger
from siamese_ssl.losses import SimSiamLoss
from siamese_ssl.models import SimSiam


class SimSiamLightningModule(L.LightningModule):
    name: str

    def __init__(
        self,
        model: SimSiam,
        optimizer_config: OptimizerConfig | dict[str, Any],
        scheduler_config: SchedulerConfig | dict[str, Any],
    ) -> None:
        super().__init__()
        self.model = model
        self.optimizer_config = OptimizerConfig.model_validate(optimizer_config)
        self.scheduler_config = SchedulerConfig.model_validate(scheduler_config)

        self.loss_fn = SimSiamLoss()

        self.save_hyperparameters(
            {
                "optimizer_config": self.optimizer_config.model_dump(mode="json"),
                "scheduler_config": self.scheduler_config.model_dump(mode="json"),
            }
        )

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
        y1, z1, p1 = self.forward(view1)
        y2, z2, p2 = self.forward(view2)
        loss = self.loss_fn(p1, p2, z1.detach(), z2.detach())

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
