from __future__ import annotations

from typing import TYPE_CHECKING, Any

import lightning as L
import torch
from torch import Tensor
from torchmetrics.functional.classification import multiclass_accuracy

from siamese_ssl.losses import NTXentLoss
from siamese_ssl.models import SimCLR
from siamese_ssl.modules.types import OptimizerType

if TYPE_CHECKING:
    from siamese_ssl.config import (
        OptimizerConfig,
        SchedulerConfig,
    )


class SimCLRLightningModule(L.LightningModule):
    name: str

    def __init__(
        self,
        model: SimCLR,
        optimizer_config: OptimizerConfig | dict[str, Any],
        scheduler_config: SchedulerConfig | dict[str, Any],
    ) -> None:
        from siamese_ssl.config import (
            OptimizerConfig,
            SchedulerConfig,
        )

        super().__init__()
        self.model = model
        self.optimizer_config = OptimizerConfig.model_validate(optimizer_config)
        self.scheduler_config = SchedulerConfig.model_validate(scheduler_config)

        self.loss_fn = NTXentLoss()

        self.save_hyperparameters(
            {
                "optimizer_config": self.optimizer_config.model_dump(mode="json"),
                "scheduler_config": self.scheduler_config.model_dump(mode="json"),
                "loss_temperature": self.loss_fn.temperature,
            }
        )

    @property
    def name(self) -> str:
        return self.__class__.__name__

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        h, z = self.model(x)
        return h, z

    def configure_optimizers(self):
        optimizer_cls = {OptimizerType.ADAMW: torch.optim.AdamW, OptimizerType.ADAM: torch.optim.Adam}[
            self.optimizer_config.name
        ]
        optimizer = optimizer_cls(self.parameters(), **self.optimizer_config.model_dump(exclude={"name"}))
        if not self.scheduler_config.enabled:
            return optimizer

        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.optimizer_config.lr,
            total_steps=self.trainer.estimated_stepping_batches,
            pct_start=0.02,
            anneal_strategy="cos",
            cycle_momentum=False,
            final_div_factor=2,
        )

        config = {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": lr_scheduler,
                "interval": "step",
            },
        }
        return config

    def _common_step(self, batch, mode="train") -> dict[str, Tensor]:
        (view1, view2), labels = batch
        h1, z1 = self.forward(view1)
        h2, z2 = self.forward(view2)
        loss, logits, targets = self.loss_fn(z1, z2, return_details=True)

        contrastive_acc = multiclass_accuracy(
            logits.detach(),
            targets,
            num_classes=logits.shape[1],
            average="micro",
        )

        self.log(f"{mode}_loss", loss, prog_bar=True, on_epoch=True)
        self.log(f"{mode}_contrastive_acc", contrastive_acc, prog_bar=True, on_epoch=True)
        output = {"loss": loss}
        if mode == "train":
            output.update(
                {
                    "features": torch.cat((h1.detach(), h2.detach()), dim=0),
                    "labels": labels.repeat(2),
                }
            )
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
