from __future__ import annotations

from typing import TYPE_CHECKING, Any

import lightning as L
import torch
from torch import Tensor, nn
from torchmetrics.functional.classification import multiclass_accuracy

from siamese_ssl.models import BaseModel
from siamese_ssl.modules.types import OptimizerType

if TYPE_CHECKING:
    from siamese_ssl.config import (
        OptimizerConfig,
        SchedulerConfig,
    )


class SupervisedClassifierLightningModule(L.LightningModule):
    name: str

    def __init__(
        self,
        model: BaseModel,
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

        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=0.0)

        self.save_hyperparameters(
            {
                "optimizer_config": self.optimizer_config.model_dump(mode="json"),
                "scheduler_config": self.scheduler_config.model_dump(mode="json"),
            }
        )

    @property
    def name(self) -> str:
        return self.__class__.__name__

    def forward(self, x: Tensor) -> Tensor:
        output = self.model(x)
        return output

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
            pct_start=0.05,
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
        imgs, labels = batch
        preds = self.forward(imgs)
        loss = self.loss_fn(preds, labels)

        metric_labels = labels.argmax(dim=1) if labels.ndim == 2 else labels

        accuracy = multiclass_accuracy(
            preds,
            metric_labels,
            num_classes=self.model.num_classes,
            average="micro",
        )

        self.log(f"{mode}_loss", loss, prog_bar=True, on_epoch=True)
        self.log(f"{mode}_acc", accuracy, prog_bar=True, on_epoch=True)
        output = {
            "loss": loss,
            "accuracy": accuracy,
        }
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
