from __future__ import annotations

from typing import Any, Self

import lightning as L
import torch
from torch import Tensor, nn
from torchmetrics.functional.classification import multiclass_accuracy

from siamese_ssl.config import OptimizerConfig, SchedulerConfig
from siamese_ssl.models import BaseModel, ResNetCIFAR


class SupervisedClassifierLightningModule(L.LightningModule):
    name: str

    def __init__(
        self,
        model: BaseModel,
        optimizer_config: OptimizerConfig | dict[str, Any],
        scheduler_config: SchedulerConfig | dict[str, Any],
    ) -> None:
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
        optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.optimizer_config.lr,
            weight_decay=self.optimizer_config.weight_decay,
            momentum=self.optimizer_config.momentum if self.optimizer_config.momentum is not None else 0.0,
        )
        config: dict[str, Any] = {"optimizer": optimizer}
        if not self.scheduler_config.enabled:
            return config

        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.trainer.estimated_stepping_batches,
            eta_min=0.0,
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


class SupervisedClassifierFineTuningLightningModule(SupervisedClassifierLightningModule):
    """Train a linear head on a frozen backbone or fine-tune the entire classifier.

    Linear probing keeps backbone parameters and BatchNorm statistics fixed. Only the backbone forward pass uses
    no_grad, so gradients still reach the classification head. Full fine-tuning can use a separate backbone LR.

    :param model: Classifier whose backbone already contains the pretrained encoder state.
    :param optimizer_config: SGD hyperparameters, with the effective learning rate already scaled if needed.
    :param scheduler_config: Settings controlling the cosine learning rate schedule.
    :param freeze_backbone: Whether to train only the linear classification head.
    :param backbone_lr: Backbone learning rate. None uses optimizer_config.lr. Ignored when the backbone is frozen.
    """

    model: ResNetCIFAR

    def __init__(
        self,
        model: ResNetCIFAR,
        optimizer_config: OptimizerConfig | dict[str, Any],
        scheduler_config: SchedulerConfig | dict[str, Any],
        freeze_backbone: bool = True,
        backbone_lr: float | None = None,
    ) -> None:
        super().__init__(model, optimizer_config, scheduler_config)
        self.freeze_backbone = freeze_backbone
        self.backbone_lr = backbone_lr
        self.model.backbone.requires_grad_(not self.freeze_backbone)
        self.train(self.training)
        self.save_hyperparameters({"freeze_backbone": self.freeze_backbone, "backbone_lr": self.backbone_lr})

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        if self.freeze_backbone:
            self.model.backbone.eval()
        return self

    def on_train_start(self) -> None:
        # Restore the backbone mode after model summary callbacks
        self.train()

    def forward(self, x: Tensor) -> Tensor:
        if self.freeze_backbone:
            with torch.no_grad():
                features = self.model.backbone(x)
        else:
            features = self.model.backbone(x)
        output = self.model.head(features)
        return output

    def configure_optimizers(self):
        if self.freeze_backbone or self.backbone_lr is None:
            parameters = self.model.head.parameters() if self.freeze_backbone else self.model.parameters()
            param_groups: list[dict[str, Any]] = [{"params": parameters}]
        else:
            param_groups = [
                {"params": self.model.backbone.parameters(), "lr": self.backbone_lr, "name": "backbone"},
                {"params": self.model.head.parameters(), "name": "head"},
            ]
        optimizer = torch.optim.SGD(
            param_groups,
            lr=self.optimizer_config.lr,
            weight_decay=self.optimizer_config.weight_decay,
            momentum=self.optimizer_config.momentum if self.optimizer_config.momentum is not None else 0.0,
        )
        config: dict[str, Any] = {"optimizer": optimizer}
        if not self.scheduler_config.enabled:
            return config

        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.trainer.estimated_stepping_batches,
            eta_min=0.0,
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
