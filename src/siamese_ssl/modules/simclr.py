from __future__ import annotations

from typing import Any

import lightning as L
import torch
from lightly.loss import NTXentLoss as NTXentLossLightly
from lightly.utils.benchmarking import OnlineLinearClassifier, knn_predict
from lightly.utils.benchmarking.topk import mean_topk_accuracy
from torch import Tensor
from torch.nn import functional as F
from torchmetrics.functional.classification import multiclass_accuracy

from siamese_ssl.config import KNNConfig, OnlineEvaluatorConfig, OptimizerConfig, SchedulerConfig
from siamese_ssl.loggers import logger
from siamese_ssl.losses import NTXentLoss
from siamese_ssl.models import SimCLR


class SimCLRLightningModule(L.LightningModule):
    name: str

    def __init__(
        self,
        model: SimCLR,
        optimizer_config: OptimizerConfig | dict[str, Any],
        scheduler_config: SchedulerConfig | dict[str, Any],
    ) -> None:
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
        h1, z1 = self.forward(view1)
        h2, z2 = self.forward(view2)
        loss, logits, targets = self.loss_fn(z1, z2, return_details=True)

        contrastive_acc = multiclass_accuracy(
            logits.detach(),
            targets,
            num_classes=logits.shape[1],
            average="micro",
        )

        output = {"loss": loss}
        if mode == "train":
            output.update(
                {
                    "features": torch.cat((h1.detach(), h2.detach()), dim=0),
                    "labels": labels.repeat(2),
                }
            )

        self.log(f"{mode}_loss", loss, prog_bar=True, on_epoch=True)
        self.log(f"{mode}_contrastive_acc", contrastive_acc, prog_bar=True, on_epoch=True)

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


class SimCLRLightlyLightningModule(L.LightningModule):
    """Train SimCLR with Lightly components and evaluate representations on a single device.

    Training uses two augmented views. The online classifier receives detached representations and shares the SGD
    optimizer and cosine schedule with the SSL model. The optimized loss is the sum of SSL and classification losses;
    train_loss reports only the SSL loss. During validation and testing, loader 0 builds the bank and loader 1 supplies
    query images for both evaluators when kNN is enabled. Otherwise, loader 0 supplies queries. Evaluation does not
    compute NT-Xent.

    :param model: Encoder and Lightly projection head.
    :param optimizer_config: SGD settings, including the learning rate already scaled for the training batch size.
    :param scheduler_config: Whether to use cosine annealing over the training epochs.
    :param num_classes: Number of target classes.
    :param knn_config: Weighted kNN settings. None disables kNN evaluation.
    :param online_evaluator_config: Online head learning rate and weight decay. Momentum is shared with the SSL model.
        None disables the online classifier.
    """

    def __init__(
        self,
        model: SimCLR,
        optimizer_config: OptimizerConfig | dict[str, Any],
        scheduler_config: SchedulerConfig | dict[str, Any],
        *,
        num_classes: int,
        knn_config: KNNConfig | None,
        online_evaluator_config: OnlineEvaluatorConfig | None,
    ) -> None:
        super().__init__()
        self.model = model
        self.optimizer_config = OptimizerConfig.model_validate(optimizer_config)
        self.scheduler_config = SchedulerConfig.model_validate(scheduler_config)
        self.knn_config = KNNConfig.model_validate(knn_config) if knn_config is not None else None
        self.online_evaluator_config = (
            OnlineEvaluatorConfig.model_validate(online_evaluator_config)
            if online_evaluator_config is not None
            else None
        )
        self.loss_fn = NTXentLossLightly()
        self.online_classifier = None
        if self.online_evaluator_config is not None:
            self.online_classifier = OnlineLinearClassifier(
                feature_dim=model.encoder.out_features,
                num_classes=num_classes,
                topk=(1,),
            )

        self.save_hyperparameters(
            {
                "optimizer_config": self.optimizer_config.model_dump(mode="json"),
                "scheduler_config": self.scheduler_config.model_dump(mode="json"),
                "num_classes": num_classes,
                "knn_config": self.knn_config.model_dump(mode="json") if self.knn_config is not None else None,
                "online_evaluator_config": (
                    self.online_evaluator_config.model_dump(mode="json")
                    if self.online_evaluator_config is not None
                    else None
                ),
                "loss_temperature": self.loss_fn.temperature,
            }
        )
        self._bank_features: list[Tensor] = []
        self._bank_labels: list[Tensor] = []
        self._feature_bank: Tensor | None = None
        self._label_bank: Tensor | None = None

    @property
    def name(self) -> str:
        return self.__class__.__name__

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        h, z = self.model(images)
        return h, z

    def setup(self, stage: str) -> None:
        if self.trainer.world_size != 1:
            msg = f"`{self.__class__.__name__}` currently supports a single device."
            logger.error(msg)
            raise ValueError(msg)

    def configure_optimizers(self):
        param_groups: list[dict[str, Any]] = [{"params": self.model.parameters()}]
        if self.online_evaluator_config is not None:
            param_groups.append(
                {
                    "params": self.online_classifier.parameters(),
                    "lr": self.online_evaluator_config.optimizer.lr,
                    "weight_decay": self.online_evaluator_config.optimizer.weight_decay,
                }
            )
        optimizer = torch.optim.SGD(
            param_groups,
            lr=self.optimizer_config.lr,
            weight_decay=self.optimizer_config.weight_decay,
            momentum=self.optimizer_config.momentum if self.optimizer_config.momentum is not None else 0.0,
        )
        config: dict[str, Any] = {"optimizer": optimizer}
        if not self.scheduler_config.enabled:
            return config

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.trainer.max_epochs, eta_min=0.0)
        config.update({"lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}})
        return config

    def training_step(self, batch, batch_idx: int) -> dict[str, Tensor]:
        (view1, view2), labels = batch
        h1, z1 = self.forward(view1)
        h2, z2 = self.forward(view2)
        loss = self.loss_fn(z1, z2)
        metrics = {"train_loss": loss}

        output = {"loss": loss}
        if self.online_classifier is not None:
            features = torch.cat((h1.detach(), h2.detach()), dim=0)
            online_loss, online_metrics = self.online_classifier.training_step((features, labels.repeat(2)), batch_idx)
            metrics.update(
                {
                    "train_online_loss": online_loss,
                    "train_online_acc": online_metrics["train_online_cls_top1"],
                }
            )
            output.update({"loss": loss + online_loss})

        self.log_dict(metrics, on_step=True, on_epoch=True, prog_bar=True, batch_size=labels.shape[0])

        return output

    def _evaluation_step(self, batch, batch_idx: int, dataloader_idx: int, mode: str) -> None:
        if self.knn_config is None and self.online_classifier is None:
            return

        images, labels = batch
        features = self.model.encoder(images)
        metrics = {}
        if self.knn_config is not None:
            normalized_features = F.normalize(features.float(), dim=1)
            if dataloader_idx == 0:
                self._bank_features.append(normalized_features.cpu())
                self._bank_labels.append(labels.cpu())
                return

            if self._feature_bank is None:
                self._build_bank(self.knn_config.k)

            predictions = knn_predict(
                feature=normalized_features,
                feature_bank=self._feature_bank,
                feature_labels=self._label_bank,
                num_classes=self.hparams.num_classes,
                knn_k=self.knn_config.k,
                knn_t=self.knn_config.temperature,
            )
            knn_accuracy = mean_topk_accuracy(predictions, labels, k=(1,))[1]
            metrics.update({f"{mode}_knn_acc": knn_accuracy})

        if self.online_classifier is not None:
            online_loss, online_metrics = self.online_classifier.shared_step((features, labels), batch_idx)
            metrics.update(
                {
                    f"{mode}_online_loss": online_loss,
                    f"{mode}_online_acc": online_metrics[1],
                }
            )
        self.log_dict(
            metrics,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=labels.shape[0],
            add_dataloader_idx=False,
        )

    def validation_step(self, batch, batch_idx: int, dataloader_idx: int = 0) -> None:
        if self.trainer.sanity_checking:
            return
        self._evaluation_step(batch, batch_idx, dataloader_idx, mode="val")

    def test_step(self, batch, batch_idx: int, dataloader_idx: int = 0) -> None:
        self._evaluation_step(batch, batch_idx, dataloader_idx, mode="test")

    def _build_bank(self, k: int) -> None:
        bank_size = sum(features.shape[0] for features in self._bank_features)
        if bank_size < k:
            msg = f"kNN requires at least {k} bank samples; got {bank_size}."
            logger.error(msg)
            raise ValueError(msg)
        self._feature_bank = torch.cat(self._bank_features, dim=0).T.contiguous().to(self.device)
        self._label_bank = torch.cat(self._bank_labels, dim=0).to(self.device)

    def _clear_bank(self) -> None:
        self._bank_features.clear()
        self._bank_labels.clear()
        self._feature_bank = None
        self._label_bank = None

    def on_validation_epoch_end(self) -> None:
        self._clear_bank()

    def on_test_epoch_end(self) -> None:
        self._clear_bank()
