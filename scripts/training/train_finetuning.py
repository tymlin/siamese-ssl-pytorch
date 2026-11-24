import lightning as L
from lightly.transforms.utils import IMAGENET_NORMALIZE
from torch.utils.data import default_collate

from siamese_ssl.callbacks import (
    FinalMetricsCallback,
    MetricsPlotCallback,
    ModuleSummaryCallback,
    RichModelSummaryCallback,
    RichProgressBarCallback,
)
from siamese_ssl.config import DataConfig, FineTuningConfig, OptimizerConfig, TrainerConfig
from siamese_ssl.config.types import Normalization
from siamese_ssl.consts import NOW, RUNS_DIRPATH
from siamese_ssl.data import (
    CIFAR10Dataset,
    DataModule,
    DatasetSplit,
    EvalTransform,
    StandardTransform,
)
from siamese_ssl.data.transforms.constants import CIFAR10_MEAN, CIFAR10_STD
from siamese_ssl.loggers import configure_logger, logger
from siamese_ssl.models import ResNet18CIFAR
from siamese_ssl.modules import SupervisedClassifierFineTuningLightningModule
from siamese_ssl.utils.files import save_json
from siamese_ssl.utils.torch_utils import load_ssl_encoder_weights, seed_everything

EPOCHS = 100
BATCH_SIZE = 128
HOLDOUT_FRACTION = 0.1
FREEZE_BACKBONE = True
BASE_LR = 0.1 if FREEZE_BACKBONE else 0.05
CHECKPOINT_PATH = (
    RUNS_DIRPATH
    / "2026-11-19_23-23-41_byol_resnet18_adamw_hfrac-0.1_e-500"
    / "checkpoints"
    / "best-epoch=494-step=173745.ckpt"
)

if __name__ == "__main__":
    mode = "linear_probe" if FREEZE_BACKBONE else "finetuning"
    config = FineTuningConfig(
        checkpoint_path=CHECKPOINT_PATH,
        freeze_backbone=FREEZE_BACKBONE,
        run_name_suffix=f"{mode}_resnet18_sgd_hfrac-{HOLDOUT_FRACTION}_e-{EPOCHS}",
        data=DataConfig(
            batch_size=BATCH_SIZE,
            train_split=DatasetSplit.VALIDATION,
            val_split=DatasetSplit.TEST,
            holdout_fraction=HOLDOUT_FRACTION,
        ),
        optimizer=OptimizerConfig(lr=BASE_LR * (BATCH_SIZE / 256), weight_decay=0.0, momentum=0.9),
        trainer=TrainerConfig(max_epochs=EPOCHS),
    )
    run_name_suffix = f"_{config.run_name_suffix}" if config.run_name_suffix else ""
    run_dirpath = config.run_dirpath / f"{NOW}{run_name_suffix}"
    configure_logger(run_dirpath=run_dirpath)
    logger.info(f"Logging into directory: `{run_dirpath}`")

    config.run_dirpath = run_dirpath
    save_json(run_dirpath / "config.json", config.model_dump(mode="json"))
    logger.info(f"Training configuration:\n{config.model_dump_json(indent=4)}")

    seed_everything(config.seed)

    mean, std = CIFAR10_MEAN, CIFAR10_STD
    if config.normalization == Normalization.IMAGENET:
        mean = tuple(IMAGENET_NORMALIZE["mean"])
        std = tuple(IMAGENET_NORMALIZE["std"])

    image_size = config.data.image_size
    crop_size = image_size if image_size is not None else (32, 32)
    train_transforms = StandardTransform(image_size=image_size, crop_size=crop_size, mean=mean, std=std)
    eval_transforms = EvalTransform(image_size=config.data.image_size, mean=mean, std=std)

    train_ds = CIFAR10Dataset(
        split=config.data.train_split,
        transform=train_transforms,
        seed=config.seed,
        holdout_fraction=config.data.holdout_fraction,
    )
    val_ds = CIFAR10Dataset(
        split=config.data.val_split,
        transform=eval_transforms,
        seed=config.seed,
        holdout_fraction=config.data.holdout_fraction,
    )
    test_ds = (
        CIFAR10Dataset(
            split=config.data.test_split,
            transform=eval_transforms,
            seed=config.seed,
            holdout_fraction=config.data.holdout_fraction,
        )
        if config.data.test_split is not None
        else None
    )
    train_collate_fn = default_collate

    datamodule = DataModule(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
        persistent_workers=config.data.persistent_workers,
        pin_memory=config.data.pin_memory,
        drop_last=config.data.drop_last,
        shuffle=config.data.shuffle,
        seed=config.seed,
        collate_fn_train=train_collate_fn,
    )

    loggers = []
    if config.logging.tensorboard:
        loggers.append(
            L.pytorch.loggers.TensorBoardLogger(
                save_dir=run_dirpath,
                name="tensorboard",
                version="",
                default_hp_metric=False,
            )
        )
    if config.logging.csv:
        loggers.append(L.pytorch.loggers.CSVLogger(save_dir=run_dirpath, name="csv", version=""))

    callbacks = []
    if loggers:
        callbacks.append(L.pytorch.callbacks.LearningRateMonitor("epoch"))
    callbacks.extend(
        [
            ModuleSummaryCallback(),
            RichModelSummaryCallback(max_depth=2),
            RichProgressBarCallback(),
        ]
    )
    if config.logging.csv:
        callbacks.append(MetricsPlotCallback())
    best_checkpoint = L.pytorch.callbacks.ModelCheckpoint(
        dirpath=run_dirpath / "checkpoints",
        filename="best-{epoch}-{step}",
        monitor="val_acc",
        mode="max",
        save_top_k=1,
        enable_version_counter=False,
    )
    callbacks.extend(
        [
            FinalMetricsCallback(),
            best_checkpoint,
            L.pytorch.callbacks.ModelCheckpoint(
                dirpath=run_dirpath / "checkpoints",
                filename="last",
                monitor=None,
                save_top_k=1,
                every_n_epochs=1,
                save_on_train_epoch_end=True,
                enable_version_counter=False,
            ),
        ]
    )

    model = ResNet18CIFAR(num_classes=train_ds.num_classes)
    load_ssl_encoder_weights(model.backbone, config.checkpoint_path)
    module = SupervisedClassifierFineTuningLightningModule(
        model=model,
        optimizer_config=config.optimizer,
        scheduler_config=config.scheduler,
        freeze_backbone=config.freeze_backbone,
    )

    trainer = L.Trainer(
        default_root_dir=run_dirpath,
        callbacks=callbacks,
        logger=loggers or False,
        **config.trainer.model_dump(),
    )
    logger.info(f"Using device: `{trainer.strategy.root_device}`")

    logger.info(f"Starting training for module `{module.name}` with model `{module.model.name}`")
    trainer.fit(
        module,
        train_dataloaders=datamodule.get_train_dataloader(),
        val_dataloaders=datamodule.get_val_dataloader(),
    )

    test_dataloader = datamodule.get_test_dataloader()
    if test_dataloader is not None:
        logger.info(f"Starting evaluation for module `{module.name}` with model `{module.model.name}`")
        test_metrics = trainer.test(
            model=module,
            dataloaders=test_dataloader,
            ckpt_path=best_checkpoint.best_model_path,
        )
