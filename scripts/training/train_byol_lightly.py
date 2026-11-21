import lightning as L
from lightly.transforms import BYOLTransform, BYOLView1Transform, BYOLView2Transform

from siamese_ssl.callbacks import (
    FinalMetricsCallback,
    MetricsPlotCallback,
    ModuleSummaryCallback,
    RepresentationPlotCallback,
    RichModelSummaryCallback,
    RichProgressBarCallback,
)
from siamese_ssl.config import (
    DataConfig,
    OnlineEvaluatorConfig,
    OptimizerConfig,
    SSLTrainingConfig,
    TrainerConfig,
)
from siamese_ssl.consts import NOW
from siamese_ssl.data import CIFAR10Dataset, DataModule, DatasetSplit, EvalTransformLightly
from siamese_ssl.loggers import configure_logger, logger
from siamese_ssl.models import BYOLResNet18Lightly
from siamese_ssl.modules import BYOLLightlyLightningModule
from siamese_ssl.utils.files import save_json
from siamese_ssl.utils.torch_utils import seed_everything

EPOCHS = 500
BATCH_SIZE = 128
HOLDOUT_FRACTION = 0.1

if __name__ == "__main__":
    optimizer_config = OptimizerConfig(lr=6e-2 * (BATCH_SIZE / 128), weight_decay=5e-4, momentum=0.9)
    config = SSLTrainingConfig(
        run_name_suffix=f"byol_lightly_resnet18_sgd_hfrac-{HOLDOUT_FRACTION}_e-{EPOCHS}",
        data=DataConfig(
            batch_size=BATCH_SIZE,
            image_size=(32, 32),
            holdout_fraction=HOLDOUT_FRACTION,
            val_split=DatasetSplit.TEST,  # reserve the training holdout for fine-tuning, use test for validation
            test_split=None,
        ),
        optimizer=optimizer_config,
        trainer=TrainerConfig(max_epochs=EPOCHS),
        online_evaluator=OnlineEvaluatorConfig(
            optimizer=OptimizerConfig(lr=optimizer_config.lr, weight_decay=0.0),
        ),
    )
    run_name_suffix = f"_{config.run_name_suffix}" if config.run_name_suffix else ""
    run_dirpath = config.run_dirpath / f"{NOW}{run_name_suffix}"
    configure_logger(run_dirpath=run_dirpath)
    logger.info(f"Logging into directory: `{run_dirpath}`")

    config.run_dirpath = run_dirpath
    save_json(run_dirpath / "config.json", config.model_dump(mode="json"))
    logger.info(f"Training configuration:\n{config.model_dump_json(indent=4)}")

    seed_everything(config.seed)

    train_transform = BYOLTransform(
        view_1_transform=BYOLView1Transform(
            input_size=config.data.image_size[0],
            gaussian_blur=0.0,
        ),
        view_2_transform=BYOLView2Transform(
            input_size=config.data.image_size[0],
            gaussian_blur=0.0,
        ),
    )
    eval_transform = EvalTransformLightly()
    train_ds = CIFAR10Dataset(
        split=config.data.train_split,
        transform=train_transform,
        seed=config.seed,
        holdout_fraction=config.data.holdout_fraction,
    )
    test_ds = (
        CIFAR10Dataset(
            split=config.data.test_split,
            transform=eval_transform,
            seed=config.seed,
            holdout_fraction=config.data.holdout_fraction,
        )
        if config.data.test_split is not None
        else None
    )
    holdout_size = len(train_ds.dataset) - len(train_ds)
    logger.info(f"Reserved {holdout_size} training images for later fine-tuning")

    datamodule = DataModule(
        train_ds=train_ds,
        val_ds=None,
        test_ds=test_ds,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
        persistent_workers=config.data.persistent_workers,
        pin_memory=config.data.pin_memory,
        drop_last=config.data.drop_last,
        shuffle=config.data.shuffle,
        seed=config.seed,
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
    val_dataloaders = []
    if config.knn is not None or config.online_evaluator is not None or config.representation_plot is not None:
        eval_ds = CIFAR10Dataset(
            split=config.data.val_split,
            transform=eval_transform,
            seed=config.seed,
            holdout_fraction=config.data.holdout_fraction,
        )
        knn_bank_ds = None
        if config.knn is not None:
            knn_bank_ds = CIFAR10Dataset(
                split=config.data.train_split,
                transform=eval_transform,
                seed=config.seed,
                holdout_fraction=config.data.holdout_fraction,
            )

        eval_datamodule = DataModule(
            train_ds=knn_bank_ds,
            val_ds=eval_ds,
            test_ds=None,
            batch_size=config.data.batch_size,
            num_workers=config.data.num_workers,
            persistent_workers=config.data.persistent_workers,
            pin_memory=config.data.pin_memory,
            drop_last=False,
            shuffle=False,
            seed=config.seed,
        )
        if config.knn is not None:
            val_dataloaders.append(eval_datamodule.get_train_dataloader())
        val_dataloaders.append(eval_datamodule.get_val_dataloader())

        if config.representation_plot is not None:
            callbacks.append(
                RepresentationPlotCallback(
                    val_dataloader=eval_datamodule.get_val_dataloader(),
                    class_names=eval_ds.classes_int2str,
                    projection_method=config.representation_plot.projection_method,
                    every_n_epochs=config.representation_plot.every_n_epochs,
                    num_samples=config.representation_plot.num_samples,
                    seed=config.seed,
                )
            )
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
    monitor = None
    if config.knn is not None:
        monitor = "val_knn_acc"
    elif config.online_evaluator is not None:
        monitor = "val_online_acc"
    best_checkpoint = None
    if monitor is not None:
        best_checkpoint = L.pytorch.callbacks.ModelCheckpoint(
            dirpath=run_dirpath / "checkpoints",
            filename="best-{epoch}-{step}",
            monitor=monitor,
            mode="max",
            save_top_k=1,
            enable_version_counter=False,
        )
        callbacks.append(best_checkpoint)
    callbacks.extend(
        [
            FinalMetricsCallback(),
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

    model = BYOLResNet18Lightly()
    module = BYOLLightlyLightningModule(
        model=model,
        optimizer_config=config.optimizer,
        scheduler_config=config.scheduler,
        num_classes=train_ds.num_classes,
        knn_config=config.knn,
        online_evaluator_config=config.online_evaluator,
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
        val_dataloaders=val_dataloaders or None,
    )

    test_dataloader = datamodule.get_test_dataloader()
    if test_dataloader is not None and best_checkpoint is not None:
        test_dataloaders = [test_dataloader]
        if config.knn is not None:
            test_dataloaders.insert(0, eval_datamodule.get_train_dataloader())
        logger.info(f"Starting evaluation for module `{module.name}` with model `{module.model.name}`")
        test_metrics = trainer.test(
            model=module,
            dataloaders=test_dataloaders,
            ckpt_path=best_checkpoint.best_model_path,
        )
