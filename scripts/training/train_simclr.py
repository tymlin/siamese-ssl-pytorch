import lightning as L
import torch
from torch.utils.data import DataLoader, default_collate

from siamese_ssl.callbacks import (
    FinalMetricsCallback,
    KNNOnlineEvaluator,
    MetricsPlotCallback,
    ModuleSummaryCallback,
    RichModelSummaryCallback,
    RichProgressBarCallback,
    SSLOnlineEvaluator,
)
from siamese_ssl.config import DataConfig, KNNConfig, OnlineEvaluatorConfig, SSLRunConfig, TrainerConfig
from siamese_ssl.consts import NOW
from siamese_ssl.data import (
    CIFAR10Dataset,
    DataModule,
    DatasetSplit,
    EvalTransform,
    SimCLRTransform,
)
from siamese_ssl.loggers import configure_logger, logger
from siamese_ssl.models import SimCLRResNet50
from siamese_ssl.modules import SimCLRLightningModule
from siamese_ssl.utils.files import save_json
from siamese_ssl.utils.torch_utils import seed_everything

EPOCHS = 100
BATCH_SIZE = 128
HOLDOUT_FRACTION = 0.1

if __name__ == "__main__":
    config = SSLRunConfig(
        run_name_suffix=f"simclr_resnet50_adamw_hfrac-{HOLDOUT_FRACTION}_e-{EPOCHS}",
        data=DataConfig(
            batch_size=BATCH_SIZE,
            image_size=(32, 32),
            holdout_fraction=HOLDOUT_FRACTION,
            # Reserve the training holdout for fine-tuning, use test for validation
            val_split=DatasetSplit.TEST,
            test_split=None,
        ),
        trainer=TrainerConfig(max_epochs=EPOCHS),
        knn=KNNConfig(k=200, temperature=0.1),
        online_evaluator=OnlineEvaluatorConfig(lr=1e-4, weight_decay=0.0),
    )
    run_name_suffix = f"_{config.run_name_suffix}" if config.run_name_suffix else ""
    run_dirpath = config.run_dirpath / f"{NOW}{run_name_suffix}"
    configure_logger(run_dirpath=run_dirpath)
    logger.info(f"Logging into directory: `{run_dirpath}`")

    config.run_dirpath = run_dirpath
    save_json(run_dirpath / "config.json", config.model_dump(mode="json"))
    logger.info(f"Training configuration:\n{config.model_dump_json(indent=4)}")

    seed_everything(config.seed)

    train_transforms = SimCLRTransform(image_size=config.data.image_size)
    val_transforms = SimCLRTransform(image_size=config.data.image_size)

    train_ds = CIFAR10Dataset(
        split=config.data.train_split,
        transform=train_transforms,
        seed=config.seed,
        holdout_fraction=config.data.holdout_fraction,
    )
    val_ds = CIFAR10Dataset(
        split=config.data.val_split,
        transform=val_transforms,
        seed=config.seed,
        holdout_fraction=config.data.holdout_fraction,
    )
    test_ds = (
        CIFAR10Dataset(
            split=config.data.test_split,
            transform=val_transforms,
            seed=config.seed,
            holdout_fraction=config.data.holdout_fraction,
        )
        if config.data.test_split is not None
        else None
    )
    holdout_size = len(train_ds.dataset) - len(train_ds)
    logger.info(f"Reserved {holdout_size} training images for later fine-tuning")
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
    if config.knn is not None or config.online_evaluator is not None:
        eval_ds = CIFAR10Dataset(
            split=config.data.val_split,
            transform=EvalTransform(),
            seed=config.seed,
            holdout_fraction=config.data.holdout_fraction,
        )
        eval_dataloader = DataLoader(
            eval_ds,
            batch_size=config.data.batch_size,
            num_workers=config.data.num_workers,
            persistent_workers=config.data.persistent_workers,
            pin_memory=config.data.pin_memory,
            drop_last=False,
            shuffle=False,
            generator=torch.Generator().manual_seed(config.seed),
        )
        logger.info(f"Evaluation dataset: {eval_ds.name}, {len(eval_ds)} images, transform={eval_ds.transform}")

        if config.knn is not None:
            knn_bank_ds = CIFAR10Dataset(
                split=config.data.train_split,
                transform=EvalTransform(),
                seed=config.seed,
                holdout_fraction=config.data.holdout_fraction,
            )
            knn_bank_dataloader = DataLoader(
                knn_bank_ds,
                batch_size=config.data.batch_size,
                num_workers=config.data.num_workers,
                persistent_workers=config.data.persistent_workers,
                pin_memory=config.data.pin_memory,
                drop_last=False,
                shuffle=False,
                generator=torch.Generator().manual_seed(config.seed),
            )
            logger.info(f"kNN bank dataset: {knn_bank_ds.name}, {len(knn_bank_ds)} images")
            callbacks.append(
                KNNOnlineEvaluator(
                    bank_dataloader=knn_bank_dataloader,
                    query_dataloader=eval_dataloader,
                    num_classes=knn_bank_ds.num_classes,
                    k=config.knn.k,
                    temperature=config.knn.temperature,
                )
            )

        if config.online_evaluator is not None:
            callbacks.append(
                SSLOnlineEvaluator(
                    val_dataloader=eval_dataloader,
                    num_classes=eval_ds.num_classes,
                    lr=config.online_evaluator.lr,
                    weight_decay=config.online_evaluator.weight_decay,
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
    best_checkpoint = L.pytorch.callbacks.ModelCheckpoint(
        dirpath=run_dirpath / "checkpoints",
        filename="best-{epoch}-{step}",
        monitor="val_loss",
        mode="min",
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

    model = SimCLRResNet50()

    trainer = L.Trainer(
        default_root_dir=run_dirpath,
        callbacks=callbacks,
        logger=loggers or False,
        **config.trainer.model_dump(),
    )
    logger.info(f"Using device: `{trainer.strategy.root_device}`")

    module = SimCLRLightningModule(
        model=model,
        optimizer_config=config.optimizer,
        scheduler_config=config.scheduler,
    )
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
