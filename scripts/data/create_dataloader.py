from siamese_ssl.data import CIFAR10Dataset, DataModule, DatasetSplit
from siamese_ssl.loggers import logger
from siamese_ssl.utils.torch_utils import seed_everything

SEED: int = 42
VAL_FRACTION: float = 0.1

if __name__ == "__main__":
    seed_everything(SEED)
    train_ds = CIFAR10Dataset(split=DatasetSplit.TRAIN, val_fraction=VAL_FRACTION, seed=SEED)
    val_ds = CIFAR10Dataset(split=DatasetSplit.VALIDATION, val_fraction=VAL_FRACTION, seed=SEED)
    test_ds = CIFAR10Dataset(split=DatasetSplit.TEST, seed=SEED)

    datamodule = DataModule(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        batch_size=32,
        num_workers=8,
        pin_memory=True,
        drop_last=True,
        shuffle=True,
        seed=SEED,
    )

    train_dataloader = datamodule.get_train_dataloader()

    loader_iter = iter(train_dataloader)
    images, targets = next(loader_iter)
    logger.info(f"Images shape: {images.shape}, targets shape: {targets.shape}")
