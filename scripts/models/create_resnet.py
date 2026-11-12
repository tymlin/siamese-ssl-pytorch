import torch

from siamese_ssl.loggers import logger
from siamese_ssl.models.resnet import ResNet18CIFAR, ResNet34CIFAR, ResNet50CIFAR, ResNet101CIFAR, ResNet152CIFAR

if __name__ == "__main__":
    model = ResNet50CIFAR(num_classes=10)
    x = torch.rand(2, 3, 32, 32)
    bs, channels, height, width = x.shape
    input_shape: tuple[int, int, int, int] = (bs, channels, height, width)
    outputs = model(x)

    logger.info(f"Model structure: \n{model}")
    logger.info(f"Model summary: \n{model.summary(input_shape)}")
    logger.info(f"Input shape: {x.shape}")
    logger.info(f"Output shape: {outputs.shape}")
    logger.info(f"Model device: {model.device}")
    logger.info(f"Model dtype: {model.dtype}")
