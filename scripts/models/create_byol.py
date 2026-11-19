import torch

from siamese_ssl.loggers import logger
from siamese_ssl.models import BYOLResNet18, BYOLResNet50

if __name__ == "__main__":
    model = BYOLResNet18()
    x = torch.rand(2, 3, 32, 32)
    bs, channels, height, width = x.shape
    input_shape: tuple[int, int, int, int] = (bs, channels, height, width)
    y, z, p = model(x)
    z_target = model.forward_target(x)

    logger.info(f"Model structure: \n{model}")
    logger.info(f"Model summary: \n{model.summary(input_shape)}")
    logger.info(f"Input shape: {x.shape}")
    logger.info(f"Representation shape: {y.shape}")
    logger.info(f"Projection shape: {z.shape}")
    logger.info(f"Prediction shape: {p.shape}")
    logger.info(f"Target projection shape: {z_target.shape}")
    logger.info(f"Model device: {model.device}")
    logger.info(f"Model dtype: {model.dtype}")
