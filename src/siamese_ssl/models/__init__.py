from siamese_ssl.models.base import BaseModel
from siamese_ssl.models.byol import BYOL, BYOLResNet18, BYOLResNet18Lightly, BYOLResNet50
from siamese_ssl.models.resnet import (
    ResNet18CIFAR,
    ResNet34CIFAR,
    ResNet50CIFAR,
    ResNet101CIFAR,
    ResNet152CIFAR,
    ResNetCIFAR,
)
from siamese_ssl.models.simclr import SimCLR, SimCLRResNet18, SimCLRResNet18Lightly, SimCLRResNet50
from siamese_ssl.models.simsiam import SimSiam, SimSiamResNet18, SimSiamResNet18Lightly, SimSiamResNet50
