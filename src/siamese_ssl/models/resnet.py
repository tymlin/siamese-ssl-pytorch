from abc import abstractmethod

from torch import Tensor

from siamese_ssl.models.backbones import BasicBlock, Bottleneck, ResNetBackbone
from siamese_ssl.models.base import BaseModel
from siamese_ssl.models.heads import SimpleLinearHead


class ResNetCIFAR(BaseModel):
    backbone: ResNetBackbone
    head: SimpleLinearHead

    @abstractmethod
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes

    def forward(self, images: Tensor) -> Tensor:
        f = self.backbone(images)
        o = self.head(f)
        return o


class ResNet18CIFAR(ResNetCIFAR):
    def __init__(self, num_classes: int) -> None:
        super().__init__(num_classes)
        self.backbone = ResNetBackbone(BasicBlock, (2, 2, 2, 2))
        self.head = SimpleLinearHead(self.backbone.out_features, self.num_classes)


class ResNet34CIFAR(ResNetCIFAR):
    def __init__(self, num_classes: int) -> None:
        super().__init__(num_classes)
        self.backbone = ResNetBackbone(BasicBlock, (3, 4, 6, 3))
        self.head = SimpleLinearHead(self.backbone.out_features, self.num_classes)


class ResNet50CIFAR(ResNetCIFAR):
    def __init__(self, num_classes: int) -> None:
        super().__init__(num_classes)
        self.backbone = ResNetBackbone(Bottleneck, (3, 4, 6, 3))
        self.head = SimpleLinearHead(self.backbone.out_features, self.num_classes)


class ResNet101CIFAR(ResNetCIFAR):
    def __init__(self, num_classes: int) -> None:
        super().__init__(num_classes)
        self.backbone = ResNetBackbone(Bottleneck, (3, 4, 23, 3))
        self.head = SimpleLinearHead(self.backbone.out_features, self.num_classes)


class ResNet152CIFAR(ResNetCIFAR):
    def __init__(self, num_classes: int) -> None:
        super().__init__(num_classes)
        self.backbone = ResNetBackbone(Bottleneck, (3, 8, 36, 3))
        self.head = SimpleLinearHead(self.backbone.out_features, self.num_classes)
