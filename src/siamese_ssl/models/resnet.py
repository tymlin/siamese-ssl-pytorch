from abc import abstractmethod

from torch import Tensor

from siamese_ssl.models.backbones import (
    ResNet18Backbone,
    ResNet34Backbone,
    ResNet50Backbone,
    ResNet101Backbone,
    ResNet152Backbone,
    ResNetBackbone,
)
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
        self.backbone = ResNet18Backbone()
        self.head = SimpleLinearHead(self.backbone.out_features, self.num_classes)


class ResNet34CIFAR(ResNetCIFAR):
    def __init__(self, num_classes: int) -> None:
        super().__init__(num_classes)
        self.backbone = ResNet34Backbone()
        self.head = SimpleLinearHead(self.backbone.out_features, self.num_classes)


class ResNet50CIFAR(ResNetCIFAR):
    def __init__(self, num_classes: int) -> None:
        super().__init__(num_classes)
        self.backbone = ResNet50Backbone()
        self.head = SimpleLinearHead(self.backbone.out_features, self.num_classes)


class ResNet101CIFAR(ResNetCIFAR):
    def __init__(self, num_classes: int) -> None:
        super().__init__(num_classes)
        self.backbone = ResNet101Backbone()
        self.head = SimpleLinearHead(self.backbone.out_features, self.num_classes)


class ResNet152CIFAR(ResNetCIFAR):
    def __init__(self, num_classes: int) -> None:
        super().__init__(num_classes)
        self.backbone = ResNet152Backbone()
        self.head = SimpleLinearHead(self.backbone.out_features, self.num_classes)
