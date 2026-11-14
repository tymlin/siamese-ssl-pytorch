from abc import abstractmethod

from torch import Tensor

from siamese_ssl.models.backbones import ResNet18Backbone, ResNet50Backbone, ResNetBackbone
from siamese_ssl.models.base import BaseModel
from siamese_ssl.models.heads import SimCLRProjectionHead


class SimCLR(BaseModel):
    encoder: ResNetBackbone
    head: SimCLRProjectionHead

    @abstractmethod
    def __init__(self) -> None:
        super().__init__()

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        h = self.encoder(images)
        z = self.head(h)
        return h, z


class SimCLRResNet18(SimCLR):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = ResNet18Backbone()
        self.head = SimCLRProjectionHead(in_features=self.encoder.out_features)


class SimCLRResNet50(SimCLR):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = ResNet50Backbone()
        self.head = SimCLRProjectionHead(in_features=self.encoder.out_features)
