from abc import abstractmethod

from lightly.models.modules import SimCLRProjectionHead as SimCLRProjectionHeadLightly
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


class SimCLRResNet18Lightly(SimCLR):
    head: SimCLRProjectionHeadLightly

    def __init__(self) -> None:
        super().__init__()
        self.encoder = ResNet18Backbone()

        # based on lightly cifar-10 benchmark:
        # https://github.com/lightly-ai/lightly/blob/4340fa42392e65eadbe8e5411b63aea9f7fb2596/docs/source/getting_started/benchmarks/cifar10_benchmark.py#L368
        self.head = SimCLRProjectionHeadLightly(
            input_dim=self.encoder.out_features,
            hidden_dim=512,
            output_dim=128,
        )
