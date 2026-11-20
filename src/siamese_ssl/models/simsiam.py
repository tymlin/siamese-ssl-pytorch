from abc import abstractmethod

import torch
from torch import Tensor

from siamese_ssl.models.backbones import ResNet18Backbone, ResNet50Backbone, ResNetBackbone
from siamese_ssl.models.base import BaseModel
from siamese_ssl.models.heads import SimSiamPredictionHead, SimSiamProjectionCIFARHead


class SimSiam(BaseModel):
    """SimSiam model.

    Both augmented views are processed by a shared encoder, projector and predictor.
    Training matches each prediction to the detached projection of the other view. Gradients flow through the
    predictions to update the encoder, projector and predictor.
    """

    encoder: ResNetBackbone
    head_projector: SimSiamProjectionCIFARHead
    head_predictor: SimSiamPredictionHead

    @abstractmethod
    def __init__(self) -> None:
        super().__init__()

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return online representations, projections and predictions."""
        y = self.encoder(images)
        z = self.head_projector(y)
        p = self.head_predictor(z)
        return y, z, p


class SimSiamResNet18(SimSiam):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = ResNet18Backbone()
        self.head_projector = SimSiamProjectionCIFARHead(in_features=self.encoder.out_features)
        self.head_predictor = SimSiamPredictionHead(in_features=self.head_projector.fc2.out_features)


class SimSiamResNet50(SimSiam):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = ResNet50Backbone()
        self.head_projector = SimSiamProjectionCIFARHead(in_features=self.encoder.out_features)
        self.head_predictor = SimSiamPredictionHead(in_features=self.head_projector.fc2.out_features)
