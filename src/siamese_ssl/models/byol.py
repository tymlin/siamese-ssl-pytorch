from abc import abstractmethod
from copy import deepcopy

import torch
from lightly.models.modules import BYOLPredictionHead as BYOLPredictionHeadLightly
from lightly.models.modules import BYOLProjectionHead as BYOLProjectionHeadLightly
from lightly.models.utils import update_momentum
from torch import Tensor

from siamese_ssl.models.backbones import ResNet18Backbone, ResNet50Backbone, ResNetBackbone
from siamese_ssl.models.base import BaseModel
from siamese_ssl.models.heads import BYOLHead


class BYOL(BaseModel):
    """BYOL online and target networks.

    Target parameters are initialized from the online encoder and projector and updated with EMA.
    Target BatchNorm follows the model's train/eval mode and maintains its own running statistics.
    """

    encoder: ResNetBackbone
    head_projector: BYOLHead
    head_predictor: BYOLHead
    target_encoder: ResNetBackbone
    target_head_projector: BYOLHead

    @abstractmethod
    def __init__(self) -> None:
        super().__init__()

    def _initialize_target(self) -> None:
        self.target_encoder = deepcopy(self.encoder)
        self.target_head_projector = deepcopy(self.head_projector)
        self.target_encoder.requires_grad_(False)
        self.target_head_projector.requires_grad_(False)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return online representations, projections and predictions."""
        y = self.encoder(images)
        z = self.head_projector(y)
        p = self.head_predictor(z)
        return y, z, p

    @torch.no_grad()
    def forward_target(self, images: Tensor) -> Tensor:
        """Return target projections without computing gradients."""
        y = self.target_encoder(images)
        z = self.target_head_projector(y)
        return z

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        """Update target parameters with an exponential moving average of online parameters.

        The update is:

            target = momentum * target + (1 - momentum) * online

        BatchNorm running statistics are updated by target forward passes.

        :param momentum: EMA coefficient applied to the previous target parameters.
        """
        for online, target in ((self.encoder, self.target_encoder), (self.head_projector, self.target_head_projector)):
            for online_param, target_param in zip(online.parameters(), target.parameters()):
                target_param.mul_(momentum).add_(online_param, alpha=1 - momentum)


class BYOLResNet18(BYOL):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = ResNet18Backbone()
        self.head_projector = BYOLHead(in_features=self.encoder.out_features)
        self.head_predictor = BYOLHead(in_features=self.head_projector.fc2.out_features)
        self._initialize_target()


class BYOLResNet50(BYOL):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = ResNet50Backbone()
        self.head_projector = BYOLHead(in_features=self.encoder.out_features)
        self.head_predictor = BYOLHead(in_features=self.head_projector.fc2.out_features)
        self._initialize_target()


class BYOLResNet18Lightly(BYOL):
    head_projector: BYOLProjectionHeadLightly
    head_predictor: BYOLPredictionHeadLightly
    target_head_projector: BYOLProjectionHeadLightly

    def __init__(self) -> None:
        super().__init__()
        self.encoder = ResNet18Backbone()
        self.head_projector = BYOLProjectionHeadLightly(
            input_dim=self.encoder.out_features,
            hidden_dim=1024,
            output_dim=256,
        )
        self.head_predictor = BYOLPredictionHeadLightly(
            input_dim=256,
            hidden_dim=1024,
            output_dim=256,
        )
        self._initialize_target()

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        """Update target encoder and projector parameters with Lightly's EMA helper.

        :param momentum: EMA coefficient applied to the previous target parameters.
        """
        update_momentum(self.encoder, self.target_encoder, m=momentum)
        update_momentum(self.head_projector, self.target_head_projector, m=momentum)
