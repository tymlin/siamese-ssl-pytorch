from lightly.transforms.utils import IMAGENET_NORMALIZE
from PIL import Image
from torch import Tensor
from torchvision.transforms import Compose, Normalize, ToTensor, v2

from siamese_ssl.data.transforms.basic import BasicTransform
from siamese_ssl.data.transforms.constants import CIFAR10_MEAN, CIFAR10_STD


class EvalTransform:
    """Apply basic preprocessing and normalization for evaluation, using CIFAR-10 statistics by default."""

    def __init__(
        self,
        image_size: tuple[int, int] | None = None,
        mean: tuple[float, float, float] = CIFAR10_MEAN,
        std: tuple[float, float, float] = CIFAR10_STD,
    ) -> None:
        self.transform = v2.Compose(
            [
                BasicTransform(image_size),
                v2.Normalize(mean=mean, std=std),
            ]
        )

    def __call__(self, image: Image.Image | Tensor) -> Tensor:
        return self.transform(image)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(transform={self.transform!r})"


class EvalTransformLightly:
    """Convert an image to a tensor and apply ImageNet normalization for evaluation."""

    def __init__(self) -> None:
        self.transform = Compose(
            [
                ToTensor(),
                Normalize(mean=IMAGENET_NORMALIZE["mean"], std=IMAGENET_NORMALIZE["std"]),
            ]
        )

    def __call__(self, image: Image.Image) -> Tensor:
        return self.transform(image)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(transform={self.transform!r})"
