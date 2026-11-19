import torch
from PIL import Image
from torch import Tensor
from torchvision.transforms import InterpolationMode, v2

from siamese_ssl.data.transforms.constants import CIFAR10_MEAN, CIFAR10_STD
from siamese_ssl.data.transforms.two_views import TwoViewsTransform


class SimSiamViewTransform:
    """Create one SimSiam view with CIFAR-10 augmentation settings.

    Returns a float32 image with CIFAR-10 mean/std normalization enabled by default.
    Without normalization, values are in [0, 1].
    """

    def __init__(
        self,
        image_size: tuple[int, int] = (32, 32),
        jitter_strength: float = 1.0,
        gaussian_blur: bool = False,
        normalize: bool = True,
    ) -> None:
        color_jitter = v2.ColorJitter(
            brightness=0.4 * jitter_strength,
            contrast=0.4 * jitter_strength,
            saturation=0.4 * jitter_strength,
            hue=0.1 * jitter_strength,
        )
        steps: list[v2.Transform] = [
            v2.ToImage(),
            v2.ToDtype(torch.uint8, scale=True),
            v2.RandomResizedCrop(
                image_size,
                scale=(0.2, 1.0),
                ratio=(3 / 4, 4 / 3),
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            ),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomApply([color_jitter], p=0.8),
            v2.RandomGrayscale(p=0.2),
        ]
        if gaussian_blur:
            kernel_size = int(0.1 * min(image_size))
            if kernel_size % 2 == 0:
                kernel_size += 1
            steps.append(v2.RandomApply([v2.GaussianBlur(kernel_size, sigma=(0.1, 2.0))], p=0.5))

        steps.append(v2.ToDtype(torch.float32, scale=True))
        if normalize:
            steps.append(v2.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD))
        self.transform = v2.Compose(steps)

    def __call__(self, image: Image.Image | Tensor) -> Tensor:
        return self.transform(image)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(transform={self.transform!r})"


class SimSiamTransform(TwoViewsTransform):
    """Create two independently augmented views using SimSiamViewTransform."""

    def __init__(
        self,
        image_size: tuple[int, int] = (32, 32),
        jitter_strength: float = 1.0,
        gaussian_blur: bool = False,
        normalize: bool = True,
    ) -> None:
        view_transform = SimSiamViewTransform(
            image_size=image_size,
            jitter_strength=jitter_strength,
            gaussian_blur=gaussian_blur,
            normalize=normalize,
        )
        super().__init__(view_1=view_transform)
