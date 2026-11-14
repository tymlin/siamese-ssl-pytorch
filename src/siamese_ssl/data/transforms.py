from collections.abc import Callable

import torch
from PIL import Image
from torch import Tensor
from torchvision.transforms import InterpolationMode, v2

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


class TwoViewsTransform:
    """Apply a transform twice to the same image, sampling each view independently."""

    def __init__(self, transform: Callable[[Image.Image | Tensor], Tensor]) -> None:
        self.transform = transform

    def __call__(self, image: Image.Image | Tensor) -> tuple[Tensor, Tensor]:
        return self.transform(image), self.transform(image)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(transform={self.transform!r})"


def build_basic_transform(image_size: tuple[int, int] | None = None) -> v2.Compose:
    steps: list[v2.Transform] = [v2.ToImage()]

    if image_size is not None:
        steps.append(v2.Resize(image_size, antialias=True))

    steps.append(v2.ToDtype(torch.float32, scale=True))

    transform = v2.Compose(steps)
    return transform


def build_standard_transform(
    image_size: tuple[int, int] | None = None,
    crop_size: tuple[int, int] | None = None,
) -> v2.Compose:
    steps: list[v2.Transform] = [v2.ToImage()]

    if image_size is not None:
        steps.append(v2.Resize(image_size, antialias=True))
    if crop_size is not None:
        steps.append(v2.RandomCrop(crop_size, padding=4))

    steps.extend(
        [
            v2.RandomHorizontalFlip(p=0.5),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
        ]
    )

    transform = v2.Compose(steps)
    return transform


def build_simclr_transform(
    image_size: tuple[int, int] | None = None,
    jitter_strength: float = 0.5,
    gaussian_blur: bool = False,
) -> v2.Compose:
    """Build one SimCLR view using the official CIFAR augmentation settings by default.

    Returns a float32 image in [0, 1], without mean/std normalization.
    Wrap with TwoViewsTransform to generate a positive pair.
    Reference: https://github.com/google-research/simclr#pretraining
    """
    image_size = image_size if image_size is not None else (32, 32)
    color_jitter = v2.ColorJitter(
        brightness=0.8 * jitter_strength,
        contrast=0.8 * jitter_strength,
        saturation=0.8 * jitter_strength,
        hue=0.2 * jitter_strength,
    )
    steps: list[v2.Transform] = [
        v2.ToImage(),
        v2.ToDtype(torch.uint8, scale=True),
        v2.RandomResizedCrop(
            image_size,
            scale=(0.08, 1.0),
            ratio=(3 / 4, 4 / 3),
            interpolation=InterpolationMode.BICUBIC,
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
    return v2.Compose(steps)


def build_eval_transform(image_size: tuple[int, int] | None = None) -> v2.Compose:
    transform = v2.Compose(
        [
            build_basic_transform(image_size),
            v2.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
        ]
    )
    return transform
