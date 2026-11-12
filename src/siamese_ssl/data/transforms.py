import torch
from torchvision.transforms import v2

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def build_basic_transform(image_size: tuple[int, int] | None = None) -> v2.Compose:
    steps: list[v2.Transform] = [v2.ToImage()]

    if image_size is not None:
        steps.append(v2.Resize(image_size, antialias=True))

    steps.append(v2.ToDtype(torch.float32, scale=True))

    transform = v2.Compose(steps)
    return transform


def _build_spatial_transforms(image_size: tuple[int, int] | None = None) -> list[v2.Transform]:
    image_size = image_size if image_size is not None else (32, 32)
    steps: list[v2.Transform] = [
        v2.ToImage(),
        v2.Resize(image_size, antialias=True),
        v2.RandomCrop(image_size, padding=4),
        v2.RandomHorizontalFlip(p=0.5),
    ]
    return steps


def build_standard_transform(image_size: tuple[int, int] | None = None) -> v2.Compose:
    transform = v2.Compose(
        [
            *_build_spatial_transforms(image_size),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
        ]
    )
    return transform


def build_eval_transform(image_size: tuple[int, int] | None = None) -> v2.Compose:
    transform = v2.Compose(
        [
            build_basic_transform(image_size),
            v2.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
        ]
    )
    return transform
