import torch
from PIL import Image
from torch import Tensor
from torchvision.transforms import InterpolationMode, v2

from siamese_ssl.data.transforms.two_views import TwoViewsTransform


class SimCLRViewTransform:
    """Create one SimCLR view using the official CIFAR augmentation settings by default.

    Returns a float32 image in [0, 1], without mean/std normalization.
    Reference: https://github.com/google-research/simclr#pretraining
    """

    def __init__(
        self,
        image_size: tuple[int, int] = (32, 32),
        jitter_strength: float = 0.5,
        gaussian_blur: bool = False,
    ) -> None:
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
        self.transform = v2.Compose(steps)

    def __call__(self, image: Image.Image | Tensor) -> Tensor:
        return self.transform(image)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(transform={self.transform!r})"


class SimCLRTransform(TwoViewsTransform):
    """Create two independently augmented views using SimCLRViewTransform."""

    def __init__(
        self,
        image_size: tuple[int, int] = (32, 32),
        jitter_strength: float = 0.5,
        gaussian_blur: bool = False,
    ) -> None:
        view_transform = SimCLRViewTransform(
            image_size=image_size,
            jitter_strength=jitter_strength,
            gaussian_blur=gaussian_blur,
        )
        super().__init__(transform=view_transform)
