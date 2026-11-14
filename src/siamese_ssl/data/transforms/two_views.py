from collections.abc import Callable

from PIL import Image
from torch import Tensor


class TwoViewsTransform:
    """Create two independent views, optionally using a different transform for each."""

    def __init__(
        self,
        transform: Callable[[Image.Image | Tensor], Tensor],
        second_transform: Callable[[Image.Image | Tensor], Tensor] | None = None,
    ) -> None:
        self.transform = transform
        self.second_transform = transform if second_transform is None else second_transform

    def __call__(self, image: Image.Image | Tensor) -> tuple[Tensor, Tensor]:
        return self.transform(image), self.second_transform(image)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(transform={self.transform!r}, " f"second_transform={self.second_transform!r})"
        )
