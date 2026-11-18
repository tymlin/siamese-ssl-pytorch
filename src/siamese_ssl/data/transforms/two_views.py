from collections.abc import Callable

from PIL import Image
from torch import Tensor


class TwoViewsTransform:
    """Create two independent views, optionally using a different transform for each."""

    def __init__(
        self,
        view_1: Callable[[Image.Image | Tensor], Tensor],
        view_2: Callable[[Image.Image | Tensor], Tensor] | None = None,
    ) -> None:
        self.view_1 = view_1
        self.view_2 = view_1 if view_2 is None else view_2

    def __call__(self, image: Image.Image | Tensor) -> tuple[Tensor, Tensor]:
        return self.view_1(image), self.view_2(image)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(transform={self.view_1!r}, " f"second_transform={self.view_2!r})"
