from torch import Tensor, nn


class SimpleLinearHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, num_classes, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        return x
