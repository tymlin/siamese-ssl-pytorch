from torch import Tensor, nn


class SimpleLinearHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(in_features, num_classes, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        B, *_ = x.shape
        x = self.avg_pool(x)
        x = x.view(B, -1)
        x = self.fc1(x)
        return x
