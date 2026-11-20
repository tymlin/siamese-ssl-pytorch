from torch import Tensor, nn


class SimSiamProjectionHead(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 2048, output_dim: int = 2048):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim, bias=False)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim, bias=False)
        self.bn3 = nn.BatchNorm1d(output_dim, affine=False)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.fc3(x)
        x = self.bn3(x)
        return x


class SimSiamPredictionHead(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 512, output_dim: int = 2048):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim, bias=False)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


class SimSiamProjectionCIFARHead(nn.Module):
    """Two-layer SimSiam projection head for CIFAR-10.

    Both linear layers use no bias and are followed by batch normalization with learnable affine parameters.
    ReLU is applied only after the first batch normalization layer.
    """

    def __init__(self, in_features: int, hidden_dim: int = 2048, output_dim: int = 2048):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim, bias=False)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim, bias=False)
        self.bn2 = nn.BatchNorm1d(output_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.bn2(x)
        return x
