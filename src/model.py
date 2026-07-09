import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812


class MNISTnet(nn.Module):
    def __init__(self, hidden_layer: int = 500, dropout_p: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(  # list
            nn.Linear(784, hidden_layer),
            nn.BatchNorm1d(hidden_layer),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_p, inplace=True),
            nn.Linear(hidden_layer, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.size(0), -1))

    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        hidden = self.net[:-1](x)
        return F.normalize(hidden, dim=1)
