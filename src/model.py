import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812


class MNISTnet(nn.Module):
    """MLP classifier for 28x28 grayscale MNIST digits.

    Architecture: Linear(784->hidden) -> BatchNorm -> ReLU -> Dropout -> Linear(hidden->10).
    """

    def __init__(self, hidden_layer: int = 500, dropout_p: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, hidden_layer),
            nn.BatchNorm1d(hidden_layer),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_layer, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Flatten (B, 1, 28, 28) -> (B, 784) and return class logits, shape (B, 10)."""
        return self.net(x.view(x.size(0), -1))

    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Return L2-normalised pre-logit embeddings, shape (B, hidden_layer).

        Note: the slice includes the Dropout layer, so embeddings are stochastic
        while the model is in `.train()` mode. Call `.eval()` first for
        deterministic embeddings (e.g. before nearest-neighbour lookups).
        """
        x = x.view(x.size(0), -1)
        hidden = self.net[:-1](x)
        return F.normalize(hidden, dim=1)
