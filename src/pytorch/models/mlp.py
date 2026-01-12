"""Tiny MLP for shape/gradient checks."""

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - template fallback
    torch = None
    nn = None


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)
