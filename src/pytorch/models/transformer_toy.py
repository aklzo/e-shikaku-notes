"""Toy transformer encoder for attention checks."""

try:
    from torch import nn
except ImportError:  # pragma: no cover - template fallback
    nn = None


class ToyTransformer(nn.Module):
    def __init__(self, d_model: int, nhead: int, num_layers: int, num_classes: int) -> None:
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        # x: (seq_len, batch, d_model)
        h = self.encoder(x)
        return self.head(h.mean(dim=0))
