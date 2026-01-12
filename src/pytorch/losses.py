"""Loss helpers (template)."""

try:
    from torch import nn
except ImportError:  # pragma: no cover - template fallback
    nn = None


def get_classification_loss():
    """Return a standard classification loss function."""
    if nn is None:
        raise RuntimeError("torch is required for get_classification_loss()")
    return nn.CrossEntropyLoss()
