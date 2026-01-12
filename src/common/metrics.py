"""Metric stubs for quick experiments."""

try:
    import torch
except ImportError:  # pragma: no cover - template fallback
    torch = None


def accuracy(logits, targets) -> float:
    """Compute top-1 accuracy for classification.

    Args:
        logits: Tensor of shape (B, C)
        targets: Tensor of shape (B,)
    """
    if torch is None:
        raise RuntimeError("torch is required for accuracy()")
    preds = torch.argmax(logits, dim=1)
    return (preds == targets).float().mean().item()
