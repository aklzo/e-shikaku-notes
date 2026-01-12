"""Minimal training loop template."""

from typing import Callable, Dict

try:
    import torch
except ImportError:  # pragma: no cover - template fallback
    torch = None


def train_one_epoch(model, loader, optimizer, loss_fn: Callable) -> Dict[str, float]:
    """Train for one epoch and return metrics.

    This is a template. Expand with validation, logging, etc.
    """
    if torch is None:
        raise RuntimeError("torch is required for train_one_epoch()")

    model.train()
    total_loss = 0.0
    total_batches = 0

    for inputs, targets in loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_fn(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_batches += 1

    return {"loss": total_loss / max(total_batches, 1)}
