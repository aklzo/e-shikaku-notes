"""Helpers for printing tensor shapes."""


def shape_str(name: str, tensor) -> str:
    """Return formatted shape string for quick logs."""
    return f"{name}: {tuple(tensor.shape)}"
