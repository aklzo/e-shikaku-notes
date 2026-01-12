"""Device selection helpers."""

try:
    import torch
except ImportError:  # pragma: no cover - template fallback
    torch = None


def get_device() -> str:
    """Return best available device string ("cuda" or "cpu")."""
    if torch is None:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"
