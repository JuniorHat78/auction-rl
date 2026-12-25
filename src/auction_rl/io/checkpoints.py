import pickle
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def save_checkpoint(path: Path, payload: Any) -> None:
    if torch is not None:
        torch.save(payload, path)
        return
    with path.open("wb") as handle:
        pickle.dump(payload, handle)


def load_checkpoint(path: Path) -> Any:
    if torch is not None:
        return torch.load(path, map_location="cpu")
    with path.open("rb") as handle:
        return pickle.load(handle)
