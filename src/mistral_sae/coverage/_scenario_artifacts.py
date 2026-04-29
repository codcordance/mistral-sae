"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

import os
import tempfile

import torch
from typing_extensions import Any


def save_artifact(payload: Any) -> str:
    fd, path = tempfile.mkstemp(prefix="msae_coverage_", suffix=".pt")
    os.close(fd)
    torch.save(payload, path)
    return path


def load_artifact(path: str) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    finally:
        if os.path.exists(path):
            os.remove(path)
