"""Remplaçant minimal de torchaudio (lecture de fichier, spectre mel) : voir musiparts._shims."""
from __future__ import annotations

import numpy as np
import torch

from . import transforms  # noqa: F401

__version__ = "0.0-musiparts"


def load(path, channels_first: bool = True, **_k):
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    t = torch.from_numpy(np.ascontiguousarray(data))
    return (t.T if channels_first else t), sr
