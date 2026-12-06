"""Remplaçants minimaux de bibliothèques lourdes ou abandonnées (voir ensure_torchaudio)."""
from __future__ import annotations

import sys


def ensure_torchaudio() -> None:
    """torchaudio n'est plus publié pour les versions récentes de torch. Les moteurs que nous utilisons
    (CREPE, Beat This!) ne s'en servent que pour lire un fichier et calculer un spectre mel :
    on fournit ces deux fonctions si le vrai paquet est absent."""
    try:
        import torchaudio  # noqa: F401
        return
    except Exception:  # noqa: BLE001
        pass
    import importlib

    mod = importlib.import_module("musiparts._shims.torchaudio")
    sys.modules["torchaudio"] = mod
    sys.modules["torchaudio.transforms"] = importlib.import_module("musiparts._shims.torchaudio.transforms")
