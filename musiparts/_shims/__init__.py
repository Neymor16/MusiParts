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
    # imports écrits en clair : PyInstaller doit les voir pour les embarquer dans l'application
    from musiparts._shims import torchaudio as mod
    from musiparts._shims.torchaudio import transforms

    sys.modules["torchaudio"] = mod
    sys.modules["torchaudio.transforms"] = transforms
