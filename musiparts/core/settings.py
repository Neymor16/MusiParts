"""Paramètres de l'utilisateur (onglet « Paramètres ») : dossier des projets, puissance de calcul, partage.

Enregistrés dans settings.json, dans le dossier de données de MusiParts.
"""
from __future__ import annotations

import json
import os
from typing import Any

DEFAULTS: dict[str, Any] = {
    "projects_dir": "",        # vide : Documents/MusiParts
    "device": "auto",          # auto / gpu / cpu
    "power": "max",            # eco / normal / max
    "share_corrections": False,  # partage volontaire des corrections (GitHub)
    "local_learning": True,    # apprentissage sur ce PC à partir des corrections vérifiées
    "auto_clean": True,        # nettoyage automatique des partitions
}

POWER = {
    "eco": "Économie : la moitié du processeur, le PC reste fluide",
    "normal": "Équilibré : tout le processeur sauf un cœur",
    "max": "Maximum : toute la puissance disponible (le plus rapide)",
}

DEVICES = {
    "auto": "Automatique (carte graphique si elle est compatible)",
    "gpu": "Carte graphique",
    "cpu": "Processeur uniquement",
}

_CACHE: dict[str, Any] | None = None


def _path():
    from musiparts.paths import app_data_dir

    return app_data_dir() / "settings.json"


def load() -> dict[str, Any]:
    global _CACHE
    if _CACHE is None:
        data = dict(DEFAULTS)
        try:
            data.update(json.loads(_path().read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001  fichier absent ou abîmé : valeurs par défaut
            pass
        _CACHE = data
    return _CACHE


def get(key: str) -> Any:
    return load().get(key, DEFAULTS.get(key))


def set(key: str, value: Any) -> None:  # noqa: A001
    data = load()
    data[key] = value
    try:
        _path().write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    if key in ("power", "device"):
        apply_power()


def reset_cache() -> None:
    global _CACHE
    _CACHE = None


def threads() -> int:
    """Nombre de fils de calcul selon le réglage de puissance."""
    n = os.cpu_count() or 1
    p = get("power")
    if p == "eco":
        return max(1, n // 2)
    if p == "normal":
        return max(1, n - 1)
    return n


def apply_power() -> None:
    """Applique le réglage aux bibliothèques de calcul (torch, ONNX Runtime)."""
    t = threads()
    os.environ["OMP_NUM_THREADS"] = str(t)
    try:
        import torch

        torch.set_num_threads(t)
    except Exception:  # noqa: BLE001
        pass


def gpu_batch() -> int:
    """Taille des lots envoyés à la carte graphique : plus grand = plus rapide, plus de mémoire."""
    return {"eco": 1, "normal": 2}.get(get("power"), 4)
