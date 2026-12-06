"""Signaler un problème : prépare un rapport GitHub pré-rempli (rien n'est envoyé sans l'utilisateur)."""
from __future__ import annotations

import platform
from urllib.parse import quote

REPO = "Neymor16/MusiParts"


def _last_errors(n: int = 2) -> str:
    """Les dernières erreurs de partition (codes et dernière ligne technique), sans chemin personnel."""
    try:
        from musiparts.core.score_errors import log_path

        text = log_path().read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001
        return ""
    blocks = [b for b in text.split("=== ") if b.strip()][-n:]
    out = []
    for b in blocks:
        lines = [x for x in b.strip().splitlines() if x.strip()]
        head = lines[0] if lines else ""
        last = lines[-1] if len(lines) > 1 else ""
        out.append(f"- {head} : {_anonymize(last)[:200]}")
    return "\n".join(out)


def _anonymize(text: str) -> str:
    """Retire le nom d'utilisateur des chemins (C:\\Users\\Nom\\…, /home/nom/…)."""
    import os
    import re

    home = os.path.expanduser("~")
    text = text.replace(home, "~")
    return re.sub(r"(?i)([a-z]:\\users\\|/home/|/Users/)[^\\/\s]+", r"\1…", text)


def system_info() -> str:
    from musiparts import __version__

    try:
        from musiparts.core.separator import compute_device

        dev = compute_device()[1]
    except Exception:  # noqa: BLE001
        dev = "inconnu"
    return (f"- MusiParts {__version__}\n- {platform.system()} {platform.release()} ({platform.machine()})\n"
            f"- Calcul : {dev}")


def issue_url(status: str = "") -> str:
    errs = _last_errors()
    body = ("### Que s'est-il passé ?\n\n(décrivez le problème)\n\n"
            "### Comment le reproduire ?\n\n1. \n2. \n\n"
            "### Morceau utilisé\n\n(lien ou type de musique, si possible)\n\n"
            f"### Informations techniques (ajoutées automatiquement)\n\n{system_info()}\n"
            + (f"- Dernier message : {_anonymize(status)[:200]}\n" if status else "")
            + (f"\nDernières erreurs de partition :\n{errs}\n" if errs else ""))
    return (f"https://github.com/{REPO}/issues/new?labels=bug&title={quote('[Bug] ')}"
            f"&body={quote(body)}")


def share_url(summary: str) -> str:
    body = ("Corrections vérifiées partagées depuis MusiParts pour améliorer les modèles.\n\n"
            "**Glissez ici le fichier .zip qui vient d'être créé** (il s'est ouvert dans l'explorateur).\n\n"
            f"{summary}\n\n{system_info()}\n")
    return (f"https://github.com/{REPO}/issues/new?labels=corrections&title={quote('[Corrections] ')}"
            f"&body={quote(body)}")
