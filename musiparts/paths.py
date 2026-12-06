"""Emplacements des données de l'application et des outils externes (ffmpeg, MuseScore)."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from musiparts import APP_NAME


def app_data_dir() -> Path:
    """Dossier de données utilisateur (modèles, journal, réglages appris)."""
    override = os.environ.get("MUSIPARTS_HOME")
    if override:
        base = Path(override)
    elif sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / APP_NAME
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / APP_NAME.lower()
    base.mkdir(parents=True, exist_ok=True)
    return base


def models_dir() -> Path:
    d = app_data_dir() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def default_projects_dir() -> Path:
    override = os.environ.get("MUSIPARTS_PROJECTS")
    chosen = ""
    if not override:
        try:
            from musiparts.core import settings

            chosen = settings.get("projects_dir") or ""
        except Exception:  # noqa: BLE001
            chosen = ""
    if override:
        d = Path(override)
    elif chosen:
        d = Path(chosen)
    else:
        docs = Path.home() / "Documents"
        d = (docs if docs.exists() else Path.home()) / APP_NAME
    d.mkdir(parents=True, exist_ok=True)
    return d


def bundle_dir() -> Path:
    """Racine des fichiers embarqués (PyInstaller) ou du dépôt."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parent.parent


_FFMPEG: str | None = None


def ffmpeg_exe() -> str:
    """Chemin de ffmpeg. Utilise celui du système, sinon celui embarqué (imageio-ffmpeg)."""
    global _FFMPEG
    if _FFMPEG:
        return _FFMPEG
    found = shutil.which("ffmpeg")
    if not found:
        import imageio_ffmpeg

        found = imageio_ffmpeg.get_ffmpeg_exe()
    _FFMPEG = found
    ensure_ffmpeg_on_path(found)
    return found


def ensure_ffmpeg_on_path(exe: str) -> None:
    """Certaines bibliothèques cherchent un exécutable nommé exactement « ffmpeg »."""
    if shutil.which("ffmpeg"):
        return
    bin_dir = app_data_dir() / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    target = bin_dir / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
    if not target.exists():
        try:
            os.symlink(exe, target)
        except (OSError, NotImplementedError):
            shutil.copy2(exe, target)
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def musescore_exe() -> str | None:
    for name in ("mscore4portable", "MuseScore4", "mscore4", "mscore", "musescore", "MuseScore3"):
        p = shutil.which(name)
        if p:
            return p
    if sys.platform == "win32":
        for root in (os.environ.get("ProgramFiles", r"C:\Program Files"),
                     os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")):
            for sub in ("MuseScore 4\\bin\\MuseScore4.exe", "MuseScore 3\\bin\\MuseScore3.exe"):
                p = Path(root) / sub
                if p.exists():
                    return str(p)
    return None


SOUNDFONT_NAME = "GeneralUser-GS.sf2"


def soundfont_path() -> Path | None:
    """Banque de sons General MIDI (GeneralUser GS) : embarquée, ou copiée dans le dossier des modèles."""
    for d in (bundle_dir() / "sounds", bundle_dir() / "packaging" / "sounds", app_data_dir() / "models"):
        p = d / SOUNDFONT_NAME
        if p.exists():
            return p
    return None
