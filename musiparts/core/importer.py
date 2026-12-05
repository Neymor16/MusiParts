"""Import d'un morceau depuis un fichier local ou un lien (YouTube, Instagram, TikTok, SoundCloud…).

Spotify protège ses fichiers audio (DRM) : on lit seulement le titre et l'artiste de la page,
puis on cherche le même morceau sur YouTube.
"""
from __future__ import annotations

import html
import re
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from musiparts.core.audio import convert_to_wav
from musiparts.paths import ffmpeg_exe

Progress = Callable[[float, str], None]

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".wma", ".opus", ".aiff", ".aif",
              ".webm", ".mp4", ".mkv", ".mov", ".avi"}


@dataclass
class ImportResult:
    wav_path: Path
    title: str
    source: str


def is_url(text: str) -> bool:
    return bool(re.match(r"^https?://", text.strip(), re.I))


def is_spotify(url: str) -> bool:
    return "spotify.com" in url or url.startswith("spotify:")


def _noop(_p: float, _m: str) -> None:
    pass


def import_source(source: str, dest_wav: Path, progress: Progress = _noop) -> ImportResult:
    source = source.strip().strip('"')
    if is_url(source):
        import html as _html
        source = _html.unescape(source)      # liens copiés depuis une page : « &amp; » au lieu de « & »
    if is_url(source) or source.startswith("spotify:"):
        if is_spotify(source):
            query = spotify_to_query(source)
            progress(0.05, f"Spotify : recherche de « {query} » sur YouTube…")
            return _download(f"ytsearch1:{query} audio", dest_wav, progress, source)
        return _download(source, dest_wav, progress, source)
    path = Path(source).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    progress(0.2, "Conversion du fichier…")
    convert_to_wav(path, dest_wav)
    progress(1.0, "Fichier importé")
    return ImportResult(dest_wav, path.stem, str(path))


def spotify_to_query(url: str) -> str:
    """Lit le titre et l'artiste d'une page de titre Spotify (balises Open Graph)."""
    if url.startswith("spotify:track:"):
        url = "https://open.spotify.com/track/" + url.split(":")[-1]
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 MusiParts"})
    with urllib.request.urlopen(req, timeout=20) as r:
        page = r.read().decode("utf-8", "replace")

    def meta(prop: str) -> str:
        m = re.search(rf'<meta[^>]+property="{prop}"[^>]+content="([^"]*)"', page)
        return html.unescape(m.group(1)) if m else ""

    title = meta("og:title")
    desc = meta("og:description")  # ex. « Artiste · Album · Song · 2020 »
    artist = desc.split("·")[0].strip() if "·" in desc else ""
    if not title:
        m = re.search(r"<title>(.*?)</title>", page, re.S)
        title = html.unescape(m.group(1)).split("|")[0].strip() if m else ""
    query = f"{artist} {title}".strip()
    if not query:
        raise RuntimeError("Impossible de lire le titre depuis le lien Spotify.")
    return query


def _download(url: str, dest_wav: Path, progress: Progress, original: str) -> ImportResult:
    import yt_dlp

    tmp = Path(tempfile.mkdtemp(prefix="musiparts_dl_"))

    def hook(d: dict) -> None:
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            frac = done / total if total else 0.0
            progress(0.05 + 0.8 * frac, f"Téléchargement… {int(frac * 100)} %")

    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(tmp / "audio.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [hook],
        "ffmpeg_location": ffmpeg_exe(),
    }
    progress(0.05, "Connexion…")
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except Exception as exc:  # noqa: BLE001
        if "not a bot" not in str(exc).lower() and "sign in" not in str(exc).lower():
            raise
        # YouTube demande une connexion : on réessaie avec la session d'un navigateur installé
        info = None
        for browser in ("firefox", "edge", "chrome", "brave", "opera", "chromium"):
            from musiparts.core.download import check_cancel

            check_cancel()
            try:
                progress(0.05, f"YouTube demande une connexion : essai avec ta session {browser.capitalize()}…")
                with yt_dlp.YoutubeDL(dict(opts, cookiesfrombrowser=(browser,))) as ydl:
                    info = ydl.extract_info(url, download=True)
                break
            except Exception:  # noqa: BLE001
                continue
        if info is None:
            raise RuntimeError(
                "YouTube bloque le téléchargement et demande d'être connecté. Ouvre YouTube dans Firefox "
                "(connecté à ton compte) puis réessaie, ou télécharge le morceau et dépose le fichier ici.") from exc
    if info and "entries" in info:  # résultat de recherche
        entries = [e for e in info["entries"] if e]
        if not entries:
            raise RuntimeError("Aucun résultat trouvé.")
        info = entries[0]
    files = [p for p in tmp.iterdir() if p.is_file()]
    if not files:
        raise RuntimeError("Le téléchargement n'a produit aucun fichier.")
    progress(0.9, "Conversion…")
    convert_to_wav(files[0], dest_wav)
    for f in files:
        f.unlink(missing_ok=True)
    title = (info or {}).get("title") or "Morceau"
    progress(1.0, "Import terminé")
    return ImportResult(dest_wav, title, original)
