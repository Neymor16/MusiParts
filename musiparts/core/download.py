"""Téléchargement fiable des modèles.

- plusieurs connexions en parallèle (morceaux du fichier) quand le serveur le permet ;
- reprise : les morceaux déjà reçus sont gardés sur le disque (même après fermeture du logiciel) ;
- délai d'attente court : une connexion qui ne reçoit plus rien est relancée au bout de 30 s ;
- nouvelles tentatives avec attente croissante ;
- progression en Mo, vitesse et temps restant ;
- annulation (bouton « Annuler »).
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Callable

CHUNK = 1 << 20
READ_TIMEOUT = 30
CONNECT_TIMEOUT = 20
RETRIES = 8
RETRY_PAUSE = 1.0                # secondes, doublées à chaque échec (30 s au plus)
PARTS = 4
MIN_PARALLEL = 32 << 20          # en dessous, une seule connexion suffit

# progression : (octets reçus, taille totale ou 0, vitesse en octets/s)
DownloadProgress = Callable[[int, int, float], None]


class Cancelled(Exception):
    """L'utilisateur a annulé."""

    def __init__(self, msg: str = "Opération annulée.") -> None:
        super().__init__(msg)


CANCEL = threading.Event()


def check_cancel(stop: threading.Event | None = None) -> None:
    if CANCEL.is_set() or (stop is not None and stop.is_set()):
        raise Cancelled()


def _session():
    import requests

    s = requests.Session()
    s.headers["User-Agent"] = "MusiParts"
    s.headers["Accept-Encoding"] = "identity"   # sinon la taille annoncée est celle du flux compressé
    return s


def _probe(sess, url: str) -> tuple[str, int, bool]:
    """URL finale (après redirections), taille, et si le serveur accepte les plages."""
    r = sess.get(url, stream=True, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT), headers={"Range": "bytes=0-0"},
                 allow_redirects=True)
    try:
        if r.status_code == 206:
            cr = r.headers.get("Content-Range", "")
            size = int(cr.rsplit("/", 1)[-1]) if "/" in cr and not cr.endswith("*") else 0
            return r.url, size, size > 0
        if r.status_code == 200:
            return r.url, int(r.headers.get("Content-Length", 0) or 0), False
        raise RuntimeError(f"Téléchargement impossible ({r.status_code}) : {url}")
    finally:
        r.close()


class _Counter:
    def __init__(self, total: int, cb: DownloadProgress | None) -> None:
        self.total, self.cb = total, cb
        self.done = 0
        self.lock = threading.Lock()
        self.t0 = time.monotonic()
        self.base = 0
        self.samples: list[tuple[float, int]] = []
        self.last_report = 0.0

    def add(self, n: int, initial: bool = False) -> None:
        with self.lock:
            self.done += n
            if initial:
                self.base += n
                return
            now = time.monotonic()
            self.samples.append((now, self.done))
            while len(self.samples) > 2 and now - self.samples[0][0] > 5:   # vitesse sur 5 s glissantes
                self.samples.pop(0)
            if self.cb and now - self.last_report > 0.25:
                self.last_report = now
                t, d = self.samples[0]
                speed = (self.done - d) / (now - t) if now > t else 0.0
                self.cb(self.done, self.total, speed)


def _fetch_range(sess, url: str, part: Path, start: int, end: int | None, counter: _Counter,
                 stop: threading.Event | None = None) -> None:
    """Télécharge [start, end] dans `part`, en reprenant ce qui est déjà sur le disque."""
    import requests

    have = part.stat().st_size if part.exists() else 0
    want = None if end is None else end - start + 1
    if want is not None and have > want:          # morceau incohérent : on recommence
        part.unlink()
        have = 0
    counter.add(have, initial=True)
    attempt = 0
    while want is None or have < want:
        check_cancel(stop)
        headers = {}
        if have or end is not None:
            headers["Range"] = f"bytes={start + have}-" + ("" if end is None else str(end))
        try:
            with sess.get(url, stream=True, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT), headers=headers) as r:
                if r.status_code == 200 and headers.get("Range"):
                    if start + have != 0:     # le serveur ignore la reprise : on repart de zéro
                        counter.add(-have, initial=True)
                        have = 0
                        part.unlink(missing_ok=True)
                elif r.status_code not in (200, 206):
                    raise RuntimeError(f"réponse {r.status_code}")
                mode = "ab" if have else "wb"
                with open(part, mode) as f:
                    for chunk in r.iter_content(64 * 1024):
                        check_cancel(stop)
                        if not chunk:
                            continue
                        if want is not None and have + len(chunk) > want:
                            chunk = chunk[: want - have]
                        f.write(chunk)
                        have += len(chunk)
                        counter.add(len(chunk))
                        attempt = 0           # ça avance : on remet le compteur d'échecs à zéro
                        if want is not None and have >= want:
                            break
            if want is None:
                return
        except Cancelled:
            raise
        except (requests.RequestException, OSError, RuntimeError) as exc:
            attempt += 1
            if attempt > RETRIES:
                raise RuntimeError(f"Le téléchargement n'avance plus ({exc}).") from exc
            for _ in range(int(min(30, RETRY_PAUSE * 2 ** attempt) * 4)):
                check_cancel(stop)
                time.sleep(0.25)


def download(url: str, dest: Path, progress: DownloadProgress | None = None, parts: int = PARTS) -> Path:
    """Télécharge `url` vers `dest` (écrit à côté puis renomme : jamais de fichier tronqué)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sess = _session()
    attempt = 0
    while True:
        check_cancel()
        try:
            final, size, ranges = _probe(sess, url)
            break
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            attempt += 1
            if attempt > 3:
                raise RuntimeError(f"Impossible de joindre le serveur du modèle ({exc}).") from exc
            time.sleep(2 * attempt)
    counter = _Counter(size, progress)
    n = parts if ranges and size >= MIN_PARALLEL else 1
    stem = dest.name + ".part"
    # Les morceaux d'un précédent essai avec un autre découpage ne servent plus
    for old in dest.parent.glob(stem + "*"):
        if not old.name.startswith(f"{stem}{n}-") and not (n == 1 and old.name == stem):
            old.unlink(missing_ok=True)
    if n == 1:
        part = dest.parent / stem
        if not ranges and part.exists():
            part.unlink()
        _fetch_range(sess, final, part, 0, size - 1 if ranges else None, counter)
        files = [part]
    else:
        bounds = [(i * size // n, (i + 1) * size // n - 1) for i in range(n)]
        files = [dest.parent / f"{stem}{n}-{i}" for i in range(n)]
        errors: list[BaseException] = []
        stop = threading.Event()

        def worker(i: int) -> None:
            try:
                _fetch_range(_session(), final, files[i], bounds[i][0], bounds[i][1], counter, stop)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                stop.set()            # un morceau échoue : on arrête les autres (ils reprendront)

        threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            real = [e for e in errors if not isinstance(e, Cancelled)]
            raise real[0] if real else Cancelled()
    if size and sum(f.stat().st_size for f in files) != size:
        raise RuntimeError("Téléchargement incomplet. Réessayez : il reprendra où il s'est arrêté.")
    tmp = dest.parent / (dest.name + ".assemble")
    if len(files) == 1:
        os.replace(files[0], tmp)
    else:
        with open(tmp, "wb") as out:
            for f in files:
                with open(f, "rb") as src:
                    while True:
                        b = src.read(CHUNK * 8)
                        if not b:
                            break
                        out.write(b)
        for f in files:
            f.unlink(missing_ok=True)
    os.replace(tmp, dest)
    if progress:
        progress(size or dest.stat().st_size, size or dest.stat().st_size, 0.0)
    return dest


def fmt_progress(name: str, done: int, total: int, speed: float) -> str:
    mo = 1 << 20
    msg = f"Téléchargement du modèle {name} (une seule fois) : {done / mo:.0f}"
    msg += f" / {total / mo:.0f} Mo" if total else " Mo"
    if speed > 0:
        msg += f" · {speed / mo:.1f} Mo/s".replace(".", ",")
        if total and total > done:
            left = (total - done) / speed
            msg += f" · reste {int(left // 60)} min {int(left % 60):02d} s" if left >= 60 else f" · reste {int(left)} s"
    return msg
