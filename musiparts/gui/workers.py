"""Exécution des traitements longs en arrière-plan, sans figer l'interface."""
from __future__ import annotations

import traceback
from typing import Any, Callable

from PySide6.QtCore import QThread, Signal


class Worker(QThread):
    progress = Signal(float, str)
    item = Signal(object)          # résultats intermédiaires (ex. une proposition de correction)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs

    def run(self) -> None:
        try:
            result = self.fn(*self.args, progress=self._progress, emit=self.item.emit, **self.kwargs)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.failed.emit(_friendly(exc))
            return
        self.done.emit(result)

    def _progress(self, p: float, msg: str) -> None:
        self.progress.emit(float(p), msg)


def _friendly(exc: Exception) -> str:
    from musiparts.core.score_errors import ScoreError

    if isinstance(exc, ScoreError):
        return exc.message
    msg = str(exc) or exc.__class__.__name__
    low = msg.lower()
    if "unsupported url" in low:
        return "Ce lien n'est pas pris en charge."
    if "private" in low or "sign in" in low or "login" in low:
        return "Ce contenu est privé ou demande une connexion."
    if "urlopen" in low or "connection" in low or "timed out" in low or "getaddrinfo" in low:
        return "Connexion Internet impossible. Vérifiez votre connexion puis réessayez."
    if "out of memory" in low or "memoryerror" in low:
        return "Mémoire insuffisante. Essayez le mode Rapide ou un morceau plus court."
    return msg[-500:]
