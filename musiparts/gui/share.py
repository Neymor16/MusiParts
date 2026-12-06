"""Partage volontaire des corrections vérifiées (pour réentraîner les modèles communs)."""
from __future__ import annotations

import time
from collections import Counter

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog, QHBoxLayout, QPushButton, QVBoxLayout

from musiparts.gui.widgets import label


def _summary(rows: list[dict]) -> str:
    from musiparts.core import instruments as I

    by = Counter(r.get("inst", "?") for r in rows)
    parts = []
    for inst, n in by.most_common():
        try:
            name = I.get(inst).name
        except Exception:  # noqa: BLE001
            name = inst
        parts.append(f"{name} : {n}")
    return " · ".join(parts)


def share_dialog(parent, log=None) -> None:
    from musiparts.core import learning, report

    rows = learning.samples(None)
    dlg = QDialog(parent)
    dlg.setWindowTitle("Envoyer mes corrections")
    dlg.setMinimumWidth(560)
    lay = QVBoxLayout(dlg)
    lay.setSpacing(12)
    lay.addWidget(label("Aider à améliorer MusiParts", "H2"))
    if not rows:
        lay.addWidget(label("Aucune correction vérifiée pour l'instant. Corrigez des notes dans l'onglet "
                            "« Modifier les notes » ou validez des passages : MusiParts garde celles que "
                            "l'enregistrement confirme.", "", wrap=True))
        ok = QPushButton("Fermer")
        ok.clicked.connect(dlg.accept)
        lay.addWidget(ok)
        dlg.exec()
        return
    lay.addWidget(label(f"{len(rows)} correction(s) vérifiée(s) prête(s) à partager ({_summary(rows)}).",
                        "", wrap=True))
    lay.addWidget(label(
        "Ce qui est envoyé : seulement des mesures sur les notes (hauteur, durée, force du son…) et "
        "l'instrument. Aucun fichier audio, aucun titre de morceau, aucun nom.\n\n"
        "Comment : un fichier .zip est créé, puis la page GitHub du projet s'ouvre. Il suffit de glisser "
        "le fichier dans le message et de cliquer sur « Submit new issue » (un compte GitHub gratuit est "
        "nécessaire). Les corrections reçues servent à réentraîner les modèles de la version suivante.",
        "Small", wrap=True))
    row = QHBoxLayout()
    row.addStretch(1)
    cancel = QPushButton("Annuler")
    cancel.clicked.connect(dlg.reject)
    go = QPushButton("Créer le fichier et ouvrir GitHub")
    go.setObjectName("Primary")
    go.clicked.connect(dlg.accept)
    row.addWidget(cancel)
    row.addWidget(go)
    lay.addLayout(row)
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return
    folder = learning._dir() / "partage"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"musiparts-corrections-{time.strftime('%Y%m%d-%H%M')}.zip"
    _, n = learning.export_shared(dest)
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
    QDesktopServices.openUrl(QUrl(report.share_url(f"{n} corrections · {_summary(rows)}")))
