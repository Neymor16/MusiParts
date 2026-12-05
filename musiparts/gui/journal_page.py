"""Page « Journal » : erreurs signalées, réglages appris, export pour amélioration."""
from __future__ import annotations

import json
import time
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QFileDialog, QGridLayout, QHBoxLayout, QHeaderView, QMessageBox, QPushButton,
                               QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from musiparts.core.feedback import SEPARATION_ERRORS, TRANSCRIPTION_ERRORS, FeedbackLog
from musiparts.core.project import stem_label
from musiparts.core.separator import STRATEGIES
from musiparts.gui.widgets import card, label

PREF_NAMES = {
    "onset": "seuil d'attaque", "frame": "seuil de tenue", "min_ms": "durée min. (ms)",
    "mono": "une note à la fois", "grid": "grille rythmique",
}


def _pref_text(key: str, value) -> tuple[str, str]:
    from musiparts.core import instruments as I

    parts = key.split(".")
    if parts[0] == "rename" and isinstance(value, dict):
        return (f"Renommages de « {I.get(parts[1]).name} »",
                ", ".join(f"{I.get(k).name} ×{n}" for k, n in value.items()))
    if parts[0] == "doubt":
        return f"Seuil des zones douteuses ({'séparation' if parts[1] == 'separation' else 'partition'})", f"{float(value):.2f}"
    if key == "tempo.double":
        return "Tendance à doubler le tempo détecté", f"{float(value):.2f}"
    if key == "last_manual_selection":
        return "Dernier choix d'instruments (mode manuel)", ", ".join(I.get(k).name for k in value)
    if parts[0] == "tr" and len(parts) == 3:
        return f"Partition · {I.get(parts[1]).name} · {PREF_NAMES.get(parts[2], parts[2])}", f"{float(value):.2f}"
    if parts[0] == "antileak" and len(parts) == 3:
        return f"Anti-fuite · {stem_label(parts[1])} ← {stem_label(parts[2])}", f"force {float(value):.2f}"
    return key, str(value)


class JournalPage(QWidget):
    def __init__(self, log: FeedbackLog, parent=None):
        super().__init__(parent)
        self.setObjectName("Page")
        self.log = log
        root = QVBoxLayout(self)
        root.setContentsMargins(36, 30, 36, 20)
        root.setSpacing(14)
        top = QHBoxLayout()
        t = QVBoxLayout()
        t.addWidget(label("Journal d'apprentissage", "H1"))
        t.addWidget(label("Chaque erreur signalée est gardée ici. MusiParts s'en sert pour proposer d'abord les "
                          "corrections qui marchent et ajuster ses réglages. Exporte le journal pour qu'il serve "
                          "à améliorer le logiciel lui-même.", "Dim", wrap=True))
        top.addLayout(t, 1)
        exp = QPushButton("Exporter le journal (.zip)")
        exp.setObjectName("Primary")
        exp.clicked.connect(self._export)
        top.addWidget(exp)
        root.addLayout(top)

        self.stats_grid = QGridLayout()
        self.stat_labels = {}
        for i, (k, txt) in enumerate((("sep_total", "Erreurs de séparation"), ("sep_fixed", "corrigées"),
                                      ("tr_total", "Erreurs de partition"), ("tr_fixed", "corrigées"),
                                      ("reviews", "Zones douteuses vérifiées"), ("renames", "Pistes renommées"),
                                      ("edits", "Modifications à la main"))):
            c = card()
            lay = QVBoxLayout(c)
            v = label("0", "Stat")
            lay.addWidget(v)
            lay.addWidget(label(txt, "Dim"))
            self.stat_labels[k] = v
            self.stats_grid.addWidget(c, 0, i)
        root.addLayout(self.stats_grid)

        tabs = QTabWidget()
        self.sep_table = self._table(["Date", "Piste", "Problème", "Zone", "Correction gardée"])
        self.tr_table = self._table(["Date", "Piste", "Problème", "Zone", "Correction gardée"])
        self.pref_table = self._table(["Réglage appris", "Valeur"])
        self.rev_table = self._table(["Date", "Type", "Piste", "Zone", "Doute", "Verdict"])
        self.ren_table = self._table(["Date", "Piste", "Reconnu comme", "Corrigé en"])
        tabs.addTab(self.sep_table, "Séparation")
        tabs.addTab(self.tr_table, "Partitions")
        tabs.addTab(self.rev_table, "Vérifications")
        tabs.addTab(self.ren_table, "Renommages")
        tabs.addTab(self.pref_table, "Réglages appris")
        root.addWidget(tabs, 1)

    def _table(self, headers):
        t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.verticalHeader().setVisible(False)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        return t

    def refresh(self) -> None:
        st = self.log.stats()
        for k, v in st.items():
            if k in self.stat_labels:
                self.stat_labels[k].setText(str(v))

        def fill(table, rows):
            table.setRowCount(len(rows))
            for r, vals in enumerate(rows):
                for c, v in enumerate(vals):
                    table.setItem(r, c, QTableWidgetItem(str(v)))

        def chosen(js, names=None):
            if not js:
                return "—"
            try:
                v = json.loads(js)
            except json.JSONDecodeError:
                return js
            if isinstance(v, dict):
                v = v.get("strategy")
            if not v:
                return "aucune ne convenait"
            return (names or {}).get(v, v)

        fill(self.sep_table, [(time.strftime("%d/%m %H:%M", time.localtime(r["ts"])), stem_label(r["stem"]),
                               SEPARATION_ERRORS.get(r["error_type"], r["error_type"]),
                               f"{r['start']:.1f}–{r['end']:.1f} s", chosen(r["chosen"], STRATEGIES))
                              for r in self.log.rows("separation_flags")])
        fill(self.tr_table, [(time.strftime("%d/%m %H:%M", time.localtime(r["ts"])), stem_label(r["stem"]),
                              TRANSCRIPTION_ERRORS.get(r["error_type"], r["error_type"]),
                              f"{r['start']:.1f}–{r['end']:.1f} s", chosen(r["chosen"]))
                             for r in self.log.rows("transcription_flags")])
        fill(self.pref_table, [_pref_text(r["key"], json.loads(r["value"])) for r in self.log.rows("preferences")])
        from musiparts.core import instruments as I

        fill(self.rev_table, [(time.strftime("%d/%m %H:%M", time.localtime(r["ts"])),
                               "Séparation" if r["kind"] == "separation" else "Partition", stem_label(r["stem"]),
                               f"{r['start']:.1f}–{r['end']:.1f} s", f"{int((r['score'] or 0) * 100)} %",
                               "c'était juste" if r["verdict"] == "ok" else "corrigé")
                              for r in self.log.rows("reviews")])
        fill(self.ren_table, [(time.strftime("%d/%m %H:%M", time.localtime(r["ts"])), r["old_name"] or r["stem"],
                               I.get(r["old_instrument"]).name, r["new_name"] or I.get(r["new_instrument"]).name)
                              for r in self.log.rows("renames")])

    def _export(self) -> None:
        default = str(Path.home() / f"MusiParts_journal_{time.strftime('%Y%m%d')}.zip")
        path, _ = QFileDialog.getSaveFileName(self, "Exporter le journal", default, "Archive zip (*.zip)")
        if not path:
            return
        self.log.export(Path(path))
        QMessageBox.information(self, "Journal exporté",
                                f"Journal enregistré :\n{path}\n\nEnvoie ce fichier à Claude pour analyser les "
                                "erreurs récurrentes et améliorer MusiParts.")
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).parent)))
