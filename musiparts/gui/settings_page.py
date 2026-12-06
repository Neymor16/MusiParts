"""Page « Paramètres » : dossier des projets, puissance de calcul, apprentissage, signaler un problème."""
from __future__ import annotations

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QPushButton, QScrollArea, QVBoxLayout, QWidget)

from musiparts.core import settings
from musiparts.gui.widgets import label


def _section(title: str) -> tuple[QFrame, QVBoxLayout]:
    f = QFrame()
    f.setObjectName("Card")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(20, 16, 20, 18)
    lay.setSpacing(10)
    lay.addWidget(label(title, "H2"))
    return f, lay


class SettingsPage(QWidget):
    projectsDirChanged = Signal(str)
    shareRequested = Signal()
    reportRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Page")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        host = QWidget()
        scroll.setWidget(host)
        root = QVBoxLayout(host)
        root.setContentsMargins(36, 30, 36, 24)
        root.setSpacing(16)
        root.addWidget(label("Paramètres", "H1"))

        # ---- enregistrement
        card, lay = _section("Enregistrement")
        row = QHBoxLayout()
        self.dir_lab = label("", "")
        self.dir_lab.setWordWrap(True)
        row.addWidget(self.dir_lab, 1)
        change = QPushButton("Changer…")
        change.clicked.connect(self._choose_dir)
        open_btn = QPushButton("Ouvrir")
        open_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self._dir())))
        reset = QPushButton("Par défaut")
        reset.clicked.connect(lambda: self._set_dir(""))
        row.addWidget(change)
        row.addWidget(open_btn)
        row.addWidget(reset)
        lay.addWidget(label("Dossier des morceaux séparés (pistes, partitions, corrections)", "Dim"))
        lay.addLayout(row)
        root.addWidget(card)

        # ---- calcul
        card, lay = _section("Puissance de calcul")
        self.hw_lab = label("", "Dim")
        self.hw_lab.setWordWrap(True)
        lay.addWidget(self.hw_lab)
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.addWidget(label("Calcul sur", ""), 0, 0)
        self.device = QComboBox()
        for k, txt in settings.DEVICES.items():
            self.device.addItem(txt, k)
        self.device.currentIndexChanged.connect(self._device_changed)
        grid.addWidget(self.device, 0, 1)
        grid.addWidget(label("Puissance", ""), 1, 0)
        self.power = QComboBox()
        for k, txt in settings.POWER.items():
            self.power.addItem(txt, k)
        self.power.currentIndexChanged.connect(lambda _i: settings.set("power", self.power.currentData())
                                               or self._show_hw())
        grid.addWidget(self.power, 1, 1)
        grid.setColumnStretch(2, 1)
        lay.addLayout(grid)
        lay.addWidget(label("Les changements s'appliquent au prochain traitement.", "Small"))
        root.addWidget(card)

        # ---- apprentissage
        card, lay = _section("Apprentissage")
        self.local = QCheckBox("Apprendre de mes corrections sur cet ordinateur")
        self.local.setToolTip("Chaque correction est d'abord vérifiée (comparée à l'enregistrement) ; "
                              "seules les corrections confirmées ajustent les modèles.")
        self.local.toggled.connect(lambda v: settings.set("local_learning", bool(v)))
        lay.addWidget(self.local)
        self.share = QCheckBox("Partager mes corrections vérifiées pour améliorer MusiParts pour tous")
        self.share.setToolTip("Seulement des mesures sur les notes corrigées : ni audio, ni titre, ni nom. "
                              "Rien n'est envoyé sans votre clic sur « Envoyer ».")
        self.share.toggled.connect(lambda v: settings.set("share_corrections", bool(v)))
        lay.addWidget(self.share)
        row = QHBoxLayout()
        self.share_btn = QPushButton("Envoyer mes corrections…")
        self.share_btn.clicked.connect(self.shareRequested.emit)
        self.share.toggled.connect(self.share_btn.setEnabled)
        row.addWidget(self.share_btn)
        row.addStretch(1)
        lay.addLayout(row)
        self.learn_lab = label("", "Small", wrap=True)
        lay.addWidget(self.learn_lab)
        root.addWidget(card)

        # ---- aide
        card, lay = _section("Un problème ?")
        lay.addWidget(label("Signalez une erreur ou proposez une idée : le rapport est préparé automatiquement "
                            "(version, matériel, dernière erreur) et s'ouvre sur GitHub.", "Dim", wrap=True))
        row = QHBoxLayout()
        rep = QPushButton("Signaler un problème")
        rep.setObjectName("Primary")
        rep.clicked.connect(self.reportRequested.emit)
        row.addWidget(rep)
        row.addStretch(1)
        lay.addLayout(row)
        root.addWidget(card)
        root.addStretch(1)
        from musiparts import __version__

        foot = label(f'MusiParts {__version__} · gratuit et libre · '
                     '<a href="https://buymeacoffee.com/neymor" style="color:#8b91a5;">'
                     'Soutenir le projet (Buy Me a Coffee)</a>', "Small")
        foot.setOpenExternalLinks(True)
        root.addWidget(foot)
        from PySide6.QtCore import QTimer

        QTimer.singleShot(0, self.refresh)

    # ------------------------------------------------------------------
    def refresh(self) -> None:
        for w in (self.device, self.power, self.local, self.share):
            w.blockSignals(True)
        self.device.setCurrentIndex(max(0, self.device.findData(settings.get("device"))))
        self.power.setCurrentIndex(max(0, self.power.findData(settings.get("power"))))
        self.local.setChecked(bool(settings.get("local_learning")))
        self.share.setChecked(bool(settings.get("share_corrections")))
        self.share_btn.setEnabled(bool(settings.get("share_corrections")))
        for w in (self.device, self.power, self.local, self.share):
            w.blockSignals(False)
        self.dir_lab.setText(self._dir())
        self._show_hw()
        self.learn_lab.setText(self._learn_text())

    def _learn_text(self) -> str:
        from musiparts.core import instruments as I
        from musiparts.core import learning

        try:
            n = len(learning.samples(None))
            models = learning.status()
        except Exception:  # noqa: BLE001
            return ""
        if not n:
            return "Aucune correction vérifiée pour l'instant."
        txt = f"{n} correction(s) vérifiée(s) sur cet ordinateur."
        act = [I.get(m["inst"]).name for m in models if m.get("active")]
        if act:
            txt += " Nettoyage personnalisé actif pour : " + ", ".join(act) + "."
        else:
            txt += f" Le nettoyage personnalisé s'active à partir de {learning.MIN_SAMPLES} corrections " \
                   "par instrument, quand elles sont assez cohérentes."
        return txt

    def _dir(self) -> str:
        from musiparts.paths import default_projects_dir

        return str(default_projects_dir())

    def _choose_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Dossier des morceaux", self._dir())
        if d:
            self._set_dir(d)

    def _set_dir(self, d: str) -> None:
        settings.set("projects_dir", d)
        self.dir_lab.setText(self._dir())
        self.projectsDirChanged.emit(self._dir())

    def _device_changed(self, _i: int) -> None:
        settings.set("device", self.device.currentData())
        self._show_hw()

    def _show_hw(self) -> None:
        try:
            from musiparts.core.separator import compute_device, dml_status

            kind, desc = compute_device()
            txt = f"Utilisé actuellement : {desc}"
            if kind == "cpu" and settings.get("device") != "cpu":
                txt += "\nAucune carte graphique compatible détectée : le calcul se fait sur le processeur."
                self.hw_lab.setToolTip(str(dml_status()))
            self.hw_lab.setText(txt)
        except Exception as exc:  # noqa: BLE001
            self.hw_lab.setText(f"Matériel : inconnu ({exc})")

