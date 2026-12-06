"""Fenêtres de signalement : décrire l'erreur, comparer les corrections proposées, garder la meilleure."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
                               QProgressBar, QPushButton, QRadioButton, QScrollArea, QStackedWidget,
                               QVBoxLayout, QWidget)

from musiparts.core import audio
from musiparts.core.audio import SR
from musiparts.core.feedback import SEPARATION_ERRORS, TRANSCRIPTION_ERRORS, FeedbackLog
from musiparts.core.project import Project, stem_label
from musiparts.core.separator import STRATEGIES_FOR_ERROR, Candidate, SeparationEngine
from musiparts.gui.widgets import fmt_time, label
from musiparts.gui.workers import Worker


class _ChoiceCard(QFrame):
    listen = Signal(object)
    keep = Signal(object)

    def __init__(self, title: str, subtitle: str, payload, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.payload = payload
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        txt = QVBoxLayout()
        t = label(title, "H2", wrap=True)
        t.setMinimumWidth(120)
        txt.addWidget(t)
        if subtitle:
            txt.addWidget(label(subtitle, "Small", wrap=True))
        lay.addLayout(txt, 1)
        b1 = QPushButton("▶ Écouter")
        b1.clicked.connect(lambda: self.listen.emit(self.payload))
        b2 = QPushButton("✓ Garder")
        b2.setObjectName("Primary")
        b2.clicked.connect(lambda: self.keep.emit(self.payload))
        lay.addWidget(b1)
        lay.addWidget(b2)


class _FlagDialogBase(QDialog):
    def __init__(self, title: str, intro: str, errors: dict[str, str], parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(760, 580)
        self.stack = QStackedWidget()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 20)
        outer.addWidget(self.stack)

        # --- étape 1 : décrire l'erreur
        p1 = QWidget()
        l1 = QVBoxLayout(p1)
        l1.setSpacing(10)
        l1.addWidget(label(title, "H1"))
        l1.addWidget(label(intro, "Dim", wrap=True))
        l1.addWidget(label("Quel est le problème ?", "H2"))
        self.err_group = QButtonGroup(self)
        for i, (k, txt) in enumerate(errors.items()):
            rb = QRadioButton(txt)
            rb.setProperty("key", k)
            self.err_group.addButton(rb, i)
            l1.addWidget(rb)
            if i == 0:
                rb.setChecked(True)
        self.extra_box = QVBoxLayout()
        l1.addLayout(self.extra_box)
        self.comment = QLineEdit()
        self.comment.setPlaceholderText("Commentaire (facultatif)")
        l1.addWidget(self.comment)
        l1.addStretch(1)
        row = QHBoxLayout()
        row.addStretch(1)
        cancel = QPushButton("Annuler")
        cancel.clicked.connect(self.reject)
        self.search_btn = QPushButton("Chercher des corrections")
        self.search_btn.setObjectName("Primary")
        self.search_btn.clicked.connect(self._search)
        self.err_group.buttonToggled.connect(self._update_button)
        row.addWidget(cancel)
        row.addWidget(self.search_btn)
        l1.addLayout(row)
        self.stack.addWidget(p1)

        # --- étape 2 : comparer les propositions
        p2 = QWidget()
        l2 = QVBoxLayout(p2)
        l2.setSpacing(10)
        l2.addWidget(label("Propositions de correction", "H1"))
        l2.addWidget(label("Écoutez chaque proposition puis gardez la meilleure.", "Dim", wrap=True))
        self.status = label("", "Small")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        l2.addWidget(self.status)
        l2.addWidget(self.bar)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        host = QWidget()
        self.cards = QVBoxLayout(host)
        self.cards.setSpacing(8)
        self.cards.addStretch(1)
        scroll.setWidget(host)
        l2.addWidget(scroll, 1)
        row2 = QHBoxLayout()
        self.orig_btn = QPushButton("▶ Écouter l'original")
        self.orig_btn.clicked.connect(self._listen_original)
        self.stop_btn = QPushButton("■ Stop")
        self.stop_btn.clicked.connect(self._stop)
        none = QPushButton("Aucune ne convient")
        none.clicked.connect(self._none)
        row2.addWidget(self.orig_btn)
        row2.addWidget(self.stop_btn)
        row2.addStretch(1)
        row2.addWidget(none)
        l2.addLayout(row2)
        self.stack.addWidget(p2)
        self.worker: Worker | None = None
        self.chosen = None

    def _update_button(self, *_a) -> None:
        e = self.error_type()
        self.search_btn.setText({"mixed": "Diviser la piste…", "rename": "Renommer la piste…"}.get(
            e, "Chercher des corrections"))

    def error_type(self) -> str:
        b = self.err_group.checkedButton()
        return b.property("key") if b else ""

    def add_card(self, title: str, subtitle: str, payload) -> None:
        c = _ChoiceCard(title, subtitle, payload)
        c.listen.connect(self._listen)
        c.keep.connect(self._keep)
        self.cards.insertWidget(self.cards.count() - 1, c)

    def _on_progress(self, p: float, msg: str) -> None:
        self.bar.setValue(int(p * 1000))
        if msg:
            self.status.setText(msg)

    # à implémenter
    def _search(self) -> None: ...
    def _listen(self, payload) -> None: ...
    def _listen_original(self) -> None: ...
    def _stop(self) -> None: ...
    def _keep(self, payload) -> None: ...
    def _none(self) -> None: ...

    def done(self, r: int) -> None:  # noqa: D401
        self._stop()
        if self.worker and self.worker.isRunning():
            self.worker.requestInterruption()
            self.worker.wait(100)
        super().done(r)


# ---------------------------------------------------------------------- séparation
class SeparationFlagDialog(_FlagDialogBase):
    def __init__(self, project: Project, stem: str, start: float, end: float, engine: SeparationEngine,
                 log: FeedbackLog, player, parent=None):
        super().__init__(f"Signaler une erreur · {project.stems[stem].label}",
                         f"Zone sélectionnée : {fmt_time(start)} → {fmt_time(end)}.", SEPARATION_ERRORS, parent)
        self.project, self.stem, self.start, self.end = project, stem, start, end
        self.engine, self.log, self.player = engine, log, player
        self.flag_id: int | None = None
        self.special: str | None = None
        self._saved = (set(player.solo), player.loop)

        self.related_label = label("Quelle autre piste s'entend dedans ?", "H2")
        self.related = QComboBox()
        for k in project.visible():
            if k != stem:
                self.related.addItem(project.stems[k].label, k)
        self.extra_box.addWidget(self.related_label)
        self.extra_box.addWidget(self.related)
        self.err_group.buttonToggled.connect(self._update_related)
        self._update_related()

    def _update_related(self, *_a) -> None:
        e = self.error_type()
        need = e in ("leak", "wrong_instrument")
        self.related_label.setVisible(need)
        self.related.setVisible(need)
        self.related_label.setText("Quelle autre piste s'entend dedans ?" if e == "leak"
                                   else "À quelle piste appartient ce passage ?")

    def _search(self) -> None:
        err = self.error_type()
        if err in ("mixed", "rename"):          # traités par des fenêtres dédiées
            self.special = err
            self.accept()
            return
        related = self.related.currentData() if err in ("leak", "wrong_instrument") else None
        strategies = self.log.ranked_strategies(self.stem, err, STRATEGIES_FOR_ERROR[err])
        key = f"antileak.{self.stem}.{related}"
        s = float(self.log.get_pref(key, 1.0))
        strengths = (round(s * 2, 2), round(s * 8, 2))     # deux forces nettement différentes à l'écoute
        self.flag_id = self.log.add_separation_flag(
            project=self.project.title, stem=self.stem, start=self.start, end=self.end, error_type=err,
            related_stem=related or "", comment=self.comment.text(), model=self.project.stems[self.stem].model,
            candidates=strategies)
        self._save_clip()
        self.stack.setCurrentIndex(1)
        self.status.setText("Calcul des propositions…")
        self.worker = Worker(lambda progress, emit: self.engine.candidates(
            self.project, self.stem, err, self.start, self.end, related, strategies,
            antileak_strengths=strengths, progress=progress, on_candidate=emit))
        self.worker.progress.connect(self._on_progress)
        self.worker.item.connect(self._on_candidate)
        self.worker.done.connect(lambda res: self._finished(len(res)))
        self.worker.failed.connect(lambda m: self.status.setText(f"Erreur : {m}"))
        self.worker.start()

    def _save_clip(self) -> None:
        try:
            d = self.log.clips_dir / f"sep_{self.flag_id}"
            s, e = int(self.start * SR), int(self.end * SR)
            audio.save(d / "melange.flac", audio.load(self.project.source_wav)[s:e])
            audio.save(d / f"{self.stem}.flac", self.player.tracks[self.stem][s:e])
        except Exception:  # l'extrait est un bonus : on n'empêche pas la correction
            pass

    def _finished(self, n: int) -> None:
        self.bar.setValue(1000)
        self.status.setText(f"{n} proposition(s)"
                            if n else "Aucune proposition n'a pu être calculée pour cette zone.")

    def _on_candidate(self, c: Candidate) -> None:
        touched = ", ".join(self.project.stems[k].label if k in self.project.stems else stem_label(k)
                            for k in c.changes)
        self.add_card(c.label, f"Pistes modifiées : {touched}", c)

    def _loop_region(self) -> None:
        self.player.solo = {self.stem}
        self.player.set_loop(self.start, self.end)
        self.player.seek(self.start)
        self.player.play()

    def _listen(self, c: Candidate) -> None:
        self.player.preview = {k: (c.start, seg) for k, seg in c.changes.items()}
        self._loop_region()

    def _listen_original(self) -> None:
        self.player.preview = {}
        self._loop_region()

    def _stop(self) -> None:
        self.player.pause()
        self.player.preview = {}
        self.player.solo, self.player.loop = self._saved

    def _keep(self, c: Candidate) -> None:
        self.chosen = c
        self.log.resolve_separation_flag(self.flag_id, c.strategy, c.params)
        if c.strategy == "antileak":
            self.log.learn_value(f"antileak.{self.stem}.{c.params.get('related')}", c.params["strength"], default=1.0)
        self.accept()

    def _none(self) -> None:
        if self.flag_id:
            self.log.resolve_separation_flag(self.flag_id, None)
        self.reject()


# ---------------------------------------------------------------------- transcription
class TranscriptionFlagDialog(_FlagDialogBase):
    previewNotes = Signal(list)

    def __init__(self, project: Project, tr, start: float, end: float, log: FeedbackLog, player,
                 synth_fn, parent=None):
        super().__init__(f"Signaler une erreur de partition · "
                         f"{project.stems[tr.stem].label if tr.stem in project.stems else stem_label(tr.stem)}",
                         f"Zone sélectionnée : {fmt_time(start)} → {fmt_time(end)}.", TRANSCRIPTION_ERRORS, parent)
        self.project, self.tr, self.start, self.end = project, tr, start, end
        self.log, self.player, self.synth_fn = log, player, synth_fn
        self.flag_id: int | None = None
        self._saved = (set(player.solo), player.loop)

    def _search(self) -> None:
        from dataclasses import asdict

        from musiparts.core.transcriber import retranscribe_region, variants_for

        err = self.error_type()
        before = [n for n in self.tr.notes if self.start <= n[0] < self.end]
        self.flag_id = self.log.add_transcription_flag(
            project=self.project.title, stem=self.tr.stem, instrument=self.tr.stem, start=self.start,
            end=self.end, error_type=err, comment=self.comment.text(), params_before=asdict(self.tr.params),
            notes_before=len(before))
        self.stack.setCurrentIndex(1)
        variants = variants_for(err, self.tr.params, self.tr.inst == "drums")

        def job(progress, emit):
            out = []
            for i, (lab, params, octave) in enumerate(variants):
                progress(i / max(1, len(variants)), f"Calcul : {lab}…")
                notes = retranscribe_region(self.project, self.tr, self.start, self.end, params, octave)
                item = (lab, params, octave, notes)
                emit(item)
                out.append(item)
            progress(1.0, f"{len(out)} proposition(s)")
            return out

        self.worker = Worker(job)
        self.worker.progress.connect(self._on_progress)
        self.worker.item.connect(self._on_variant)
        self.worker.done.connect(lambda res: self.status.setText(
            f"{len(res)} proposition(s). « Écouter » joue la piste avec les notes proposées en surimpression."
            if res else "Aucune proposition pour ce type d'erreur."))
        self.worker.failed.connect(lambda m: self.status.setText(f"Erreur : {m}"))
        self.worker.start()

    def _on_variant(self, item) -> None:
        lab, params, octave, notes = item
        inside = [n for n in notes if self.start <= n[0] < self.end]
        before = [n for n in self.tr.notes if self.start <= n[0] < self.end]
        global_note = " (s'applique à toute la partition)" if lab.startswith(("Grille", "Tempo")) else ""
        self.add_card(lab, f"{len(before)} → {len(inside)} notes dans la zone{global_note}", item)

    def _listen(self, item) -> None:
        notes = item[3]
        self.previewNotes.emit(notes)
        s = int(self.start * SR)
        seg = self.synth_fn([n for n in notes if self.start <= n[0] < self.end], s, int(self.end * SR))
        self.player.preview = {"__notes__": (s, seg)}
        self.player.solo = set()
        self.player.set_loop(self.start, self.end)
        self.player.seek(self.start)
        self.player.play()

    def _listen_original(self) -> None:
        self.previewNotes.emit([])
        self.player.preview = {}
        self.player.solo = set()
        self.player.set_loop(self.start, self.end)
        self.player.seek(self.start)
        self.player.play()

    def _stop(self) -> None:
        self.player.pause()
        self.player.preview = {}
        self.player.solo, self.player.loop = self._saved
        self.previewNotes.emit([])

    def _keep(self, item) -> None:
        from dataclasses import asdict

        from musiparts.core.transcriber import learn_from_choice

        lab, params, octave, notes = item
        self.chosen = item
        inside = [n for n in notes if self.start <= n[0] < self.end]
        self.log.resolve_transcription_flag(self.flag_id, lab, asdict(params), len(inside))
        learn_from_choice(self.log, self.tr.inst, self.error_type(), params)
        self.accept()

    def _none(self) -> None:
        if self.flag_id:
            self.log.resolve_transcription_flag(self.flag_id, None, None)
        self.reject()


# ---------------------------------------------------------------------- choix des instruments (mode manuel)
def _instrument_combo(selected: str = "other", include_other: bool = True) -> QComboBox:
    from musiparts.core import instruments as I

    cb = QComboBox()
    for group, keys in I.GROUPS:
        for k in keys:
            cb.addItem(f"{I.get(k).name}   ·   {group.lower()}", k)
    if include_other:
        cb.addItem(I.get("other").name, "other")
    i = cb.findData(selected)
    cb.setCurrentIndex(max(0, i))
    return cb


class QualityOptionsDialog(QDialog):
    """Haute qualité : détection automatique ou instruments choisis, et nombre de pistes voulu (obligatoire)."""

    def __init__(self, last_target: int = 0, last_manual: bool = False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Séparation haute qualité")
        self.setMinimumWidth(640)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(26, 22, 26, 20)
        lay.setSpacing(10)
        lay.addWidget(label("Séparation haute qualité", "H1"))

        lay.addSpacing(6)
        lay.addWidget(label("Instruments", "H2"))
        self.auto = QRadioButton("Détection automatique (recommandé)")
        self.manual = QRadioButton("Je choisis les instruments")
        grp = QButtonGroup(self)
        grp.addButton(self.auto)
        grp.addButton(self.manual)
        (self.manual if last_manual else self.auto).setChecked(True)
        lay.addWidget(self.auto)
        lay.addWidget(self.manual)

        lay.addSpacing(10)
        lay.addWidget(label("Nombre de pistes", "H2"))
        row = QHBoxLayout()
        row.setSpacing(4)
        self.count_group = QButtonGroup(self)
        self.count_group.setExclusive(True)
        for n in range(2, 17):
            b = QPushButton(str(n))
            b.setObjectName("Tool")
            b.setCheckable(True)
            b.setFixedSize(34, 32)
            b.setChecked(n == last_target)
            self.count_group.addButton(b, n)
            row.addWidget(b)
        row.addStretch(1)
        self.count_group.idToggled.connect(self._update)
        lay.addLayout(row)
        note = label("MusiParts ne crée pas plus de pistes qu'il ne reconnaît d'instruments distincts : "
                     "si le morceau en contient moins, vous obtiendrez moins de pistes que demandé.",
                     "Small", wrap=True)
        lay.addWidget(note)

        lay.addSpacing(12)
        btns = QHBoxLayout()
        btns.addStretch(1)
        cancel = QPushButton("Annuler")
        cancel.clicked.connect(self.reject)
        self.ok = QPushButton("Continuer")
        self.ok.setObjectName("Primary")
        self.ok.clicked.connect(self.accept)
        btns.addWidget(cancel)
        btns.addWidget(self.ok)
        lay.addLayout(btns)
        self._update()

    def _update(self, *_a) -> None:
        ok = self.count_group.checkedId() >= 2
        self.ok.setEnabled(ok)
        self.ok.setToolTip("" if ok else "Choisissez le nombre de pistes")

    def values(self) -> tuple[bool, int]:
        """(choix manuel des instruments, nombre de pistes)"""
        return self.manual.isChecked(), int(self.count_group.checkedId())


class InstrumentPickerDialog(QDialog):
    """Mode manuel : l'utilisateur coche les instruments présents (pré-cochés par la reconnaissance)."""

    def __init__(self, detected: dict, suggested: list[str], parent=None):
        from PySide6.QtWidgets import QCheckBox, QGridLayout

        from musiparts.core import instruments as I

        super().__init__(parent)
        self.setWindowTitle("Instruments présents")
        self.setMinimumSize(1000, 520)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.addWidget(label("Quels instruments jouent dans ce morceau ?", "H1"))
        lay.addWidget(label("Les instruments reconnus sont cochés (★). Ce qui n'est pas coché rejoint « Autres ».",
                            "Dim", wrap=True))
        grid = QGridLayout()
        grid.setHorizontalSpacing(24)
        self.boxes: dict[str, QCheckBox] = {}
        for col, (group, keys) in enumerate(I.GROUPS):
            grid.addWidget(label(group, "H2"), 0, col)
            for row, k in enumerate(keys, start=1):
                score = detected.get(k, 0.0)
                star = "  ★" if k in suggested and k not in ("vocals", "drums", "bass", "guitar", "piano") else ""
                if k in ("vocals", "drums", "bass", "guitar", "piano") and k in suggested and score >= I.get(k).threshold * 0.4:
                    star = "  ★"
                cb = QCheckBox(I.get(k).name + star)
                cb.setChecked(k in suggested)
                cb.setToolTip(f"Indice de reconnaissance : {int(score * 100)} / 100")
                grid.addWidget(cb, row, col)
                self.boxes[k] = cb
        lay.addLayout(grid)
        lay.addStretch(1)
        row = QHBoxLayout()
        none = QPushButton("Tout décocher")
        none.clicked.connect(lambda: [b.setChecked(False) for b in self.boxes.values()])
        row.addWidget(none)
        row.addStretch(1)
        cancel = QPushButton("Annuler")
        cancel.clicked.connect(self.reject)
        ok = QPushButton("Séparer avec ces instruments")
        ok.setObjectName("Primary")
        ok.clicked.connect(self.accept)
        row.addWidget(cancel)
        row.addWidget(ok)
        lay.addLayout(row)

    def selected(self) -> list[str]:
        return [k for k, b in self.boxes.items() if b.isChecked()]


class RenameDialog(QDialog):
    """« Ce n'est pas le bon instrument » : choisir l'instrument réel et, si on veut, un nom libre."""

    def __init__(self, stem, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Renommer la piste")
        self.setMinimumWidth(520)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.addWidget(label(f"Quel instrument est vraiment dans « {stem.label} » ?", "H2"))
        lay.addWidget(label("L'instrument règle aussi la partition (clé, transposition, une note à la fois…). "
                            "Ta correction est enregistrée : si la même confusion revient souvent, "
                            "MusiParts proposera directement le bon nom.", "Dim", wrap=True))
        self.combo = _instrument_combo(stem.inst)
        lay.addWidget(self.combo)
        self.name = QLineEdit(stem.name)
        self.name.setPlaceholderText("Nom affiché (facultatif), ex. « Violon solo »")
        lay.addWidget(self.name)
        row = QHBoxLayout()
        row.addStretch(1)
        cancel = QPushButton("Annuler")
        cancel.clicked.connect(self.reject)
        ok = QPushButton("Enregistrer")
        ok.setObjectName("Primary")
        ok.clicked.connect(self.accept)
        row.addWidget(cancel)
        row.addWidget(ok)
        lay.addLayout(row)

    def result_values(self) -> tuple[str, str]:
        return self.combo.currentData(), self.name.text()


class SplitDialog(QDialog):
    """« Des instruments sont mélangés » : diviser une piste en partie grave et partie aiguë."""

    def __init__(self, project: Project, key: str, player, parent=None):
        from PySide6.QtWidgets import QSpinBox

        super().__init__(parent)
        self.project, self.key, self.player = project, key, player
        self.parts = None
        self.worker: Worker | None = None
        self._saved = (set(player.solo), player.loop)
        st = project.stems[key]
        self.setWindowTitle(f"Diviser · {st.label}")
        self.setMinimumSize(620, 460)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.addWidget(label(f"Diviser « {st.label} »", "H1"))
        lay.addWidget(label("Les notes graves vont dans une piste, les notes aiguës dans l'autre (idéal pour "
                            "violoncelle + violon, basse + guitare, main gauche + main droite…). Ce qui n'est pas une "
                            "note (souffle, bruits) reste dans « Autres ».", "Dim", wrap=True))
        g = QHBoxLayout()
        lv, hv = QVBoxLayout(), QVBoxLayout()
        lv.addWidget(label("Partie grave", "H2"))
        self.low = _instrument_combo("cello")
        lv.addWidget(self.low)
        hv.addWidget(label("Partie aiguë", "H2"))
        self.high = _instrument_combo("violin")
        hv.addWidget(self.high)
        g.addLayout(lv)
        g.addLayout(hv)
        lay.addLayout(g)
        r = QHBoxLayout()
        r.addWidget(label("Limite entre grave et aigu (note MIDI, 60 = do central) :", "Dim"))
        self.cut = QSpinBox()
        self.cut.setRange(0, 127)
        self.cut.setSpecialValueText("auto")
        self.cut.setValue(0)
        r.addWidget(self.cut)
        r.addStretch(1)
        lay.addLayout(r)
        self.status = label("", "Small")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setVisible(False)
        lay.addWidget(self.status)
        lay.addWidget(self.bar)
        lr = QHBoxLayout()
        self.listen_btns = []
        for txt, part in (("▶ Grave", "low"), ("▶ Aigu", "high"), ("▶ Reste", "rest")):
            b = QPushButton(txt)
            b.setEnabled(False)
            b.clicked.connect(lambda _=False, p=part: self._listen(p))
            lr.addWidget(b)
            self.listen_btns.append(b)
        stop = QPushButton("■ Stop")
        stop.clicked.connect(self._stop)
        lr.addWidget(stop)
        lr.addStretch(1)
        lay.addLayout(lr)
        lay.addStretch(1)
        row = QHBoxLayout()
        self.calc = QPushButton("Calculer l'aperçu")
        self.calc.clicked.connect(self._compute)
        row.addWidget(self.calc)
        row.addStretch(1)
        cancel = QPushButton("Annuler")
        cancel.clicked.connect(self.reject)
        self.apply_btn = QPushButton("Diviser la piste")
        self.apply_btn.setObjectName("Primary")
        self.apply_btn.setEnabled(False)
        self.apply_btn.clicked.connect(self.accept)
        row.addWidget(cancel)
        row.addWidget(self.apply_btn)
        lay.addLayout(row)
        self.low.currentIndexChanged.connect(self._auto_cut)
        self.high.currentIndexChanged.connect(self._auto_cut)

    def _auto_cut(self, *_a) -> None:
        self.parts = None
        self.apply_btn.setEnabled(False)

    def _compute(self) -> None:
        from musiparts.core import instruments as I
        from musiparts.core.actions import preview_split

        lo, hi = self.low.currentData(), self.high.currentData()
        cut = self.cut.value() or None
        if cut is None and lo != "other" and hi != "other" and I.get(lo).register < I.get(hi).register:
            cut = int(round((I.get(lo).register + I.get(hi).register) / 2))
        self.calc.setEnabled(False)
        self.bar.setVisible(True)
        self.worker = Worker(lambda progress, emit: preview_split(self.project, self.key, cut, progress))
        self.worker.progress.connect(lambda p, m: (self.bar.setValue(int(p * 1000)), m and self.status.setText(m)))
        self.worker.done.connect(self._ready)
        self.worker.failed.connect(lambda m: (self.status.setText(f"Erreur : {m}"), self.calc.setEnabled(True)))
        self.worker.start()

    def _ready(self, parts) -> None:
        self.parts = parts
        self.calc.setEnabled(True)
        self.bar.setVisible(False)
        self.status.setText(f"{parts['notes']} notes repérées, limite à la note {parts['split']}. "
                            "Écoutez chaque partie avant de valider.")
        for b in self.listen_btns:
            b.setEnabled(True)
        self.apply_btn.setEnabled(True)

    def _listen(self, part: str) -> None:
        if not self.parts:
            return
        self.player.preview = {self.key: (0, self.parts[part])}
        self.player.solo = {self.key}
        self.player.set_loop(None, None)
        self.player.play()

    def _stop(self) -> None:
        self.player.pause()
        self.player.preview = {}
        self.player.solo, self.player.loop = self._saved

    def choice(self) -> tuple[str, str]:
        return self.low.currentData(), self.high.currentData()

    def done(self, r: int) -> None:  # noqa: D401
        self._stop()
        if self.worker and self.worker.isRunning():
            self.worker.wait(100)
        super().done(r)
