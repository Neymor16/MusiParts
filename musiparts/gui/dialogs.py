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
        txt.addWidget(label(title, "H2"))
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
        self.setMinimumSize(640, 560)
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
        self.comment.setPlaceholderText("Commentaire (facultatif) : ce que tu entends, ce qui devrait y être…")
        l1.addWidget(self.comment)
        l1.addStretch(1)
        row = QHBoxLayout()
        row.addStretch(1)
        cancel = QPushButton("Annuler")
        cancel.clicked.connect(self.reject)
        self.search_btn = QPushButton("Chercher des corrections")
        self.search_btn.setObjectName("Primary")
        self.search_btn.clicked.connect(self._search)
        row.addWidget(cancel)
        row.addWidget(self.search_btn)
        l1.addLayout(row)
        self.stack.addWidget(p1)

        # --- étape 2 : comparer les propositions
        p2 = QWidget()
        l2 = QVBoxLayout(p2)
        l2.setSpacing(10)
        l2.addWidget(label("Propositions de correction", "H1"))
        l2.addWidget(label("Écoute chaque proposition (elle tourne en boucle sur la zone), puis garde la meilleure. "
                           "Ton choix est retenu : les prochaines fois, la correction qui marche le mieux sera "
                           "proposée en premier.", "Dim", wrap=True))
        self.status = label("", "Small")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        l2.addWidget(self.status)
        l2.addWidget(self.bar)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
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
        super().__init__(f"Signaler une erreur · {stem_label(stem)}",
                         f"Zone sélectionnée : {fmt_time(start)} → {fmt_time(end)}.", SEPARATION_ERRORS, parent)
        self.project, self.stem, self.start, self.end = project, stem, start, end
        self.engine, self.log, self.player = engine, log, player
        self.flag_id: int | None = None
        self._saved = (set(player.solo), player.loop)

        self.related_label = label("Quelle autre piste s'entend dedans ?", "H2")
        self.related = QComboBox()
        for k in project.stems:
            if k != stem:
                self.related.addItem(stem_label(k), k)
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
        related = self.related.currentData() if err in ("leak", "wrong_instrument") else None
        strategies = self.log.ranked_strategies(self.stem, err, STRATEGIES_FOR_ERROR[err])
        key = f"antileak.{self.stem}.{related}"
        s = float(self.log.get_pref(key, 1.0))
        strengths = (round(s, 2), round(s * 2.5, 2))
        self.flag_id = self.log.add_separation_flag(
            project=self.project.title, stem=self.stem, start=self.start, end=self.end, error_type=err,
            related_stem=related or "", comment=self.comment.text(), model=self.project.stems[self.stem].model,
            candidates=strategies)
        self._save_clip()
        self.stack.setCurrentIndex(1)
        self.status.setText("Calcul des propositions… les plus rapides arrivent d'abord.")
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
        self.status.setText(f"{n} proposition(s). Écoute-les puis garde la meilleure."
                            if n else "Aucune proposition n'a pu être calculée pour cette zone.")

    def _on_candidate(self, c: Candidate) -> None:
        touched = ", ".join(stem_label(k) for k in c.changes)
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
        super().__init__(f"Signaler une erreur de partition · {stem_label(tr.stem)}",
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
        variants = variants_for(err, self.tr.params, self.tr.stem == "drums")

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
        learn_from_choice(self.log, self.tr.stem, self.error_type(), params)
        self.accept()

    def _none(self) -> None:
        if self.flag_id:
            self.log.resolve_transcription_flag(self.flag_id, None, None)
        self.reject()
