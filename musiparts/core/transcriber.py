"""Transcription d'une piste en notes, puis en partition (MIDI, MusicXML).

Notes mélodiques et accords : Basic Pitch (Spotify, modèle ONNX embarqué).
Batterie : détection d'attaques (sur la piste entière ou sur la batterie détaillée si elle existe).

La sortie brute du modèle est gardée sur disque : refaire la transcription d'une zone
avec d'autres réglages est donc instantané (pas besoin de relancer le réseau de neurones).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np

from musiparts.core import audio, instruments
from musiparts.core.audio import SR
from musiparts.core.project import Project

Progress = Callable[[float, str], None]
Note = tuple  # (début s, fin s, hauteur MIDI, vélocité 0-127)

BP_SR = 22050
BP_HOP = 256


@dataclass
class TrParams:
    onset: float = 0.5          # seuil d'attaque (plus haut = moins de notes)
    frame: float = 0.3          # seuil de tenue
    min_ms: float = 100.0       # durée minimale d'une note
    fmin: float = 30.0
    fmax: float = 4200.0
    mono: bool = False          # une seule note à la fois (voix, basse, vents)
    melodia: bool = True
    grid: int = 4               # subdivisions par temps à la mise en partition (4 = double croche)
    tempo_factor: float = 1.0   # ×2 / ÷2 si le tempo détecté est faux


@dataclass
class InstrumentPreset:
    name: str
    program: int
    clef: str
    transpose: int
    params: TrParams


def preset_for(inst_key: str) -> InstrumentPreset:
    i = instruments.get(inst_key)
    if inst_key == "drums":
        params = TrParams(0.3, 0.0, 30, 20, 20000, grid=4)
    else:
        base_thr = {"other": (0.55, 0.35), "vocals": (0.5, 0.3), "bass": (0.45, 0.3)}.get(inst_key, (0.5, 0.3))
        params = TrParams(base_thr[0], base_thr[1], 110 if i.mono else 90, i.fmin, i.fmax, mono=i.mono)
    return InstrumentPreset(i.name, i.program, i.clef, i.transpose, params)


def learned_params(inst_key: str, log=None) -> TrParams:
    """Réglages de départ : ceux de l'instrument, ajustés par ce que l'utilisateur a validé."""
    p = replace(preset_for(inst_key).params)
    if log is None:
        return p
    for f in ("onset", "frame", "min_ms"):
        v = log.get_pref(f"tr.{inst_key}.{f}")
        if v is not None:
            setattr(p, f, float(v))
    mono = log.get_pref(f"tr.{inst_key}.mono")
    if mono is not None:
        p.mono = float(mono) > 0.5
    grid = log.get_pref(f"tr.{inst_key}.grid")
    if grid is not None:
        p.grid = int(round(float(grid)))
    return p


# ---------------------------------------------------------------------- batterie
DRUM_KICK, DRUM_SNARE, DRUM_HAT, DRUM_TOM, DRUM_RIDE, DRUM_CRASH = 36, 38, 42, 45, 51, 49
DRUM_NAMES = {DRUM_KICK: "Grosse caisse", DRUM_SNARE: "Caisse claire", DRUM_HAT: "Charleston",
              DRUM_TOM: "Toms", DRUM_RIDE: "Ride", DRUM_CRASH: "Crash"}
DRUM_DETAIL = {"kick": DRUM_KICK, "snare": DRUM_SNARE, "hh": DRUM_HAT, "toms": DRUM_TOM, "ride": DRUM_RIDE,
               "crash": DRUM_CRASH}
# position sur la portée de percussion (hauteur affichée) et tête de note
DRUM_DISPLAY = {DRUM_KICK: (65, None), DRUM_SNARE: (72, None), DRUM_HAT: (79, "x"), DRUM_TOM: (76, None),
                DRUM_RIDE: (77, "x"), DRUM_CRASH: (81, "x")}


def drum_detail_dir(project: Project) -> Path:
    return project.folder / "stems_detail"


def has_drum_detail(project: Project) -> bool:
    d = drum_detail_dir(project)
    return d.exists() and any(d.glob("drums_*.flac"))


# ---------------------------------------------------------------------- stockage
@dataclass
class Transcription:
    stem: str
    params: TrParams
    notes: list[Note]
    instrument: str = ""

    @property
    def inst(self) -> str:
        return self.instrument or self.stem

    def save(self, project: Project) -> None:
        project.scores_dir.mkdir(exist_ok=True)
        path = project.scores_dir / f"{self.stem}.notes.json"
        path.write_text(json.dumps({"stem": self.stem, "instrument": self.instrument, "params": asdict(self.params),
                                    "notes": [list(map(float, n)) for n in self.notes]}), encoding="utf-8")
        project.scores[self.stem] = {"notes": len(self.notes), "params": asdict(self.params)}
        project.save()

    @classmethod
    def load(cls, project: Project, stem: str) -> "Transcription | None":
        path = project.scores_dir / f"{stem}.notes.json"
        if not path.exists():
            return None
        d = json.loads(path.read_text(encoding="utf-8"))
        notes = [(a, b, int(p), int(v)) for a, b, p, v in d["notes"]]
        params = TrParams(**{k: v for k, v in d["params"].items() if k in TrParams.__dataclass_fields__})
        inst = project.stems[stem].inst if stem in project.stems else d.get("instrument", "")
        return cls(stem, params, notes, inst)


def _raw_path(project: Project, stem: str) -> Path:
    return project.scores_dir / f"{stem}.raw.npz"


# ---------------------------------------------------------------------- tempo
def estimate_tempo(project: Project, log=None) -> tuple[float, float]:
    import librosa

    y, _ = librosa.load(str(project.source_wav), sr=22050, mono=True)
    tempo, beats = librosa.beat.beat_track(y=y, sr=22050, units="time")
    tempo = float(np.atleast_1d(tempo)[0]) or 120.0
    while tempo < 75:       # les détecteurs trouvent souvent la moitié du vrai tempo
        tempo *= 2
    while tempo > 180:
        tempo /= 2
    # Appris : si l'utilisateur double souvent le tempo détecté, on le fait d'office pour les tempos lents.
    if log is not None and tempo < 100 and float(log.get_pref("tempo.double", 0.0)) > 0.6:
        tempo *= 2
    period = 60.0 / tempo
    offset = float(beats[0] % period) if len(beats) else 0.0
    return round(tempo, 1), offset


def learn_tempo_change(log, detected: float, chosen: float) -> None:
    if not detected or not chosen:
        return
    r = chosen / detected
    if abs(r - 2) < 0.15:
        log.learn_value("tempo.double", 1.0, rate=0.3, default=0.0)
    elif abs(r - 1) < 0.08 or abs(r - 0.5) < 0.05:
        log.learn_value("tempo.double", 0.0, rate=0.3, default=0.0)


# ---------------------------------------------------------------------- transcription
def transcribe(project: Project, stem: str, params: TrParams | None = None,
               progress: Progress = lambda p, m: None, log=None) -> Transcription:
    inst = project.stems[stem].inst if stem in project.stems else stem
    params = params or preset_for(inst).params
    if not project.tempo:
        progress(0.05, "Détection du tempo…")
        project.tempo, project.beat_offset = estimate_tempo(project, log)
        project.tempo_detected = project.tempo
        project.save()
    project.scores_dir.mkdir(exist_ok=True)
    if inst == "drums":
        progress(0.2, "Détection des frappes de batterie…")
        notes = transcribe_drums_project(project, stem, params)
    else:
        progress(0.2, "Analyse des notes (Basic Pitch)…")
        raw = run_basic_pitch(project.stem_path(stem))
        np.savez_compressed(_raw_path(project, stem), **raw)
        notes = notes_from_raw(raw, params)
    tr = Transcription(stem, params, notes, inst)
    tr.save(project)
    progress(1.0, f"{len(notes)} notes trouvées")
    return tr


_BP_MODEL = None


def run_basic_pitch(path: Path) -> dict[str, np.ndarray]:
    global _BP_MODEL
    import logging

    root = logging.getLogger()
    level = root.level
    root.setLevel(logging.ERROR)   # basic-pitch prévient bruyamment des moteurs absents (TensorFlow…)
    try:
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import Model, run_inference
    finally:
        root.setLevel(level)

    if _BP_MODEL is None:
        onnx = Path(ICASSP_2022_MODEL_PATH)
        if onnx.suffix != ".onnx":
            onnx = onnx.parent / "nmp.onnx"
        _BP_MODEL = Model(onnx)
    out = run_inference(str(path), _BP_MODEL)
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def load_raw(project: Project, stem: str) -> dict[str, np.ndarray] | None:
    p = _raw_path(project, stem)
    if not p.exists():
        return None
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def notes_from_raw(raw: dict[str, np.ndarray], p: TrParams) -> list[Note]:
    from basic_pitch.note_creation import model_output_to_notes

    min_frames = max(1, int(round(p.min_ms / 1000 * (BP_SR / BP_HOP))))
    _, events = model_output_to_notes(raw, onset_thresh=p.onset, frame_thresh=p.frame,
                                      min_note_len=min_frames, min_freq=p.fmin, max_freq=p.fmax,
                                      include_pitch_bends=False, melodia_trick=p.melodia)
    notes = [(float(s), float(e), int(pitch), int(min(127, max(1, round(a * 127))))) for s, e, pitch, a, *_ in events]
    notes.sort()
    if p.mono:
        notes = monophonic(notes)
    return notes


def note_confidence(raw: dict[str, np.ndarray] | None, notes: list[Note]) -> list[float]:
    """Confiance du modèle pour chaque note (moyenne de son activation, entre 0 et 1)."""
    if raw is None or "note" not in raw or not notes:
        return [1.0] * len(notes)
    from basic_pitch.note_creation import model_frames_to_time

    act = raw["note"]
    times = model_frames_to_time(act.shape[0])
    out = []
    for s, e, p, _v in notes:
        col = p - 21
        if not 0 <= col < act.shape[1]:
            out.append(0.5)
            continue
        a, b = np.searchsorted(times, [s, max(e, s + 0.02)])
        seg = act[a:max(b, a + 1), col]
        out.append(float(seg.mean()) if len(seg) else 0.5)
    return out


def monophonic(notes: list[Note]) -> list[Note]:
    """Garde une seule note à la fois (la plus forte), et coupe les chevauchements."""
    out: list[Note] = []
    for n in sorted(notes, key=lambda x: (x[0], -x[3])):
        if out and n[0] < out[-1][1]:
            prev = out[-1]
            if n[0] - prev[0] < 0.05:      # attaque simultanée : on garde la plus forte
                if n[3] > prev[3]:
                    out[-1] = n
                continue
            out[-1] = (prev[0], n[0], prev[2], prev[3])
        out.append(n)
    return out


def _onsets(y: np.ndarray, sr: int, delta: float) -> np.ndarray:
    import librosa

    return librosa.onset.onset_detect(y=y, sr=sr, units="samples", backtrack=False, delta=delta)


def transcribe_drums_project(project: Project, stem: str, p: TrParams) -> list[Note]:
    if has_drum_detail(project):
        return transcribe_drum_detail(project, p)
    return transcribe_drums(project.load_stem(stem), p)


def transcribe_drum_detail(project: Project, p: TrParams) -> list[Note]:
    """Chaque élément de la batterie a sa propre piste : une détection d'attaques par élément."""
    import librosa

    notes: list[Note] = []
    for f in sorted(drum_detail_dir(project).glob("drums_*.flac")):
        part = f.stem.split("_", 1)[1]
        pitch = DRUM_DETAIL.get(part)
        if pitch is None:
            continue
        y = librosa.resample(audio.load(f).mean(axis=1), orig_sr=SR, target_sr=22050)
        peak = float(np.max(np.abs(y))) or 1.0
        if peak < 0.01:
            continue
        for o in _onsets(y, 22050, max(0.03, p.onset * 0.25)):
            level = float(np.max(np.abs(y[o:o + 1100]))) / peak if o < len(y) else 0
            if level < 0.12:
                continue
            t = o / 22050
            notes.append((t, t + 0.1, pitch, int(np.clip(40 + level * 87, 1, 127))))
    return sorted(notes)


def transcribe_drums(data: np.ndarray, p: TrParams) -> list[Note]:
    import librosa

    y = librosa.resample(data.mean(axis=1), orig_sr=SR, target_sr=22050)
    sr = 22050
    onsets = _onsets(y, sr, max(0.02, p.onset * 0.2))
    notes: list[Note] = []
    win = int(0.06 * sr)
    freqs = np.fft.rfftfreq(win, 1 / sr)
    bands = {DRUM_KICK: (20, 150), DRUM_SNARE: (150, 2500), DRUM_HAT: (6000, 11000)}
    peak = np.max(np.abs(y)) or 1.0
    for o in onsets:
        seg = y[o:o + win]
        if len(seg) < win:
            seg = np.pad(seg, (0, win - len(seg)))
        spec = np.abs(np.fft.rfft(seg * np.hanning(win))) ** 2
        total = spec.sum() + 1e-12
        level = np.max(np.abs(seg)) / peak
        if level < 0.05:
            continue
        t = o / sr
        vel = int(np.clip(40 + level * 87, 1, 127))
        shares = {k: spec[(freqs >= a) & (freqs < b)].sum() / total for k, (a, b) in bands.items()}
        hit = False
        if shares[DRUM_KICK] > 0.35:
            notes.append((t, t + 0.1, DRUM_KICK, vel)); hit = True
        if shares[DRUM_SNARE] > 0.45 or (not hit and shares[DRUM_SNARE] > 0.3):
            notes.append((t, t + 0.1, DRUM_SNARE, vel)); hit = True
        if shares[DRUM_HAT] > 0.08 or not hit:
            notes.append((t, t + 0.05, DRUM_HAT, vel))
    return sorted(notes)


# ---------------------------------------------------------------------- corrections locales
def retranscribe_region(project: Project, tr: Transcription, start: float, end: float,
                        params: TrParams, octave_shift: int = 0) -> list[Note]:
    """Recalcule les notes dans [start, end] avec d'autres réglages ; le reste ne bouge pas."""
    outside = [n for n in tr.notes if not (start <= n[0] < end)]
    if tr.inst == "drums":
        inside = [n for n in transcribe_drums_project(project, tr.stem, params) if start <= n[0] < end]
    elif octave_shift:
        inside = [(a, b, min(127, max(0, pch + 12 * octave_shift)), v) for a, b, pch, v in tr.notes
                  if start <= a < end]
    else:
        raw = load_raw(project, tr.stem)
        if raw is None:
            raw = run_basic_pitch(project.stem_path(tr.stem))
            np.savez_compressed(_raw_path(project, tr.stem), **raw)
        inside = [n for n in notes_from_raw(raw, params) if start <= n[0] < end]
    return sorted(outside + inside)


def variants_for(error_type: str, base: TrParams, is_drums: bool) -> list[tuple[str, TrParams, int]]:
    """Propositions de réglages pour un type d'erreur : (libellé, réglages, décalage d'octave)."""
    v: list[tuple[str, TrParams, int]] = []
    if error_type == "extra":
        for d, lab in ((0.1, "Plus strict"), (0.2, "Beaucoup plus strict")):
            v.append((lab, replace(base, onset=min(0.95, base.onset + d), frame=min(0.9, base.frame + d / 2),
                                   min_ms=base.min_ms + 200 * d), 0))
        if not base.mono and not is_drums:
            v.append(("Une seule note à la fois", replace(base, mono=True), 0))
    elif error_type == "missing":
        for d, lab in ((0.1, "Plus sensible"), (0.2, "Beaucoup plus sensible")):
            v.append((lab, replace(base, onset=max(0.05, base.onset - d), frame=max(0.05, base.frame - d / 2),
                                   min_ms=max(30, base.min_ms - 150 * d)), 0))
        if base.mono:
            v.append(("Autoriser les accords", replace(base, mono=False), 0))
    elif error_type == "pitch":
        if not is_drums:
            v.append(("Une octave plus bas", base, -1))
            v.append(("Une octave plus haut", base, +1))
            if not base.mono:
                v.append(("Une seule note à la fois", replace(base, mono=True), 0))
            v.append(("Sans filtre mélodique", replace(base, melodia=not base.melodia), 0))
    elif error_type == "rhythm":
        v.append(("Grille en croches", replace(base, grid=2), 0))
        v.append(("Grille en doubles croches", replace(base, grid=4), 0))
        v.append(("Grille en triolets", replace(base, grid=3), 0))
        v.append(("Tempo × 2", replace(base, tempo_factor=base.tempo_factor * 2), 0))
        v.append(("Tempo ÷ 2", replace(base, tempo_factor=base.tempo_factor / 2), 0))
    return v


def learn_from_choice(log, inst: str, error_type: str, chosen: TrParams) -> None:
    """Rapproche les réglages par défaut de l'instrument de ceux que l'utilisateur a validés."""
    base = preset_for(inst).params
    if error_type in ("extra", "missing"):
        log.learn_value(f"tr.{inst}.onset", chosen.onset, default=base.onset)
        log.learn_value(f"tr.{inst}.frame", chosen.frame, default=base.frame)
        log.learn_value(f"tr.{inst}.min_ms", chosen.min_ms, default=base.min_ms)
    if error_type in ("extra", "missing", "pitch"):
        log.learn_value(f"tr.{inst}.mono", 1.0 if chosen.mono else 0.0, default=1.0 if base.mono else 0.0)
    if error_type == "rhythm":
        log.set_pref(f"tr.{inst}.grid", chosen.grid)


# ---------------------------------------------------------------------- mise en partition
def quantize(notes: list[Note], tempo: float, offset: float, grid: int) -> list[tuple[float, float, int, int]]:
    """Convertit des secondes en temps (noires), arrondis à la grille."""
    beat = 60.0 / tempo
    shift = -(offset % beat)
    if notes and min(n[0] for n in notes) + shift < 0:
        shift += beat
    out = []
    for s, e, p, v in notes:
        qs = round((s + shift) / beat * grid) / grid
        qe = round((e + shift) / beat * grid) / grid
        if qe <= qs:
            qe = qs + 1 / grid
        out.append((max(0.0, qs), qe, p, v))
    return out


def to_midi(notes: list[Note], tempo: float, offset: float, inst: str, params: TrParams, path: Path,
            quantized: bool = True, time_sig: str = "4/4") -> Path:
    import pretty_midi

    preset = preset_for(inst)
    t = tempo * params.tempo_factor
    pm = pretty_midi.PrettyMIDI(initial_tempo=t)
    num, den = (int(x) for x in time_sig.split("/"))
    pm.time_signature_changes.append(pretty_midi.TimeSignature(num, den, 0))
    instr = pretty_midi.Instrument(program=preset.program, is_drum=(inst == "drums"), name=preset.name)
    beat = 60.0 / t
    src = quantize(notes, t, offset, params.grid) if quantized else [(s / beat, e / beat, p, v) for s, e, p, v in notes]
    for s, e, p, v in src:
        instr.notes.append(pretty_midi.Note(velocity=int(v), pitch=int(p), start=s * beat, end=e * beat))
    pm.instruments.append(instr)
    path.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(path))
    return path


def build_score(notes: list[Note], tempo: float, offset: float, inst: str, params: TrParams, title: str,
                time_sig: str = "4/4", key_sharps: int | None = None, part_name: str | None = None):
    """Construit une partition music21 (portées, clé, armure, mesures)."""
    import music21 as m21

    preset = preset_for(inst)
    t = tempo * params.tempo_factor
    q = quantize(notes, t, offset, params.grid)
    if preset.transpose and inst != "drums":        # instruments transpositeurs : on écrit la note lue
        q = [(s, e, min(127, p + preset.transpose), v) for s, e, p, v in q]
    name = part_name or preset.name
    drum = inst == "drums"

    def make_part(items, clef_obj, pname):
        part = m21.stream.Part()
        part.partName = pname
        part.insert(0, clef_obj)
        by_start: dict[float, list] = {}
        for s, e, p, v in items:
            by_start.setdefault(s, []).append((e - s, p, v))
        for s in sorted(by_start):
            grp = by_start[s]
            dur = min(d for d, _, _ in grp)
            disp = sorted({(DRUM_DISPLAY.get(p, (72, None))[0] if drum else p) for _, p, _ in grp})
            el = m21.note.Note(disp[0], quarterLength=dur) if len(disp) == 1 else m21.chord.Chord(disp, quarterLength=dur)
            for pt in el.pitches:      # une hauteur MIDI arrive avec un bécarre explicite : on le retire,
                if pt.accidental is not None and pt.accidental.name == "natural":   # makeNotation remet
                    pt.accidental = None                                            # ceux qui sont utiles
            if drum:
                heads = {DRUM_DISPLAY.get(p, (72, None))[1] for _, p, _ in grp}
                if len(disp) == 1 and "x" in heads:
                    el.notehead = "x"
                el.stemDirection = "up"
            el.volume.velocity = int(max(v for _, _, v in grp))
            part.insert(s, el)
        return part

    score = m21.stream.Score()
    score.insert(0, m21.metadata.Metadata())
    score.metadata.title = title
    score.metadata.composer = f"{name} · transcrit par MusiParts"
    mm = m21.tempo.MetronomeMark(number=round(t))
    if preset.clef == "grand":
        upper = [n for n in q if n[2] >= 60]
        lower = [n for n in q if n[2] < 60]
        parts = [make_part(upper, m21.clef.TrebleClef(), f"{name} (main droite)"),
                 make_part(lower, m21.clef.BassClef(), f"{name} (main gauche)")]
    elif drum:
        parts = [make_part(q, m21.clef.PercussionClef(), name)]
    else:
        clef = preset.clef
        if clef == "treble" and q and not preset.transpose:
            # Clé adaptée à la tessiture réelle (ex. voix d'homme, « Autres » grave)
            pitches = sorted(p for _, _, p, _ in q)
            med = pitches[len(pitches) // 2]
            if med < 55:
                clef = "bass"
            elif med < 62 and inst in ("vocals", "guitar", "other"):
                clef = "treble8vb"
        clef_obj = {"bass": m21.clef.BassClef(), "treble8vb": m21.clef.Treble8vbClef(), "alto": m21.clef.AltoClef(),
                    "bass8vb": m21.clef.Bass8vbClef()}.get(clef, m21.clef.TrebleClef())
        parts = [make_part(q, clef_obj, name)]
    for i, part in enumerate(parts):
        if i == 0:
            part.insert(0, mm)
        part.insert(0, m21.meter.TimeSignature(time_sig))
        score.insert(0, part)
    if not drum and q:
        sharps = key_sharps
        if sharps is None:
            try:
                sharps = score.analyze("key").sharps
            except Exception:
                sharps = None
        elif preset.transpose:
            sharps = _transpose_sharps(sharps, preset.transpose)
        if sharps is not None:
            for part in parts:
                part.insert(0, m21.key.KeySignature(int(sharps)))
    if len(parts) > 1:
        score.insert(0, m21.layout.StaffGroup(parts, symbol="brace", name=name))
    for part in parts:
        part.makeRests(fillGaps=True, inPlace=True)
        part.makeNotation(inPlace=True)
        # Les voix doivent être numérotées à partir de 1 (sinon certains lecteurs MusicXML les ignorent).
        for meas in part.getElementsByClass(m21.stream.Measure):
            for i, v in enumerate(meas.voices):
                v.id = str(i + 1)
    return score


def _transpose_sharps(sharps: int, semitones: int) -> int:
    """Armure d'un instrument transpositeur : la tonique monte de `semitones` (cycle des quintes)."""
    fifths = (semitones * 7) % 12
    s = (sharps + fifths) % 12
    return s - 12 if s > 6 else s


def export_score(project: Project, tr: Transcription, out_dir: Path | None = None) -> dict[str, Path]:
    """Écrit MIDI + MusicXML pour une piste. Le PDF est fait par l'interface (rendu Verovio).

    Si la mise en partition échoue, on réessaie avec une écriture plus simple (grille plus large,
    armure fixe) avant d'abandonner avec une erreur expliquée (voir score_errors)."""
    from musiparts.core.score_errors import ScoreError, empty_notes_error

    if not tr.notes:
        raise empty_notes_error()
    out_dir = out_dir or project.scores_dir
    label = project.stems[tr.stem].label if tr.stem in project.stems else preset_for(tr.inst).name
    base = out_dir / f"{_safe(project.title)} - {_safe(label)}"
    tempo = project.tempo or 120.0
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        midi = to_midi(tr.notes, tempo, project.beat_offset, tr.inst, tr.params, base.with_suffix(".mid"),
                       time_sig=project.time_sig)
    except Exception as exc:  # noqa: BLE001
        raise ScoreError.wrap(exc, "export") from exc
    key = project.key_sharps
    attempts = [(tr.params, key, project.time_sig)]
    if tr.params.grid > 2 or tr.params.grid == 3:
        attempts.append((replace(tr.params, grid=2), key, project.time_sig))
    attempts.append((replace(tr.params, grid=1), key if key is not None else 0, project.time_sig))
    attempts.append((replace(tr.params, grid=1), 0, "4/4"))
    first: Exception | None = None
    for params, k, ts in attempts:
        try:
            score = build_score(tr.notes, tempo, project.beat_offset, tr.inst, params, project.title,
                                ts, k, label)
        except Exception as exc:  # noqa: BLE001
            first = first or exc
            continue
        try:
            xml = Path(score.write("musicxml", fp=str(base.with_suffix(".musicxml"))))
        except (PermissionError, OSError) as exc:
            raise ScoreError.wrap(exc, "export") from exc
        except Exception as exc:  # noqa: BLE001  (durées inexprimables, etc.)
            first = first or exc
            continue
        res = {"midi": midi, "musicxml": xml}
        if first is not None:
            res["simplified"] = True        # partition écrite en version simplifiée
        return res
    raise ScoreError.wrap(first, "notation") from first


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in " -_()" else "_" for c in name).strip() or "partition"
