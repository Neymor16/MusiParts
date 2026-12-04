"""Transcription d'une piste en notes, puis en partition (MIDI, MusicXML).

Notes mélodiques et accords : Basic Pitch (Spotify, modèle ONNX embarqué).
Batterie : détection d'attaques + classification grosse caisse / caisse claire / charleston.

La sortie brute du modèle est gardée sur disque : refaire la transcription d'une zone
avec d'autres réglages est donc instantané (pas besoin de relancer le réseau de neurones).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np

from musiparts.core import audio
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
    mono: bool = False          # une seule note à la fois (voix, basse)
    melodia: bool = True
    grid: int = 4               # subdivisions par temps à la mise en partition (4 = double croche)
    tempo_factor: float = 1.0   # ×2 / ÷2 si le tempo détecté est faux


@dataclass
class InstrumentPreset:
    name: str
    program: int
    clef: str
    params: TrParams


INSTRUMENTS: dict[str, InstrumentPreset] = {
    "vocals": InstrumentPreset("Voix", 53, "treble", TrParams(0.5, 0.3, 110, 70, 1100, mono=True, grid=4)),
    "bass": InstrumentPreset("Basse", 33, "bass", TrParams(0.45, 0.3, 100, 30, 400, mono=True, grid=4)),
    "guitar": InstrumentPreset("Guitare", 25, "treble8vb", TrParams(0.5, 0.3, 90, 75, 1400)),
    "piano": InstrumentPreset("Piano", 0, "grand", TrParams(0.5, 0.3, 80, 27, 4200)),
    "other": InstrumentPreset("Autres instruments", 48, "treble", TrParams(0.55, 0.35, 100, 50, 3000)),
    "drums": InstrumentPreset("Batterie", 0, "percussion", TrParams(0.3, 0.0, 30, 20, 20000, grid=4)),
}

DRUM_KICK, DRUM_SNARE, DRUM_HAT = 36, 38, 42
DRUM_NAMES = {DRUM_KICK: "Grosse caisse", DRUM_SNARE: "Caisse claire", DRUM_HAT: "Charleston"}


def preset_for(stem_key: str) -> InstrumentPreset:
    return INSTRUMENTS.get(stem_key, INSTRUMENTS["other"])


def learned_params(stem_key: str, log=None) -> TrParams:
    """Réglages de départ : ceux de l'instrument, ajustés par ce que l'utilisateur a validé."""
    p = replace(preset_for(stem_key).params)
    if log is None:
        return p
    for f in ("onset", "frame", "min_ms"):
        v = log.get_pref(f"tr.{stem_key}.{f}")
        if v is not None:
            setattr(p, f, float(v))
    mono = log.get_pref(f"tr.{stem_key}.mono")
    if mono is not None:
        p.mono = float(mono) > 0.5
    grid = log.get_pref(f"tr.{stem_key}.grid")
    if grid is not None:
        p.grid = int(round(float(grid)))
    return p


# ---------------------------------------------------------------------- stockage
@dataclass
class Transcription:
    stem: str
    params: TrParams
    notes: list[Note]

    def save(self, project: Project) -> None:
        project.scores_dir.mkdir(exist_ok=True)
        path = project.scores_dir / f"{self.stem}.notes.json"
        path.write_text(json.dumps({"stem": self.stem, "params": asdict(self.params),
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
        return cls(stem, TrParams(**d["params"]), notes)


def _raw_path(project: Project, stem: str) -> Path:
    return project.scores_dir / f"{stem}.raw.npz"


# ---------------------------------------------------------------------- tempo
def estimate_tempo(project: Project) -> tuple[float, float]:
    import librosa

    y, _ = librosa.load(str(project.source_wav), sr=22050, mono=True)
    tempo, beats = librosa.beat.beat_track(y=y, sr=22050, units="time")
    tempo = float(np.atleast_1d(tempo)[0]) or 120.0
    while tempo < 75:       # les détecteurs trouvent souvent la moitié du vrai tempo
        tempo *= 2
    while tempo > 180:
        tempo /= 2
    period = 60.0 / tempo
    offset = float(beats[0] % period) if len(beats) else 0.0
    return round(tempo, 1), offset


# ---------------------------------------------------------------------- transcription
def transcribe(project: Project, stem: str, params: TrParams | None = None,
               progress: Progress = lambda p, m: None) -> Transcription:
    params = params or preset_for(stem).params
    if not project.tempo:
        progress(0.05, "Détection du tempo…")
        project.tempo, project.beat_offset = estimate_tempo(project)
        project.save()
    project.scores_dir.mkdir(exist_ok=True)
    if stem == "drums":
        progress(0.2, "Détection des frappes de batterie…")
        notes = transcribe_drums(project.load_stem(stem), params)
    else:
        progress(0.2, "Analyse des notes (Basic Pitch)…")
        raw = run_basic_pitch(project.stem_path(stem))
        np.savez_compressed(_raw_path(project, stem), **raw)
        notes = notes_from_raw(raw, params)
    tr = Transcription(stem, params, notes)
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


def transcribe_drums(data: np.ndarray, p: TrParams) -> list[Note]:
    import librosa

    y = librosa.resample(data.mean(axis=1), orig_sr=SR, target_sr=22050)
    sr = 22050
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="samples", backtrack=False,
                                        delta=max(0.02, p.onset * 0.2))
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
    if tr.stem == "drums":
        data = project.load_stem("drums")
        inside = [n for n in transcribe_drums(data, params) if start <= n[0] < end]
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
                                   min_ms=base.min_ms + 40 * d * 10 / 2), 0))
        if not base.mono and not is_drums:
            v.append(("Une seule note à la fois", replace(base, mono=True), 0))
    elif error_type == "missing":
        for d, lab in ((0.1, "Plus sensible"), (0.2, "Beaucoup plus sensible")):
            v.append((lab, replace(base, onset=max(0.05, base.onset - d), frame=max(0.05, base.frame - d / 2),
                                   min_ms=max(30, base.min_ms - 30 * d * 10 / 2)), 0))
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


def learn_from_choice(log, stem: str, error_type: str, chosen: TrParams) -> None:
    """Rapproche les réglages par défaut de l'instrument de ceux que l'utilisateur a validés."""
    if error_type in ("extra", "missing"):
        log.learn_value(f"tr.{stem}.onset", chosen.onset, default=preset_for(stem).params.onset)
        log.learn_value(f"tr.{stem}.frame", chosen.frame, default=preset_for(stem).params.frame)
        log.learn_value(f"tr.{stem}.min_ms", chosen.min_ms, default=preset_for(stem).params.min_ms)
    if error_type in ("extra", "missing", "pitch"):
        log.learn_value(f"tr.{stem}.mono", 1.0 if chosen.mono else 0.0,
                        default=1.0 if preset_for(stem).params.mono else 0.0)
    if error_type == "rhythm":
        log.set_pref(f"tr.{stem}.grid", chosen.grid)


# ---------------------------------------------------------------------- mise en partition
def quantize(notes: list[Note], tempo: float, offset: float, grid: int) -> list[tuple[float, float, int, int]]:
    """Convertit des secondes en temps (noires), arrondis à la grille."""
    beat = 60.0 / tempo
    shift = -offset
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


def _drum_display(p: int) -> int:
    return {DRUM_KICK: 65, DRUM_SNARE: 72, DRUM_HAT: 79}.get(p, 72)


def to_midi(notes: list[Note], tempo: float, offset: float, stem: str, params: TrParams, path: Path,
            quantized: bool = True) -> Path:
    import pretty_midi

    preset = preset_for(stem)
    t = tempo * params.tempo_factor
    pm = pretty_midi.PrettyMIDI(initial_tempo=t)
    inst = pretty_midi.Instrument(program=preset.program, is_drum=(stem == "drums"), name=preset.name)
    beat = 60.0 / t
    src = quantize(notes, t, offset, params.grid) if quantized else [(s / beat, e / beat, p, v) for s, e, p, v in notes]
    for s, e, p, v in src:
        inst.notes.append(pretty_midi.Note(velocity=int(v), pitch=int(p), start=s * beat, end=e * beat))
    pm.instruments.append(inst)
    path.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(path))
    return path


def build_score(notes: list[Note], tempo: float, offset: float, stem: str, params: TrParams, title: str):
    """Construit une partition music21 (portées, clé, armure, mesures)."""
    import music21 as m21

    preset = preset_for(stem)
    t = tempo * params.tempo_factor
    q = quantize(notes, t, offset, params.grid)

    def make_part(items, clef_obj, name, drum=False):
        part = m21.stream.Part()
        part.partName = name
        part.insert(0, clef_obj)
        by_start: dict[float, list] = {}
        for s, e, p, v in items:
            by_start.setdefault(s, []).append((e - s, p, v))
        for s in sorted(by_start):
            grp = by_start[s]
            dur = min(d for d, _, _ in grp)
            pitches = sorted({(_drum_display(p) if drum else p) for _, p, _ in grp})
            if len(pitches) == 1:
                el = m21.note.Note(pitches[0], quarterLength=dur)
            else:
                el = m21.chord.Chord(pitches, quarterLength=dur)
            if drum:
                if any(p == DRUM_HAT for _, p, _ in grp) and len(pitches) == 1:
                    el.notehead = "x"
                el.stemDirection = "up"
            el.volume.velocity = int(max(v for _, _, v in grp))
            part.insert(s, el)
        return part

    score = m21.stream.Score()
    score.insert(0, m21.metadata.Metadata())
    score.metadata.title = title
    score.metadata.composer = f"{preset.name} · transcrit par MusiParts"
    mm = m21.tempo.MetronomeMark(number=round(t))
    if stem == "piano":
        upper = [n for n in q if n[2] >= 60]
        lower = [n for n in q if n[2] < 60]
        parts = [make_part(upper, m21.clef.TrebleClef(), "Piano (main droite)"),
                 make_part(lower, m21.clef.BassClef(), "Piano (main gauche)")]
    elif stem == "drums":
        parts = [make_part(q, m21.clef.PercussionClef(), preset.name, drum=True)]
    else:
        clef_obj = {"bass": m21.clef.BassClef(), "treble8vb": m21.clef.Treble8vbClef()}.get(
            preset.clef, m21.clef.TrebleClef())
        parts = [make_part(q, clef_obj, preset.name)]
    for i, part in enumerate(parts):
        if i == 0:
            part.insert(0, mm)
        part.insert(0, m21.meter.TimeSignature("4/4"))
        score.insert(0, part)
    if stem != "drums" and q:
        try:
            k = score.analyze("key")
            for part in parts:
                part.insert(0, m21.key.KeySignature(k.sharps))
        except Exception:
            pass
    if stem == "piano":
        score.insert(0, m21.layout.StaffGroup(parts, symbol="brace", name="Piano"))
    for part in parts:
        part.makeRests(fillGaps=True, inPlace=True)
        part.makeNotation(inPlace=True)
        # Les voix doivent être numérotées à partir de 1 (sinon certains lecteurs MusicXML les ignorent).
        for meas in part.getElementsByClass(m21.stream.Measure):
            for i, v in enumerate(meas.voices):
                v.id = str(i + 1)
    return score


def export_score(project: Project, tr: Transcription, out_dir: Path | None = None) -> dict[str, Path]:
    """Écrit MIDI + MusicXML pour une piste. Le PDF est fait par l'interface (rendu Verovio)."""
    out_dir = out_dir or project.scores_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"{_safe(project.title)} - {preset_for(tr.stem).name}"
    tempo = project.tempo or 120.0
    midi = to_midi(tr.notes, tempo, project.beat_offset, tr.stem, tr.params, base.with_suffix(".mid"))
    score = build_score(tr.notes, tempo, project.beat_offset, tr.stem, tr.params, project.title)
    xml = Path(score.write("musicxml", fp=str(base.with_suffix(".musicxml"))))
    return {"midi": midi, "musicxml": xml}


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in " -_()" else "_" for c in name).strip() or "partition"
