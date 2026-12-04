"""Séparation des pistes et corrections locales.

Moteur : audio-separator (modèles HT-Demucs et RoFormer, téléchargés au premier usage).
"""
from __future__ import annotations

import logging
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from musiparts.core import audio
from musiparts.core.audio import SR
from musiparts.core.project import Project, Stem, stem_label
from musiparts.paths import models_dir

Progress = Callable[[float, str], None]

MODEL_6S = "htdemucs_6s.yaml"           # voix, batterie, basse, guitare, piano, autres
MODEL_4S_FT = "htdemucs_ft.yaml"        # 4 pistes, plus précis sur voix/batterie/basse
MODEL_VOCALS = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"   # BS-RoFormer, référence voix
MODEL_VOCALS_ALT = "mel_band_roformer_kim_ft_unwa.ckpt"     # Mel-Band RoFormer, variante

MODES = {
    "fast": ("Rapide", "HT-Demucs 6 pistes. Quelques minutes sur un PC classique."),
    "quality": ("Haute qualité", "Voix isolée par BS-RoFormer, puis instruments par HT-Demucs. 2 à 3 fois plus long."),
}

STRATEGIES = {
    "antileak": "Filtre anti-fuite",
    "alt_model": "Recalcul avec un autre modèle",
    "precise": "Recalcul plus précis (plus lent)",
    "smooth": "Lissage des artefacts",
    "move": "Déplacer vers la bonne piste",
}

STRATEGIES_FOR_ERROR = {
    "leak": ["antileak", "alt_model", "precise"],
    "wrong_instrument": ["move", "antileak"],
    "missing": ["alt_model", "precise"],
    "artifacts": ["smooth", "alt_model", "precise"],
}

_STEM_RE = re.compile(r"\(([^)]+)\)")
_NAME_MAP = {"vocals": "vocals", "drums": "drums", "bass": "bass", "guitar": "guitar", "piano": "piano",
             "other": "other", "instrumental": "instrumental"}

log = logging.getLogger(__name__)


def _noop(_p: float, _m: str) -> None:
    pass


@dataclass
class Candidate:
    """Une proposition de correction pour une zone : nouvelles versions des pistes touchées."""
    strategy: str
    label: str
    start: int                      # en échantillons
    end: int
    changes: dict[str, np.ndarray] = field(default_factory=dict)   # clé de piste -> segment [start:end]
    params: dict = field(default_factory=dict)


class _ProgressTracker:
    """Transforme les barres tqdm internes d'audio-separator en progression 0..1."""

    def __init__(self) -> None:
        self.cb: Callable[[float, str], None] | None = None
        self.lo, self.hi, self.expected = 0.0, 1.0, 1
        self.done_passes = 0
        self.last_frac = 0.0

    def start(self, cb, lo: float, hi: float, expected_passes: int) -> None:
        self.cb, self.lo, self.hi, self.expected = cb, lo, hi, max(1, expected_passes)
        self.done_passes, self.last_frac = 0, 0.0

    def stop(self) -> None:
        self.cb = None

    def report(self, unit: str, n: int, total: int | None) -> None:
        if not self.cb or not total:
            return
        frac = min(1.0, n / total)
        if unit == "iB":
            self.cb(self.lo, f"Téléchargement du modèle (première utilisation)… {int(frac * 100)} %")
            return
        if frac < self.last_frac:      # une nouvelle passe commence
            self.done_passes += 1
        self.last_frac = frac
        overall = min(0.99, (self.done_passes + frac) / self.expected)
        self.cb(self.lo + (self.hi - self.lo) * overall, "")


TRACKER = _ProgressTracker()
_HOOKED = False


def _install_tqdm_hook() -> None:
    global _HOOKED
    if _HOOKED:
        return
    import sys

    import tqdm as _tqdm_mod

    base = _tqdm_mod.tqdm

    class HookedTqdm(base):  # type: ignore[misc, valid-type]
        def __init__(self, *a, **k):
            k["disable"] = True
            super().__init__(*a, **k)
            self._count = 0

        def update(self, n=1):
            self._count += n or 0
            TRACKER.report(getattr(self, "unit", ""), self._count, getattr(self, "total", None))

        def __iter__(self):
            total = getattr(self, "total", None)
            if total is None:
                try:
                    total = len(self.iterable)
                except TypeError:
                    total = None
            for i, obj in enumerate(self.iterable):
                yield obj
                TRACKER.report(getattr(self, "unit", ""), i + 1, total)

    _tqdm_mod.tqdm = HookedTqdm
    for name, mod in list(sys.modules.items()):
        if name.startswith("audio_separator") and getattr(mod, "tqdm", None) is base:
            setattr(mod, "tqdm", HookedTqdm)
    _HOOKED = True


class SeparationEngine:
    def __init__(self, model_dir: Path | None = None):
        self.model_dir = model_dir or models_dir()
        self._cache: dict[tuple, object] = {}

    # ------------------------------------------------------------------ bas niveau
    def _separator(self, model: str, shifts: int = 2, out_dir: Path | None = None):
        from audio_separator.separator import Separator

        import audio_separator.separator.architectures  # noqa: F401  (charge les modules à patcher)
        _install_tqdm_hook()
        key = (model, shifts)
        sep = self._cache.get(key)
        if sep is None:
            sep = Separator(
                log_level=logging.WARNING,
                model_file_dir=str(self.model_dir),
                output_dir=str(out_dir or tempfile.gettempdir()),
                output_format="WAV",
                use_soundfile=True,
                demucs_params={"segment_size": "Default", "shifts": shifts, "overlap": 0.25,
                               "segments_enabled": True},
            )
            sep.load_model(model_filename=model)
            self._cache = {key: sep}  # un seul modèle en mémoire à la fois
        if out_dir is not None:
            sep.output_dir = str(out_dir)
            if getattr(sep, "model_instance", None) is not None:
                sep.model_instance.output_dir = str(out_dir)
        return sep

    def run_model(self, model: str, wav: Path, out_dir: Path, shifts: int = 2,
                  progress: Progress | None = None, lo: float = 0.0, hi: float = 1.0) -> dict[str, Path]:
        """Lance un modèle sur un fichier et renvoie {piste: fichier}."""
        out_dir.mkdir(parents=True, exist_ok=True)
        if progress:
            TRACKER.start(progress, lo, hi, 1)
        try:
            sep = self._separator(model, shifts, out_dir)
            if progress:   # les modèles Demucs font une passe par « shift » et par sous-modèle
                n_models = 4 if model == MODEL_4S_FT else 1
                TRACKER.start(progress, lo, hi, shifts * n_models if model.endswith(".yaml") else 1)
            files = sep.separate(str(wav))
        finally:
            TRACKER.stop()
        result: dict[str, Path] = {}
        for f in files:
            p = Path(f)
            if not p.is_absolute():
                p = out_dir / p
            m = _STEM_RE.findall(p.stem)
            if not m:
                continue
            name = m[0].strip().lower()
            key = _NAME_MAP.get(name, name.replace(" ", "_"))
            result[key] = p
        if not result:
            raise RuntimeError(f"Le modèle {model} n'a produit aucune piste.")
        return result

    # ------------------------------------------------------------------ séparation complète
    def separate(self, project: Project, mode: str = "fast", progress: Progress = _noop,
                 min_active: float = 0.02) -> Project:
        work = Path(tempfile.mkdtemp(prefix="musiparts_sep_"))
        try:
            stems: dict[str, np.ndarray] = {}
            models: dict[str, str] = {}
            src = project.source_wav
            if mode == "quality":
                progress(0.05, "Isolation de la voix (BS-RoFormer)… le premier lancement télécharge le modèle")
                voc = self.run_model(MODEL_VOCALS, src, work / "voc", progress=progress, lo=0.05, hi=0.45)
                stems["vocals"] = audio.load(voc["vocals"])
                models["vocals"] = MODEL_VOCALS
                inst_path = voc.get("instrumental") or voc.get("other")
                progress(0.45, "Séparation des instruments (HT-Demucs 6 pistes)…")
                six = self.run_model(MODEL_6S, inst_path, work / "six", progress=progress, lo=0.45, hi=0.9)
                for k, p in six.items():
                    if k == "vocals":   # résidu de voix : on le range dans « Autres »
                        continue
                    stems[k] = audio.load(p)
                    models[k] = MODEL_6S
                if "vocals" in six:
                    stems["other"] = stems.get("other", 0) + audio.load(six["vocals"])
            else:
                progress(0.05, "Séparation (HT-Demucs 6 pistes)… le premier lancement télécharge le modèle")
                six = self.run_model(MODEL_6S, src, work / "six", progress=progress, lo=0.05, hi=0.9)
                for k, p in six.items():
                    stems[k] = audio.load(p)
                    models[k] = MODEL_6S

            progress(0.9, "Analyse des pistes détectées…")
            n = len(audio.load(src))
            for k in list(stems):
                stems[k] = _fit_length(stems[k], n)
            # On ne garde que les pistes qui jouent vraiment ; le reste rejoint « Autres ».
            ratios = {k: audio.active_ratio(v) for k, v in stems.items()}
            for k in list(stems):
                if k != "other" and ratios[k] < min_active:
                    stems["other"] = stems.get("other", np.zeros_like(stems[k])) + stems.pop(k)
            if "other" in stems:
                ratios["other"] = audio.active_ratio(stems["other"])

            project.stems_dir.mkdir(exist_ok=True)
            order = ["vocals", "drums", "bass", "guitar", "piano", "other"]
            project.stems = {}
            for k in sorted(stems, key=lambda x: order.index(x) if x in order else 99):
                if k == "other" and ratios.get("other", 0) < min_active and len(stems) > 1:
                    continue
                rel = f"stems/{k}.flac"
                audio.save(project.folder / rel, stems[k])
                project.stems[k] = Stem(key=k, file=rel, model=models.get(k, MODEL_6S),
                                        active_ratio=round(ratios.get(k, 0.0), 3))
            project.mode = mode
            project.save()
            progress(1.0, f"{len(project.stems)} pistes détectées")
            return project
        finally:
            shutil.rmtree(work, ignore_errors=True)

    # ------------------------------------------------------------------ corrections locales
    def candidates(self, project: Project, stem: str, error_type: str, start_s: float, end_s: float,
                   related: str | None, strategies: list[str], antileak_strengths: tuple[float, ...] = (1.0,),
                   progress: Progress = _noop, on_candidate: Callable[[Candidate], None] | None = None,
                   ) -> list[Candidate]:
        """Calcule des propositions de correction pour la zone signalée."""
        mix = audio.load(project.source_wav)
        n = len(mix)
        s, e = max(0, int(start_s * SR)), min(n, int(end_s * SR))
        if e - s < SR // 10:
            raise ValueError("La zone sélectionnée est trop courte (minimum 0,1 s).")
        cur = {k: project.load_stem(k) for k in project.stems}
        out: list[Candidate] = []
        jobs = [(st, k) for st in strategies for k in (antileak_strengths if st == "antileak" else (1.0,))]
        total = max(1, len(jobs))
        for i, (strat, strength) in enumerate(jobs):
            progress(i / total, f"Calcul : {STRATEGIES.get(strat, strat)}…")
            try:
                c = self._candidate(strat, project, cur, mix, stem, related, s, e, strength)
            except Exception as exc:   # une stratégie qui échoue ne bloque pas les autres
                log.warning("Stratégie %s impossible : %s", strat, exc)
                continue
            if c is not None:
                out.append(c)
                if on_candidate:
                    on_candidate(c)
        progress(1.0, f"{len(out)} propositions prêtes")
        return out

    def _candidate(self, strat: str, project: Project, cur: dict[str, np.ndarray], mix: np.ndarray,
                   stem: str, related: str | None, s: int, e: int, strength: float) -> Candidate | None:
        if strat == "antileak":
            if not related or related not in cur or related == stem:
                return None
            tgt, leak = antileak(cur[stem][s:e], cur[related][s:e], strength)
            return Candidate(strat, f"{STRATEGIES[strat]} (retire {stem_label(related).lower()}, force {strength:.1f})",
                             s, e, {stem: tgt, related: leak}, {"strength": strength, "related": related})
        if strat == "move":
            if not related or related not in cur or related == stem:
                return None
            seg = cur[stem][s:e]
            return Candidate(strat, f"Déplacer ce passage vers {stem_label(related)}", s, e,
                             {stem: np.zeros_like(seg), related: cur[related][s:e] + seg}, {"related": related})
        if strat == "smooth":
            return Candidate(strat, STRATEGIES[strat], s, e,
                             {stem: smooth_mask(cur[stem][s:e], mix[s:e])}, {})
        if strat in ("alt_model", "precise"):
            model, shifts = self._alt_model_for(project, stem, strat)
            seg = self._run_on_region(model, mix, s, e, shifts)
            new = seg.get(stem)
            if new is None:
                return None
            diff = new - cur[stem][s:e]
            # La différence est rendue à « Autres » (ou retirée) pour que le mélange reste identique.
            changes = {stem: new}
            if "other" in cur and stem != "other":
                changes["other"] = cur["other"][s:e] - diff
            name = model.split(".")[0]
            label = f"{STRATEGIES[strat]} ({name}{', ' + str(shifts) + ' passes' if strat == 'precise' else ''})"
            return Candidate(strat, label, s, e, changes, {"model": model, "shifts": shifts})
        return None

    def _alt_model_for(self, project: Project, stem: str, strat: str) -> tuple[str, int]:
        current = project.stems[stem].model if stem in project.stems else MODEL_6S
        if strat == "precise":
            return current, 4
        if stem == "vocals":
            return (MODEL_VOCALS_ALT if current == MODEL_VOCALS else MODEL_VOCALS), 1
        if stem in ("drums", "bass", "other"):
            return MODEL_4S_FT, 2
        return MODEL_6S, 4  # guitare / piano : seul HT-Demucs 6 pistes les connaît

    def _run_on_region(self, model: str, mix: np.ndarray, s: int, e: int, shifts: int) -> dict[str, np.ndarray]:
        pad = SR  # 1 s de contexte de chaque côté
        a, b = max(0, s - pad), min(len(mix), e + pad)
        work = Path(tempfile.mkdtemp(prefix="musiparts_reg_"))
        try:
            wav = audio.save(work / "region.wav", mix[a:b])
            res = self.run_model(model, wav, work / "out", shifts=shifts)
            out = {}
            for k, p in res.items():
                data = _fit_length(audio.load(p), b - a)
                key = "other" if k == "instrumental" else k
                out[key] = data[s - a: e - a]
            return out
        finally:
            shutil.rmtree(work, ignore_errors=True)


def apply_candidate(project: Project, cand: Candidate) -> None:
    for key, seg in cand.changes.items():
        cur = project.load_stem(key)
        full = cur.copy()
        full[cand.start:cand.end] = seg[: cand.end - cand.start]
        project.write_stem(key, audio.crossfade_replace(cur, full, cand.start, cand.end))


# ---------------------------------------------------------------------- traitements du signal
def _fit_length(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.zeros((n - len(x), x.shape[1]), dtype=x.dtype)])


def _stft(x: np.ndarray):
    import librosa

    return np.stack([librosa.stft(x[:, c], n_fft=2048, hop_length=512) for c in range(x.shape[1])])


def _istft(S: np.ndarray, n: int) -> np.ndarray:
    import librosa

    return np.stack([librosa.istft(S[c], hop_length=512, length=n) for c in range(S.shape[0])], axis=1).astype(np.float32)


def antileak(target: np.ndarray, leak: np.ndarray, strength: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Retire de `target` ce qui ressemble spectralement à `leak` (masque de Wiener).

    La partie retirée est rendue à `leak`, donc la somme des pistes ne change pas.
    """
    n = len(target)
    T, L = _stft(target), _stft(leak)
    pt, pl = np.abs(T) ** 2, np.abs(L) ** 2
    mask = pt / (pt + strength * pl + 1e-10)
    new_t = _istft(T * mask, n)
    moved = target - new_t
    return new_t, leak + moved


def smooth_mask(stem: np.ndarray, mix: np.ndarray) -> np.ndarray:
    """Lisse le masque temps-fréquence de la piste pour réduire le son « métallique »."""
    from scipy.ndimage import uniform_filter

    n = len(stem)
    S, M = _stft(stem), _stft(mix)
    ratio = np.clip(np.abs(S) / (np.abs(M) + 1e-8), 0, 1)
    ratio = uniform_filter(ratio, size=(1, 3, 5))
    return _istft(M * ratio, n)
