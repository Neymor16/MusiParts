"""Séparation des pistes et corrections locales.

Moteur : audio-separator (modèles HT-Demucs et RoFormer, téléchargés au premier usage).
"""
from __future__ import annotations

import logging
import os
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
MODEL_WOODWINDS = "17_HP-Wind_Inst-UVR.pth"                 # bois / reste
MODEL_DRUMSEP = "MDX23C-DrumSep-aufr33-jarredou.ckpt"       # grosse caisse, caisse claire, toms, charleston…
MODEL_KARAOKE = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"  # voix principale / chœurs
MODEL_SW = "BS-Roformer-SW.ckpt"   # BS-RoFormer 6 pistes (jarredou) : nettement plus propre que HT-Demucs

MIN_PRESENCE = 0.10   # une piste jouée moins de 10 % du morceau rejoint « Autres »

MODES = {
    "fast": ("Rapide", "Résultat en quelques minutes"),
    "quality": ("Haute qualité", "Pistes plus nettes, calcul plus long"),
    "max": ("Très haute qualité", "Deux modèles combinés, le plus précis (≈ 2× plus long)"),
}

STRATEGIES = {
    "antileak": "Filtre anti-fuite",
    "alt_model": "Recalcul avec un autre modèle",
    "precise": "Recalcul plus précis (plus lent)",
    "smooth": "Lissage des artefacts",
    "harmonic": "Garder seulement les notes de l'instrument",
    "sharp": "Séparation renforcée",
    "recover": "Récupérer le son manquant",
    "move": "Déplacer vers la bonne piste",
}

STRATEGIES_FOR_ERROR = {
    "leak": ["harmonic", "sharp", "antileak", "alt_model"],
    "wrong_instrument": ["move", "harmonic", "sharp"],
    "missing": ["recover", "alt_model", "precise"],
    "artifacts": ["smooth", "harmonic", "alt_model"],
}

_STEM_RE = re.compile(r"\(([^)]+)\)")
_NAME_MAP = {"vocals": "vocals", "drums": "drums", "bass": "bass", "guitar": "guitar", "piano": "piano",
             "other": "other", "instrumental": "instrumental", "woodwinds": "woodwinds",
             "no woodwinds": "no_woodwinds", "kick": "kick", "snare": "snare", "toms": "toms", "hh": "hh",
             "ride": "ride", "crash": "crash"}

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


def presence_ratio(stem: np.ndarray, mix: np.ndarray, win: int = SR // 10) -> float:
    """Part du morceau où la piste joue vraiment : assez forte dans l'absolu (-45 dB) ET dans le mélange
    (pas plus de 25 dB sous le mélange : une simple fuite ne compte pas)."""
    a = stem.mean(axis=1) if stem.ndim == 2 else stem
    b = mix.mean(axis=1) if mix.ndim == 2 else mix
    n = min(len(a), len(b)) // win
    if n == 0:
        return 0.0
    ra = np.sqrt(np.mean(a[: n * win].reshape(n, win).astype(np.float64) ** 2, axis=1))
    rb = np.sqrt(np.mean(b[: n * win].reshape(n, win).astype(np.float64) ** 2, axis=1))
    da, db = 20 * np.log10(np.maximum(ra, 1e-6)), 20 * np.log10(np.maximum(rb, 1e-6))
    return float(np.mean((da > -45) & (da > db - 25)))


def _register_pair(keys: list[str]) -> tuple[str, str] | None:
    """Deux instruments de registres nettement différents (au moins une sixte d'écart) : le plus grave
    et le plus aigu. Sinon None (on ne peut pas les séparer par la hauteur)."""
    from musiparts.core import instruments as I

    ks = sorted(set(keys), key=lambda k: I.get(k).register)
    if len(ks) < 2 or I.get(ks[-1]).register - I.get(ks[0]).register < 8:
        return None
    return ks[0], ks[-1]


def stem_key(filename: str) -> str | None:
    """« mix_(Instrumental)_model_(Drums)_htdemucs_6s.flac » -> « drums » (dernières parenthèses)."""
    m = _STEM_RE.findall(Path(filename).stem)
    if not m:
        return None
    name = m[-1].strip().lower()
    return _NAME_MAP.get(name, name.replace(" ", "_"))


class _ProgressTracker:
    """Transforme les barres tqdm internes d'audio-separator en progression 0..1."""

    def __init__(self) -> None:
        self.cb: Callable[[float, str], None] | None = None
        self.lo, self.hi, self.expected = 0.0, 1.0, 1
        self.done_passes = 0
        self.last_frac = 0.0

    label = ""

    def start(self, cb, lo: float, hi: float, expected_passes: int, label: str = "") -> None:
        import time as _time

        self.cb, self.lo, self.hi, self.expected = cb, lo, hi, max(1, expected_passes)
        self.done_passes, self.last_frac, self.shown = 0, 0.0, 0.0
        self.label, self.t0, self.last_msg = label, _time.monotonic(), 0.0

    def stop(self) -> None:
        self.cb = None

    def report(self, unit: str, n: int, total: int | None) -> None:
        from musiparts.core.download import check_cancel

        check_cancel()            # « Annuler » interrompt aussi le calcul
        if not self.cb or not total:
            return
        frac = min(1.0, n / total)
        if unit == "iB":
            self.cb(self.lo, f"Téléchargement du modèle (première utilisation)… {int(frac * 100)} %")
            return
        import time as _time

        if frac < self.last_frac:      # une nouvelle boucle commence
            if self.expected == 1:
                # Modèle en une passe : certains (ex. « vents », architecture VR) enchaînent de courtes
                # boucles de préparation avant le vrai calcul. On suit la boucle en cours, sinon la barre
                # restait bloquée à 99 % pendant tout le calcul.
                self.t0 = _time.monotonic()
            else:
                self.done_passes += 1
        self.last_frac = frac
        overall = min(0.99, frac if self.expected == 1 else (self.done_passes + frac) / self.expected)
        overall = self.shown = max(overall, getattr(self, "shown", 0.0))   # la barre ne recule jamais
        msg = ""
        if self.label and overall > 0.02:
            import time as _time

            now = _time.monotonic()
            if now - self.last_msg > 2:
                self.last_msg = now
                left = (now - self.t0) * (1 - overall) / overall
                when = f"environ {int(left // 60) + 1} min" if left >= 60 else "moins d'une minute"
                msg = f"{self.label} : {int(overall * 100)} % · reste {when}"
                if frac >= 1.0 and (self.expected == 1 or self.done_passes + 1 >= self.expected):
                    # calcul fini : reste l'assemblage et l'écriture des pistes (peut durer sur processeur)
                    msg = f"{self.label} : finalisation des pistes…"
        self.cb(self.lo + (self.hi - self.lo) * overall, msg)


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

    _patch_downloads()
    _tqdm_mod.tqdm = HookedTqdm
    for name, mod in list(sys.modules.items()):
        if name.startswith("audio_separator") and getattr(mod, "tqdm", None) is base:
            setattr(mod, "tqdm", HookedTqdm)
    _HOOKED = True


_MODEL_LABELS = {"BS-Roformer-SW": "BS-RoFormer 6 pistes", "model_bs_roformer": "BS-RoFormer", "mel_band_roformer": "Mel-RoFormer", "htdemucs": "Demucs",
                 "MDX23C": "MDX23C", "HP-Wind": "vents", "karaoke": "chœurs"}


_GPU_FAILED = False      # la carte graphique a échoué une fois : on reste sur le processeur


def _dml_adapter() -> str | None:
    """Nom de la carte graphique utilisable via DirectML (Windows : AMD, Intel, NVIDIA), sinon None."""
    if _GPU_FAILED or os.environ.get("MUSIPARTS_CPU"):
        return None
    try:
        import torch_directml
    except Exception:  # noqa: BLE001
        return None
    try:
        if not torch_directml.is_available():
            return None
        names = [torch_directml.device_name(i) for i in range(torch_directml.device_count())]
    except Exception:  # noqa: BLE001
        return None
    if os.environ.get("MUSIPARTS_DML_ANY"):        # tests : accepte le rendu logiciel de Windows
        return names[0] if names else None
    real = [n for n in names if "basic render" not in n.lower() and "warp" not in n.lower()]
    return real[0] if real else None


def dml_status() -> str:
    """Diagnostic DirectML (pour l'autotest)."""
    try:
        import torch_directml
    except Exception as exc:  # noqa: BLE001
        return f"indisponible ({exc.__class__.__name__}: {exc})"[:200]
    try:
        n = torch_directml.device_count()
        names = [torch_directml.device_name(i) for i in range(n)]
        return f"{n} carte(s) : {', '.join(names) or '-'} ; disponible={torch_directml.is_available()}"
    except Exception as exc:  # noqa: BLE001
        return f"erreur ({exc!r})"[:200]


def _cuda_name() -> str | None:
    if _GPU_FAILED or os.environ.get("MUSIPARTS_CPU"):
        return None
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return None


def compute_device() -> tuple[str, str]:
    """(type, description) : cuda / directml / cpu (selon le matériel et l'onglet Paramètres)."""
    from musiparts.core import settings

    if settings.get("device") == "cpu":
        return "cpu", f"processeur ({settings.threads()} cœurs utilisés)"
    name = _cuda_name()
    if name:
        return "cuda", f"carte graphique {name} (CUDA)"
    name = _dml_adapter()
    if name:
        return "directml", f"carte graphique {name} (DirectML)"
    return "cpu", f"processeur ({settings.threads()} cœurs utilisés)"


def _has_gpu() -> bool:
    return compute_device()[0] != "cpu"


def _patch_downloads() -> None:
    """Remplace le téléchargement d'audio-separator (une connexion, pas de reprise, 5 min d'attente
    sans rien recevoir) par le nôtre : parallèle, reprise, délais courts, progression, annulation."""
    import os as _os

    from audio_separator.separator import Separator

    from musiparts.core.download import download, fmt_progress

    if getattr(Separator, "_musiparts_patched", False):
        return

    def download_file_if_not_exists(self, url, output_path, verify_checksum=False):
        if _os.path.isfile(output_path):
            if not verify_checksum or self.verify_model_file_checksum(output_path):
                return
            _os.remove(output_path)
        name = _os.path.basename(output_path)
        label = next((v for k, v in _MODEL_LABELS.items() if k.lower() in name.lower()), name)
        small = name.endswith((".yaml", ".json"))

        def cb(done, total, speed):
            if TRACKER.cb and not small:
                TRACKER.cb(TRACKER.lo, fmt_progress(label, done, total, speed))

        download(url, Path(output_path), cb)
        if verify_checksum and not self.verify_model_file_checksum(output_path):
            _os.remove(output_path)
            raise RuntimeError(f"Le fichier téléchargé {name} est abîmé (somme de contrôle incorrecte).")

    Separator.download_file_if_not_exists = download_file_if_not_exists
    Separator._musiparts_patched = True


class SeparationEngine:
    def __init__(self, model_dir: Path | None = None):
        self.model_dir = model_dir or models_dir()
        self._cache: dict[tuple, object] = {}

    # ------------------------------------------------------------------ bas niveau
    def _separator(self, model: str, shifts: int = 2, out_dir: Path | None = None):
        from audio_separator.separator import Separator

        import audio_separator.separator.architectures  # noqa: F401  (charge les modules à patcher)
        _install_tqdm_hook()
        from musiparts.core import settings

        key = (model, shifts, compute_device()[0], settings.get("power"))
        sep = self._cache.get(key)
        if sep is None:
            sep = Separator(
                log_level=logging.WARNING,
                use_directml=compute_device()[0] == "directml",
                model_file_dir=str(self.model_dir),
                output_dir=str(out_dir or tempfile.gettempdir()),
                output_format="WAV",
                use_soundfile=True,
                demucs_params={"segment_size": "Default", "shifts": shifts, "overlap": 0.25,
                               "segments_enabled": True},
                # RoFormer : 2 fenêtres qui se chevauchent au lieu de 4 sans carte graphique
                # (deux fois plus rapide, différence inaudible)
                mdxc_params={"segment_size": 256, "override_model_segment_size": False,
                             "batch_size": settings.gpu_batch() if _has_gpu() else 1,
                             "overlap": None if _has_gpu() else 2, "pitch_shift": 0},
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
        from musiparts.core.download import check_cancel

        check_cancel()
        out_dir.mkdir(parents=True, exist_ok=True)
        if "(" in wav.name or ")" in wav.name:
            # le nom du fichier d'entrée se retrouve dans celui des pistes : pas de parenthèses parasites
            clean = out_dir / ("input" + wav.suffix)
            shutil.copy2(wav, clean)
            wav = clean
        global _GPU_FAILED
        from musiparts.core.download import Cancelled

        while True:
            if progress:
                TRACKER.start(progress, lo, hi, 1)
            device, where = compute_device()
            try:
                sep = self._separator(model, shifts, out_dir)
                if progress:
                    # le message de téléchargement ne doit pas rester affiché pendant le calcul
                    name = next((v for k, v in _MODEL_LABELS.items() if k.lower() in model.lower()), model)
                    progress(lo, f"Séparation avec le modèle {name} sur {where}…"
                             + ("" if device != "cpu" else " (compte plusieurs minutes)"))
                    n_models = 4 if model == MODEL_4S_FT else 1   # Demucs : une passe par « shift » et sous-modèle
                    TRACKER.start(progress, lo, hi, shifts * n_models if model.endswith(".yaml") else 1,
                                  label=f"Séparation avec {name}")
                files = sep.separate(str(wav))
                break
            except Cancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                if device == "cpu":
                    raise
                # la carte graphique a échoué (pilote, mémoire…) : on refait le calcul sur le processeur
                log.warning("Échec sur %s (%s) : nouvel essai sur le processeur", where, exc)
                _GPU_FAILED = True
                self._cache = {}
                if progress:
                    progress(lo, "La carte graphique a échoué : calcul sur le processeur…")
            finally:
                TRACKER.stop()
        result: dict[str, Path] = {}
        for f in files:
            p = Path(f)
            if not p.is_absolute():
                p = out_dir / p
            key = stem_key(p.name)
            if key:
                result[key] = p
        if not result:
            raise RuntimeError(f"Le modèle {model} n'a produit aucune piste.")
        return result

    # ------------------------------------------------------------------ séparation complète
    def separate(self, project: Project, mode: str = "fast", progress: Progress = _noop,
                 min_active: float = 0.02, selected: list[str] | None = None, feedback=None,
                 min_presence: float = MIN_PRESENCE, target_tracks: int | None = None) -> Project:
        """Sépare le morceau en partant du principe qu'il y a beaucoup d'instruments :

        1. modèle 6 pistes (HT-Demucs en mode Rapide, BS-RoFormer SW en Haute qualité) ;
        2. extraction des instruments à vent dans « Autres » (modèle dédié) ;
        3. reconnaissance d'instrument sur chaque piste (vérification, renommage) ;
        4. « Autres » est partagé grave / aigu quand on y reconnaît deux instruments de registres différents ;
        5. une piste jouée moins de `min_presence` du morceau rejoint « Autres » ;
        6. correction automatique des passages où deux pistes se partagent le même son.

        selected=[...] : mode manuel, en complément (instruments à garder même s'ils jouent peu).
        target_tracks : nombre de pistes voulu. En trop : les moins présentes rejoignent « Autres ».
        En manque : les pistes écartées par la règle des 10 % sont reprises (si elles jouent au moins 2 %).
        On ne fabrique jamais de piste sans instrument distinct : on peut donc en obtenir moins."""
        from musiparts.core import instruments as I
        from musiparts.core import verify as V
        from musiparts.core.download import check_cancel

        work = Path(tempfile.mkdtemp(prefix="musiparts_sep_"))
        try:
            stems: dict[str, np.ndarray] = {}
            models: dict[str, str] = {}
            inst_of: dict[str, str] = {}
            src = project.source_wav
            main = MODEL_SW if mode in ("quality", "max") else MODEL_6S
            label = "BS-RoFormer 6 pistes" if main == MODEL_SW else "HT-Demucs 6 pistes"
            mid = 0.40 if mode == "max" else 0.62
            progress(0.03, f"Séparation ({label})… le premier lancement télécharge le modèle")
            six = self.run_model(main, src, work / "six", progress=progress, lo=0.03, hi=mid)
            for k, p in six.items():
                stems[k] = audio.load(p)
                models[k] = main
            mix = audio.load(src)
            n = len(mix)
            for k in list(stems):
                stems[k] = _fit_length(stems[k], n)
            if mode == "max":
                # Très haute qualité : un second modèle d'une autre famille, puis moyenne pondérée des deux
                # (les erreurs des deux modèles ne sont pas les mêmes : la moyenne en efface une partie)
                check_cancel()
                progress(mid, "Très haute qualité : second modèle (HT-Demucs, 4 passes)…")
                try:
                    alt = self.run_model(MODEL_6S, src, work / "alt", shifts=4, progress=progress, lo=mid, hi=0.62)
                    stems = ensemble_stems(stems, {k: _fit_length(audio.load(p), n) for k, p in alt.items()})
                except Exception as exc:  # noqa: BLE001  le second modèle est un plus
                    log.warning("Second modèle impossible : %s", exc)
            stems.setdefault("other", np.zeros((n, 2), dtype=np.float32))
            sel = set(selected or [])

            # --- instruments à vent (bois et cuivres) extraits de « Autres »
            if selected is not None:
                want_wind = bool(sel & I.WINDS)
            else:   # seulement si on entend des vents dans « Autres » (sinon le modèle invente une piste)
                pre = self._tag_detail(stems["other"]) if presence_ratio(stems["other"], mix) >= min_active else None
                want_wind = bool(pre) and any(pre[0].get(k, 0) >= 0.5 * I.get(k).threshold for k in I.WINDS)
            if want_wind:
                check_cancel()
                progress(0.63, "Extraction des instruments à vent (bois et cuivres)…")
                try:
                    wav = audio.save(work / "other.wav", stems["other"])
                    res = self.run_model(MODEL_WOODWINDS, wav, work / "wood", progress=progress, lo=0.63, hi=0.75)
                    progress(0.75, "Vérification de la piste vents (reconnaissance des instruments)…")
                    wood = _fit_length(audio.load(res["woodwinds"]), n)
                    tw = self._tag_detail(wood) if presence_ratio(wood, mix) > min_active else None
                    heard_w = V.heard(tw[0]) if tw else []
                    if tw is not None and (selected is not None or any(k in I.WINDS for k in heard_w)):
                        stems["woodwinds"] = wood
                        stems["other"] = stems["other"] - wood
                        models["woodwinds"] = MODEL_WOODWINDS
                        chosen = [k for k in sel if k in I.WINDS]
                        if len(chosen) == 1:
                            inst_of["woodwinds"] = chosen[0]
                except Exception as exc:  # le modèle « vents » est un plus
                    log.warning("Extraction des vents impossible : %s", exc)

            # --- mode manuel : les instruments non cochés qui ont leur propre modèle rejoignent « Autres »
            if selected is not None:
                for k in [k for k in stems if k in I.MODEL_SOURCES and k not in sel]:
                    stems["other"] = stems["other"] + stems.pop(k)

            # --- reconnaissance des instruments dans chaque piste
            check_cancel()
            progress(0.76, "Reconnaissance des instruments dans chaque piste…")
            tags = {k: self._tag_detail(v) for k, v in stems.items()}
            hidden: set[str] = set()
            for k in [k for k in stems if k != "other"]:
                if presence_ratio(stems[k], mix) < min_active or self._looks_empty(
                        k, stems[k], tags[k][0] if tags[k] else {}, audio.active_ratio(stems[k]), min_active):
                    hidden.add(k)

            # --- « Autres » partagé grave / aigu (instruments cochés, ou reconnus en mode automatique)
            check_cancel()
            if selected is not None:
                residual = [k for k in sel if I.get(k).source == "residual" and k != "other"]
            else:
                heard = V.heard(tags["other"][0]) if tags.get("other") else []
                residual = [k for k in heard if I.get(k).source == "residual" and k not in ("other", "strings")]
            pair = _register_pair(residual)
            notes, cut = None, None
            if (not pair and selected is None and residual and set(residual) <= I.FAMILIES["strings"]
                    and presence_ratio(stems["other"], mix) >= min_presence):
                # cordes : un seul instrument reconnu, mais un pupitre grave ET un pupitre aigu ?
                from musiparts.core.split import auto_split_pitch, detect_notes

                progress(0.8, "Recherche d'un pupitre grave et d'un pupitre aigu dans les cordes…")
                notes = detect_notes(stems["other"])
                pitches = np.array([x[2] for x in notes]) if notes else np.array([])
                if len(pitches) >= 20:
                    c = auto_split_pitch(notes)
                    lo_share, hi_share = float(np.mean(pitches < c - 2)), float(np.mean(pitches > c + 2))
                    if 50 <= c <= 64 and min(lo_share, hi_share) >= 0.2:
                        pair, cut = ("cello", "violin"), c
            if pair and presence_ratio(stems["other"], mix) >= min_presence:
                from musiparts.core.split import split_by_register

                lo_k, hi_k = pair
                progress(0.82, f"Partage de « Autres » : {I.get(lo_k).name.lower()} / {I.get(hi_k).name.lower()}…")
                cut = cut or int(round((I.get(lo_k).register + I.get(hi_k).register) / 2))
                low, high, rest = split_by_register(stems["other"], cut, notes)
                for key, part in ((lo_k, low), (hi_k, high)):
                    if presence_ratio(part, mix) >= min_active:
                        stems[key] = part
                        inst_of[key] = key
                        tags[key] = self._tag_detail(part)
                    else:
                        rest = rest + part
                stems["other"] = rest
                tags["other"] = self._tag_detail(rest)
            elif selected is not None and len(residual) == 1:
                inst_of["other"] = residual[0]

            # --- règle des 10 % : une piste qui joue peu rejoint « Autres » (sauf instrument coché à la main)
            moved = []
            self._moved_audio = {}
            for k in [k for k in stems if k != "other" and k not in hidden]:
                keep = selected is not None and (k in sel or inst_of.get(k) in sel)
                if not keep and presence_ratio(stems[k], mix) < min_presence:
                    self._moved_audio[k] = stems[k]
                    stems["other"] = stems["other"] + stems.pop(k)
                    moved.append(k)
            if target_tracks:
                moved = self._fit_track_count(stems, hidden, mix, target_tracks, sel, selected is not None,
                                              moved, min_active)
            if moved or target_tracks:
                tags["other"] = self._tag_detail(stems["other"])

            # --- enregistrement
            progress(0.9, "Enregistrement des pistes…")
            project.stems_dir.mkdir(exist_ok=True)
            for old in project.stems_dir.glob("*.flac"):
                old.unlink()
            order = ["vocals", "drums", "bass", "guitar", "piano", "woodwinds"]
            project.stems = {}
            keys = sorted(stems, key=lambda x: (order.index(x) if x in order else 50 if x != "other" else 99))
            for k in keys:
                if k == "other" and presence_ratio(stems["other"], mix) < min_active and len(stems) > 1:
                    continue
                rel = f"stems/{k}.flac"
                audio.save(project.folder / rel, stems[k])
                project.stems[k] = Stem(key=k, file=rel, model=models.get(k, main),
                                        active_ratio=round(audio.active_ratio(stems[k]), 3),
                                        instrument=inst_of.get(k, ""), hidden=k in hidden)
            project.mode = mode + ("+manuel" if selected is not None else "")
            project.moved_to_other = [I.get(k).name for k in moved]
            project.target_tracks = int(target_tracks or 0)

            # --- vérification : chaque piste contient-elle bien l'instrument dont elle porte le nom ?
            progress(0.92, "Vérification de l'instrument de chaque piste…")
            verify_project(project, stems, auto_fix=True, manual=selected is not None, feedback=feedback,
                           tags=tags)

            # --- une piste par instrument : ceux entendus en plus dans une piste reçoivent la leur
            check_cancel()
            progress(0.93, "Recherche d'instruments en plus dans chaque piste…")
            try:
                from musiparts.core.extract import extract_extras

                before = {k: float(np.abs(v).sum()) for k, v in stems.items()}
                created = extract_extras(self, project, stems, mix, work, mode,
                                         lambda p, m: progress(0.93 + 0.02 * p, m), min_presence, target_tracks)
                changed = [k for k, v in stems.items() if k in project.stems
                           and (k in created or abs(float(np.abs(v).sum()) - before.get(k, -1)) > 1e-3)]
                for k in changed:
                    audio.save(project.folder / project.stems[k].file, stems[k])
                if changed:
                    verify_project(project, stems, auto_fix=True, manual=selected is not None,
                                   feedback=feedback, keys=changed)
                project.extracted = created
            except Exception as exc:  # noqa: BLE001  un plus, pas une étape indispensable
                log.warning("Pistes dédiées impossibles : %s", exc)

            # --- correction automatique des passages douteux
            check_cancel()
            progress(0.95, "Nettoyage automatique des passages où deux pistes se mélangent…")
            try:
                from musiparts.core.autofix import autofix_project

                autofix_project(project, feedback=feedback)
            except Exception as exc:  # noqa: BLE001  un plus, pas une étape indispensable
                log.warning("Nettoyage automatique impossible : %s", exc)
            for k, st in project.stems.items():
                st.active_ratio = round(audio.active_ratio(project.load_stem(k)), 3)
            project.save()
            vis = len(project.visible())
            msg = f"{vis} pistes"
            if target_tracks and vis < target_tracks:
                msg += f" sur {target_tracks} demandées : pas d'autre instrument distinct dans ce morceau"
            if moved:
                msg += f" ({len(moved)} jouée(s) moins de {int(min_presence * 100)} % du temps, rangée(s) dans « Autres »)"
            progress(1.0, msg)
            return project
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _fit_track_count(self, stems: dict, hidden: set, mix: np.ndarray, target: int, sel: set,
                         manual: bool, moved: list, min_active: float) -> list:
        """Ajuste le nombre de pistes au nombre demandé (voir `separate`)."""
        def count() -> int:
            n = len([k for k in stems if k != "other" and k not in hidden])
            return n + (1 if presence_ratio(stems["other"], mix) >= min_active else 0)

        moved = list(moved)
        # pas assez : on reprend d'abord les pistes rangées dans « Autres » par la règle des 10 %
        back = sorted(self._moved_audio, key=lambda k: -presence_ratio(self._moved_audio[k], mix))
        for k in back:
            if count() >= target:
                break
            if presence_ratio(self._moved_audio[k], mix) < 0.02:
                continue
            stems["other"] = stems["other"] - self._moved_audio[k]
            stems[k] = self._moved_audio[k]
            moved.remove(k)
        # trop : les pistes les moins présentes rejoignent « Autres » (les instruments cochés en dernier)
        for _ in range(len(stems)):
            if count() <= target:
                break
            cand = [k for k in stems if k != "other" and k not in hidden]
            if not cand:
                break
            k = min(cand, key=lambda x: (manual and x in sel, presence_ratio(stems[x], mix)))
            stems["other"] = stems["other"] + stems.pop(k)
            moved.append(k)
        return moved

    def _tag_detail(self, data: np.ndarray):
        from musiparts.core import verify as V

        try:
            return V.tag_detail(data)
        except Exception as exc:  # la reconnaissance est un plus : sans elle on garde tout
            log.warning("Reconnaissance des instruments impossible : %s", exc)
            return None

    def verify(self, project: Project, stems: dict | None = None, auto_fix: bool = True, manual: bool = False,
               feedback=None, keys: list[str] | None = None) -> None:
        verify_project(project, stems, auto_fix, manual, feedback, keys)

    def _tag(self, data: np.ndarray) -> dict[str, float]:
        """Instruments reconnus dans une piste (scores 0..1), seulement là où elle joue."""
        try:
            return tag_audio(data)
        except Exception as exc:  # la reconnaissance est un plus : sans elle on garde tout
            log.warning("Reconnaissance des instruments impossible : %s", exc)
            return {}

    @staticmethod
    def _looks_empty(key: str, data: np.ndarray, scores: dict, ratio: float, min_active: float) -> bool:
        if ratio < min_active:
            return True
        if not scores:
            return False
        own = scores.get(key, 0.0)
        if key == "vocals":
            # pas de chant reconnu et piste discrète : c'est de la fuite d'instruments
            return own < 0.05 and audio.rms_db(data) < -32
        if key in ("guitar", "piano"):
            return own < 0.02 and ratio < 0.15
        return False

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
        cur = {k: project.load_stem(k) for k in project.visible()}
        out: list[Candidate] = []
        jobs = [(st, k) for st in strategies
                for k in (antileak_strengths if st == "antileak" else (1.0, 0.5) if st == "harmonic" else (1.0,))]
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
        if strat == "harmonic":
            if project.stems.get(stem) and project.stems[stem].inst == "drums":
                return None
            f0 = self._segment_pitches(project, stem, cur[stem], s, e)
            if not f0:
                return None
            keep = harmonic_filter(cur[stem][s:e], f0, floor=0.0 if strength >= 1 else 0.12)
            removed = cur[stem][s:e] - keep
            dest = related if related and related in cur and related != stem else (
                "other" if "other" in cur and stem != "other" else None)
            changes = {stem: keep}
            if dest:
                changes[dest] = cur[dest][s:e] + removed
            force = "strict" if strength >= 1 else "doux"
            return Candidate(strat, f"{STRATEGIES[strat]}, {force} (le reste part vers "
                             f"{(stem_label(dest) if dest else 'la poubelle').lower()})", s, e, changes, {})
        if strat == "sharp":
            others = [k for k in cur if k != stem]
            if not others:
                return None
            segs = {k: cur[k][s:e] for k in cur}
            new = sharp_separation(segs, power=3.0)
            label = f"{STRATEGIES[strat]} (chaque son est rendu à la piste où il est le plus fort)"
            return Candidate(strat, label, s, e, {k: new[k] for k in new
                                                  if np.abs(new[k] - segs[k]).mean() > 1e-6}, {})
        if strat == "recover":
            if project.stems.get(stem) and project.stems[stem].inst == "drums":
                return None
            f0 = self._segment_pitches(project, stem, cur[stem], s, e)
            if not f0:
                return None
            pool = mix[s:e] - sum(cur[k][s:e] for k in cur)          # son que personne n'a gardé
            donors = [k for k in cur if k != stem and k in ("other",) + ((related,) if related else ())]
            for k in donors:
                pool = pool + cur[k][s:e]
            got = harmonic_filter(pool, f0, floor=0.0)
            changes = {stem: cur[stem][s:e] + got}
            if donors:
                # ce qui est pris aux pistes voisines leur est retiré à proportion de leur part dans le réservoir
                tot = np.abs(pool) + 1e-9
                for k in donors:
                    changes[k] = cur[k][s:e] - got * (np.abs(cur[k][s:e]) / tot)
            return Candidate(strat, f"{STRATEGIES[strat]} (aux hauteurs jouées par l'instrument)", s, e,
                             changes, {})
        if strat == "smooth":
            return Candidate(strat, STRATEGIES[strat], s, e,
                             {stem: smooth_mask(cur[stem][s:e], mix[s:e])}, {})
        if strat in ("alt_model", "precise"):
            model, shifts = self._alt_model_for(project, stem, strat)
            seg = self._run_on_region(model, mix, s, e, shifts)
            new = seg.get(stem)
            if new is None:
                # piste sans sortie de modèle à son nom (Flûte, Violoncelle, piste divisée…) : on reprend la
                # sortie d'où elle vient et on y applique la part de cette piste (masque spectral)
                origin = _origin_of(project, stem)
                if origin not in seg:
                    return None
                sib = [k for k in cur if _origin_of(project, k) == origin]
                total = sum(cur[k][s:e] for k in sib)
                new = transfer_share(cur[stem][s:e], total, seg[origin])
            diff = new - cur[stem][s:e]
            # La différence est rendue à « Autres » (ou retirée) pour que le mélange reste identique.
            changes = {stem: new}
            if "other" in cur and stem != "other":
                changes["other"] = cur["other"][s:e] - diff
            name = model.split(".")[0]
            label = f"{STRATEGIES[strat]} ({name}{', ' + str(shifts) + ' passes' if strat == 'precise' else ''})"
            return Candidate(strat, label, s, e, changes, {"model": model, "shifts": shifts})
        return None

    def _segment_pitches(self, project: Project, stem: str, data: np.ndarray, s: int, e: int):
        """Notes jouées par la piste dans la zone (partition existante, sinon analyse rapide)."""
        from musiparts.core.transcriber import Transcription, preset_for, transcribe_file

        a, b = s / SR, e / SR
        tr = None
        try:
            tr = Transcription.load(project, stem)
        except Exception:  # noqa: BLE001
            pass
        if tr and tr.notes:
            notes = [(max(n[0], a) - a, min(n[1], b) - a, int(n[2])) for n in tr.notes if n[1] > a and n[0] < b]
            if notes:
                return notes
        work = Path(tempfile.mkdtemp(prefix="musiparts_f0_"))
        try:
            wav = audio.save(work / "seg.wav", data[s:e])
            inst = project.stems[stem].inst if stem in project.stems else "other"
            return [(n[0], n[1], int(n[2])) for n in transcribe_file(wav, inst or "other", engine="basic-pitch")]
        except Exception as exc:  # noqa: BLE001
            log.warning("Analyse des notes impossible : %s", exc)
            return []
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _alt_model_for(self, project: Project, stem: str, strat: str) -> tuple[str, int]:
        current = project.stems[stem].model if stem in project.stems else MODEL_6S
        if stem not in _MODEL_KEYS:          # piste issue d'« Autres » ou d'une extraction : modèles 6 pistes
            if strat == "precise":
                return MODEL_6S, 4
            return (MODEL_6S, 2) if current in (MODEL_SW, MODEL_WOODWINDS) else (MODEL_SW, 1)
        if current == MODEL_SW:
            return (MODEL_6S, 4) if strat == "alt_model" else (MODEL_SW, 1)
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


_MODEL_KEYS = {"vocals", "drums", "bass", "guitar", "piano", "other"}
# poids du modèle principal (BS-RoFormer, le plus propre) dans la Très haute qualité. Le même poids pour
# toutes les pistes : la somme des pistes reste exactement celle du morceau
ENSEMBLE_W = 0.6


def ensemble_stems(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Moyenne pondérée de deux séparations (mêmes pistes). La somme des pistes reste celle du morceau."""
    out = dict(a)
    for k, x in a.items():
        y = b.get(k)
        if y is not None and len(y) == len(x):
            out[k] = (ENSEMBLE_W * x + (1 - ENSEMBLE_W) * y).astype(np.float32)
    return out


def _origin_of(project: Project, key: str) -> str:
    """Sortie du modèle de séparation d'où vient la piste (pour les recalculs de zone)."""
    from musiparts.core import instruments as I

    if key in _MODEL_KEYS:
        return key
    st = project.stems.get(key)
    inst = st.inst if st else ""
    return inst if inst in I.MODEL_SOURCES else "other"


def transfer_share(part: np.ndarray, total: np.ndarray, new_total: np.ndarray) -> np.ndarray:
    """Part de `part` dans `total` (masque spectral), appliquée à la nouvelle version `new_total`."""
    import librosa

    n = len(part)
    out = np.zeros_like(part)
    for c in range(part.shape[1]):
        P = librosa.stft(part[:, c], n_fft=2048, hop_length=512)
        T = librosa.stft(total[:, c], n_fft=2048, hop_length=512)
        N = librosa.stft(new_total[:, c], n_fft=2048, hop_length=512)
        m = np.clip(np.abs(P) / (np.abs(T) + 1e-8), 0.0, 1.0)
        out[:, c] = librosa.istft(N * m, hop_length=512, length=n)
    return out.astype(np.float32)


def tag_audio(data: np.ndarray) -> dict[str, float]:
    import librosa

    from musiparts.core import instruments as I
    from musiparts.core import tagger

    mono = librosa.resample(data.mean(axis=1), orig_sr=SR, target_sr=tagger.SR_TAG)
    starts, probs = tagger.tag_windows(mono)
    # fenêtres où la piste joue vraiment
    win = int(5 * tagger.SR_TAG)
    act = np.array([audio.rms_db(mono[int(t * tagger.SR_TAG):int(t * tagger.SR_TAG) + win]) > -45 for t in starts])
    return I.detect_scores(probs, tagger.labels(), act if act.any() else None)


def verify_project(project: Project, stems: dict | None = None, auto_fix: bool = True, manual: bool = False,
                   feedback=None, keys: list[str] | None = None, tags: dict | None = None) -> None:
    """Reconnaissance d'instrument sur chaque piste après séparation (voir core/verify.py)."""
    from musiparts.core import instruments as I
    from musiparts.core import verify as V

    for k in keys or list(project.stems):
        st = project.stems[k]
        if st.hidden and k not in (keys or []):
            continue
        data = stems[k] if stems is not None and k in stems else project.load_stem(k)
        was_inst = st.inst
        chosen = manual and was_inst != "other" and k != "other"   # instrument coché par l'utilisateur
        pre = (tags or {}).get(k)
        V.verify_stem(st, data, auto_fix=auto_fix, respect_choice=chosen,
                      tag=(lambda _d, pre=pre: pre) if pre else None)
        if auto_fix and k == "woodwinds" and not st.check.startswith("renamed:"):
            inst, name = V.winds_name(st.contains)
            if manual and was_inst in I.WINDS and {I.family_name(x) for x in st.contains if x in I.WINDS} <= {
                    I.family_name(was_inst)}:
                st.instrument, st.name = was_inst, ""
            elif inst:
                st.instrument, st.name = inst, name
            continue
        if auto_fix and (k == "other" or was_inst == "other" or st.key == "other"):
            if not st.contains:
                st.instrument, st.name = "", ""
                continue
            inst, _ = V.other_name(st.contains)
            fam = {I.family_name(x) for x in st.contains}
            if manual and was_inst not in ("", "other") and fam <= {I.family_name(was_inst)}:
                st.instrument, st.name = was_inst, ""          # l'instrument coché est bien seul
            elif inst:
                st.instrument = _learned_rename(feedback, inst) if not manual else inst
                st.name = ""
            else:
                st.instrument, st.name = "", ""                # plusieurs instruments : « Autres »
    if auto_fix:
        _merge_same_instrument(project, stems)
    project.save()


def _merge_same_instrument(project: Project, stems: dict | None) -> None:
    """Deux pistes visibles du même instrument (ex. le modèle « piano » a pris le vibraphone, qui est aussi
    dans « Autres ») : on les réunit en une seule piste."""
    groups: dict[str, list[str]] = {}
    for k, st in project.stems.items():
        if st.hidden or st.name or st.inst == "other":
            continue
        groups.setdefault(st.inst, []).append(k)
    for inst, keys in groups.items():
        if len(keys) < 2 or not any(project.stems[k].check.startswith("renamed:") for k in keys):
            continue
        keep = max(keys, key=lambda k: (not project.stems[k].check.startswith("renamed:"),
                                         project.stems[k].active_ratio))
        total = stems[keep] if stems is not None and keep in stems else project.load_stem(keep)
        for k in keys:
            if k == keep:
                continue
            d = stems.pop(k) if stems is not None and k in stems else project.load_stem(k)
            n = max(len(total), len(d))
            total = _fit_length(total, n) + _fit_length(d, n)
            old = project.stem_path(k)
            project.stems.pop(k)
            old.unlink(missing_ok=True)
        audio.save(project.stem_path(keep), total)
        if stems is not None:
            stems[keep] = total
        st = project.stems[keep]
        st.active_ratio = round(audio.active_ratio(total), 3)
        st.check = "merged"



def _learned_rename(feedback, detected: str) -> str:
    """Si l'utilisateur corrige souvent « X » en « Y », on propose directement Y."""
    if feedback is None:
        return detected
    counts = feedback.get_pref(f"rename.{detected}", {}) or {}
    if not counts:
        return detected
    best, n = max(counts.items(), key=lambda x: x[1])
    return best if best != detected and n >= 2 and n > counts.get(detected, 0) else detected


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


def harmonic_filter(x: np.ndarray, notes: list, floor: float = 0.0, n_harm: int = 40,
                    width_cents: float = 45.0) -> np.ndarray:
    """Ne garde que l'énergie aux harmoniques des notes jouées (masque en peigne qui suit les notes).

    C'est ce qui retire le mieux une fuite d'un autre instrument dans une piste mélodique : tout ce qui
    n'est pas à la hauteur d'une note de l'instrument (ou de ses harmoniques) disparaît."""
    import librosa
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    n = len(x)
    nfft, hop = 4096, 512
    freqs = np.fft.rfftfreq(nfft, 1 / SR)
    out = np.zeros_like(x)
    specs = [librosa.stft(x[:, c], n_fft=nfft, hop_length=hop) for c in range(x.shape[1])]
    T = specs[0].shape[1]
    times = librosa.frames_to_time(np.arange(T), sr=SR, hop_length=hop, n_fft=nfft)
    M = np.full((len(freqs), T), floor, dtype=np.float32)
    ratio = 2 ** (width_cents / 1200)
    df = freqs[1]
    for s0, e0, p in notes:
        f0 = 440.0 * 2 ** ((p - 69) / 12)
        cols = (times >= s0 - 0.03) & (times <= e0 + 0.08)
        if not cols.any():
            continue
        col_mask = np.zeros(len(freqs), dtype=np.float32)
        for h in range(1, n_harm + 1):
            fh = f0 * h
            if fh > 16000:
                break
            lo, hi = fh / ratio - df, fh * ratio + df
            col_mask[(freqs >= lo) & (freqs <= hi)] = 1.0
        M[:, cols] = np.maximum(M[:, cols], col_mask[:, None])
    M = uniform_filter1d(maximum_filter1d(M, 3, axis=0), 3, axis=0)       # bords doux
    M = uniform_filter1d(M, 3, axis=1)
    for c, S in enumerate(specs):
        out[:, c] = librosa.istft(S * M, hop_length=hop, length=n)
    return out.astype(np.float32)


def sharp_separation(segs: dict[str, np.ndarray], power: float = 3.0) -> dict[str, np.ndarray]:
    """Réattribue chaque point temps-fréquence à la piste où il est le plus fort (masque de Wiener
    « durci »). La somme des pistes ne change pas."""
    keys = list(segs)
    n = len(segs[keys[0]])
    S = {k: _stft(v) for k, v in segs.items()}
    total = sum(S.values())
    w = {k: np.abs(S[k]) ** power for k in keys}
    den = sum(w.values()) + 1e-12
    return {k: _istft(total * (w[k] / den), n) for k in keys}


def smooth_mask(stem: np.ndarray, mix: np.ndarray) -> np.ndarray:
    """Lisse le masque temps-fréquence de la piste pour réduire le son « métallique »."""
    from scipy.ndimage import uniform_filter

    n = len(stem)
    S, M = _stft(stem), _stft(mix)
    ratio = np.clip(np.abs(S) / (np.abs(M) + 1e-8), 0, 1)
    ratio = uniform_filter(ratio, size=(1, 3, 5))
    return _istft(M * ratio, n)


def detect_instruments(project: Project, progress: Progress = _noop) -> dict[str, float]:
    """Instruments reconnus dans le morceau entier (avant séparation, pour pré-cocher le mode manuel)."""
    progress(0.1, "Reconnaissance des instruments… (premier usage : téléchargement de 20 Mo)")
    try:
        scores = tag_audio(audio.load(project.source_wav))
    except Exception as exc:
        log.warning("Reconnaissance impossible : %s", exc)
        scores = {}
    project.detected = {k: round(v, 4) for k, v in scores.items()}
    project.save()
    progress(1.0, "Instruments reconnus")
    return project.detected


def suggested_instruments(detected: dict[str, float]) -> list[str]:
    """Instruments à pré-cocher : les 5 principaux (ils seront vérifiés après séparation) + ceux reconnus.

    Sur le morceau entier les scores sont plus faibles que sur une piste isolée : seuil réduit."""
    from musiparts.core import instruments as I

    out = ["vocals", "drums", "bass", "guitar", "piano"]
    for k, inst in I.CATALOG.items():
        if k in out or k == "other":
            continue
        if detected.get(k, 0.0) >= inst.threshold * 0.4:
            out.append(k)
    if detected and detected.get("vocals", 1.0) < 0.01:
        out.remove("vocals")
    return out
