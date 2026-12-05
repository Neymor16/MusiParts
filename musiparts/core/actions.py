"""Actions sur les pistes : renommer / changer d'instrument, fusionner, diviser, détailler.

Chaque action est enregistrée dans le journal (feedback) pour améliorer le logiciel."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np

from musiparts.core import audio
from musiparts.core import instruments as I
from musiparts.core.project import Project

Progress = Callable[[float, str], None]


def _noop(_p: float, _m: str) -> None:
    pass


def rename_stem(project: Project, key: str, instrument: str, name: str = "", feedback=None) -> None:
    """« Ce n'est pas le bon instrument » : change l'instrument (et donc la partition) et/ou le nom."""
    st = project.stems[key]
    old_inst, old_label = st.inst, st.label
    st.instrument = instrument
    st.name = name.strip() if name and name.strip() != I.get(instrument).name else ""
    st.check = "user"             # c'est l'utilisateur qui a tranché
    # la transcription existante doit être refaite avec les réglages du nouvel instrument
    if old_inst != instrument:
        project.scores.pop(key, None)
        for f in project.scores_dir.glob(f"{key}.notes.json"):
            f.unlink()
    project.save()
    if feedback is not None:
        feedback.add_rename(project.title, key, old_inst, instrument, st.label, old_label, st.scores)
        counts = feedback.get_pref(f"rename.{old_inst}", {}) or {}
        counts[instrument] = counts.get(instrument, 0) + 1
        feedback.set_pref(f"rename.{old_inst}", counts)


def merge_stems(project: Project, src: str, dst: str, feedback=None) -> None:
    """Fusionne la piste `src` dans `dst` (ex. « remettre dans Autres »)."""
    a, b = project.load_stem(src), project.load_stem(dst)
    n = max(len(a), len(b))
    total = _pad(a, n) + _pad(b, n)
    project.write_stem(dst, total)
    project.remove_stem(src)
    project.scores.pop(dst, None)
    project.save()
    _reverify(project, [dst])
    if feedback is not None:
        feedback.add_separation_flag(project=project.title, stem=src, start=0, end=n / audio.SR,
                                     error_type="merge", related_stem=dst, candidates=["merge"],
                                     chosen='{"strategy": "merge"}', accepted=1)


def _reverify(project: Project, keys: list[str]) -> None:
    from musiparts.core.separator import verify_project

    try:
        verify_project(project, auto_fix=False, keys=[k for k in keys if k in project.stems])
    except Exception:  # noqa: BLE001  la vérification est un plus
        pass


def unhide_stem(project: Project, key: str, feedback=None) -> None:
    project.stems[key].hidden = False
    project.save()
    if feedback is not None:
        feedback.add_separation_flag(project=project.title, stem=key, start=0, end=0, error_type="restored_hidden",
                                     candidates=[], chosen='{"strategy": "unhide"}', accepted=1)


def preview_split(project: Project, key: str, split_pitch: int | None = None, progress: Progress = _noop):
    from musiparts.core.split import auto_split_pitch, detect_notes, split_by_register

    data = project.load_stem(key)
    progress(0.1, "Repérage des notes de la piste…")
    notes = detect_notes(data)
    cut = split_pitch or auto_split_pitch(notes)
    progress(0.6, "Partage grave / aigu…")
    low, high, rest = split_by_register(data, cut, notes)
    progress(1.0, "Prêt")
    return {"low": low, "high": high, "rest": rest, "split": cut, "notes": len(notes)}


def apply_split(project: Project, key: str, parts: dict, low_inst: str, high_inst: str,
                low_name: str = "", high_name: str = "", feedback=None) -> tuple[str, str]:
    """« Des pistes sont mélangées » : remplace la piste par deux pistes (grave et aiguë)."""
    rest = parts["rest"]
    lo_key = project.new_key(low_inst if low_inst != "other" else f"{key}_grave")
    project.add_stem(lo_key, parts["low"], instrument=low_inst, name=low_name)
    hi_key = project.new_key(high_inst if high_inst != "other" else f"{key}_aigu")
    project.add_stem(hi_key, parts["high"], instrument=high_inst, name=high_name)
    if key == "other":
        project.write_stem("other", rest)
        project.stems["other"].instrument = ""
        project.stems["other"].name = ""
    elif "other" in project.stems:
        oth = project.load_stem("other")
        project.write_stem("other", oth + _pad(rest, len(oth)))
        project.remove_stem(key)
    else:
        project.add_stem("other", rest)
        project.remove_stem(key)
    project.save()
    _reverify(project, [lo_key, hi_key, "other"])
    if feedback is not None:
        feedback.add_separation_flag(project=project.title, stem=key, start=0, end=len(rest) / audio.SR,
                                     error_type="mixed", related_stem=f"{low_inst}|{high_inst}",
                                     candidates=["split_register"],
                                     chosen=f'{{"strategy": "split_register", "params": {{"split": {parts["split"]}}}}}',
                                     accepted=1)
    return lo_key, hi_key


def split_lead_backing(project: Project, key: str, engine, progress: Progress = _noop) -> str | None:
    """Sépare la voix principale des chœurs (modèle lourd : lent sur processeur)."""
    from musiparts.core.separator import MODEL_KARAOKE, _fit_length

    work = Path(tempfile.mkdtemp(prefix="musiparts_kar_"))
    try:
        data = project.load_stem(key)
        wav = audio.save(work / "v.wav", data)
        progress(0.02, "Voix principale / chœurs… (premier usage : téléchargement d'environ 900 Mo)")
        res = engine.run_model(MODEL_KARAOKE, wav, work / "out", progress=progress, lo=0.02, hi=0.95)
        lead = _fit_length(audio.load(res["vocals"]), len(data))
        backing = data - lead
        if audio.active_ratio(backing) < 0.02:
            return None
        project.write_stem(key, lead)
        bk = project.new_key("vocals_backing")
        project.add_stem(bk, backing, instrument="vocals", name="Chœurs")
        project.stems[key].name = "Voix principale"
        project.save()
        return bk
    finally:
        shutil.rmtree(work, ignore_errors=True)


def detail_drums(project: Project, key: str, engine, progress: Progress = _noop) -> list[str]:
    """Découpe la batterie (grosse caisse, caisse claire, toms, charleston, ride, crash) pour la partition."""
    from musiparts.core.separator import MODEL_DRUMSEP
    from musiparts.core.transcriber import DRUM_DETAIL, drum_detail_dir

    work = Path(tempfile.mkdtemp(prefix="musiparts_drum_"))
    try:
        data = project.load_stem(key)
        wav = audio.save(work / "d.wav", data)
        progress(0.02, "Batterie détaillée… (premier usage : téléchargement d'environ 440 Mo)")
        res = engine.run_model(MODEL_DRUMSEP, wav, work / "out", progress=progress, lo=0.02, hi=0.95)
        out_dir = drum_detail_dir(project)
        out_dir.mkdir(exist_ok=True)
        made = []
        for part, path in res.items():
            if part in DRUM_DETAIL:
                audio.save(out_dir / f"drums_{part}.flac", audio.load(path))
                made.append(part)
        project.scores.pop(key, None)
        project.save()
        return made
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _pad(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.zeros((n - len(x), x.shape[1]), dtype=x.dtype)])
