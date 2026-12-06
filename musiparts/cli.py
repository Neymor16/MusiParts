"""Ligne de commande : même moteur que l'interface (utile pour les tests et l'automatisation).

Exemples :
  MusiParts.exe separer "chanson.mp3" --mode quality
  MusiParts.exe separer "https://youtu.be/..." --transcrire
  MusiParts.exe transcrire <dossier_projet> --piste vocals
  MusiParts.exe journal --export journal.zip
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _progress(p: float, msg: str) -> None:
    print(f"[{int(p * 100):3d} %] {msg}", flush=True)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="musiparts", description="MusiParts en ligne de commande")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("separer", help="importer un morceau et séparer ses pistes")
    s.add_argument("source", help="fichier audio ou lien")
    s.add_argument("--mode", choices=["fast", "quality", "max"], default="fast")
    s.add_argument("--dossier", type=Path, help="dossier des projets")
    s.add_argument("--transcrire", action="store_true", help="transcrire aussi chaque piste")
    s.add_argument("--instruments", help="mode manuel : instruments présents, séparés par des virgules "
                                         "(ex. vocals,drums,bass,violin,cello)")

    t = sub.add_parser("transcrire", help="transcrire les pistes d'un projet")
    t.add_argument("projet", type=Path)
    t.add_argument("--piste", action="append", help="clé de piste (vocals, bass…) ; toutes par défaut")
    t.add_argument("--pdf", action="store_true")

    j = sub.add_parser("journal", help="statistiques et export du journal d'erreurs")
    j.add_argument("--export", type=Path)

    st = sub.add_parser("selftest", help="vérifie que les composants embarqués se chargent")
    st.add_argument("--separation", action="store_true",
                    help="sépare aussi un court extrait synthétique (vérifie la carte graphique)")

    a = ap.parse_args(argv)

    if a.cmd == "selftest":
        return selftest(a.separation)

    if a.cmd == "separer":
        from musiparts.core.importer import import_source
        from musiparts.core.project import Project
        from musiparts.core.separator import SeparationEngine
        from musiparts.paths import default_projects_dir

        root = a.dossier or default_projects_dir()
        proj = Project.create(root, "import")
        res = import_source(a.source, proj.source_wav, _progress)
        proj.title, proj.source = res.title, res.source
        proj.save()
        from musiparts.core.feedback import FeedbackLog

        selected = [x.strip() for x in a.instruments.split(",")] if a.instruments else None
        SeparationEngine().separate(proj, a.mode, _progress, selected=selected, feedback=FeedbackLog())
        print(f"Projet : {proj.folder}")
        for st in proj.stems.values():
            flag = " (écartée : probablement vide)" if st.hidden else ""
            print(f"  - {st.label:22s} {proj.folder / st.file}{flag}")
        if a.transcrire:
            _transcribe_all(proj, None, pdf=False)
        return 0

    if a.cmd == "transcrire":
        from musiparts.core.project import Project

        proj = Project.load(a.projet)
        _transcribe_all(proj, a.piste, a.pdf)
        return 0

    if a.cmd == "journal":
        from musiparts.core.feedback import FeedbackLog

        log = FeedbackLog()
        print(log.stats())
        if a.export:
            print("Exporté :", log.export(a.export))
        return 0
    return 1


def _transcribe_all(proj, keys, pdf: bool) -> None:
    from musiparts.core.feedback import FeedbackLog
    from musiparts.core.transcriber import export_score, learned_params, transcribe

    log = FeedbackLog()
    for key in keys or proj.visible():
        tr = transcribe(proj, key, learned_params(proj.stems[key].inst, log), _progress, log)
        files = export_score(proj, tr)
        if pdf:
            from musiparts.core.render import musicxml_to_svgs, svgs_to_pdf

            files["pdf"] = svgs_to_pdf(musicxml_to_svgs(files["musicxml"]), files["musicxml"].with_suffix(".pdf"))
        for kind, f in files.items():
            print(f"  {key:8s} {kind:9s} {f}")


def selftest(separation: bool = False) -> int:
    ok = True
    checks = [
        ("ffmpeg", lambda: __import__("musiparts.paths", fromlist=["x"]).ffmpeg_exe()),
        ("yt-dlp", lambda: __import__("yt_dlp").version.__version__),
        ("torch", lambda: __import__("torch").__version__),
        ("audio-separator", lambda: __import__("audio_separator.separator", fromlist=["Separator"]).Separator.__name__),
        ("basic-pitch", lambda: str(__import__("basic_pitch").ICASSP_2022_MODEL_PATH)),
        ("music21", lambda: __import__("music21").VERSION_STR),
        ("verovio", lambda: __import__("verovio").toolkit().getVersion()),
        ("tagger", lambda: __import__("musiparts.core.tagger", fromlist=["x"]).labels()[0]),
        ("Qt", lambda: __import__("PySide6").__version__),
        ("sons instruments", _check_instrument_sound),
        ("partition", _check_score),
        ("rythme", _check_rhythm),
        ("DirectML", lambda: __import__("musiparts.core.separator", fromlist=["x"]).dml_status()),
        ("calcul sur", lambda: __import__("musiparts.core.separator", fromlist=["x"]).compute_device()[1]),
    ]
    for name, fn in checks:
        try:
            print(f"OK   {name:16s} {fn()}")
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"FAIL {name:16s} {exc!r}")
    if separation:
        ok = _selftest_separation() and ok
    return 0 if ok else 1


def _check_rhythm() -> str:
    """Morceau synthétique à 100 BPM en 4/4 avec une levée d'un temps : tempo et premier temps."""
    import tempfile
    from pathlib import Path

    import numpy as np

    from musiparts.core import audio, synth
    from musiparts.core.rhythm import analyze

    beat = 0.6
    notes = []
    chords = [[48, 60, 64, 67], [53, 60, 65, 69], [55, 59, 62, 67], [48, 60, 64, 67]]
    notes.append((0.5, 0.5 + beat * 0.9, 67, 70))                  # levée
    for bar in range(10):
        for b in range(4):
            t = 0.5 + beat * (1 + bar * 4 + b)
            ch = chords[bar % 4]
            if b == 0:
                notes += [(t, t + beat * 1.9, p, 110) for p in ch]   # premier temps : accord long et appuyé
            else:
                notes.append((t, t + beat * 0.8, ch[1 + b % 3] + 12, 60))
    y = synth.render_notes(notes, int((0.5 + beat * 44) * audio.SR), program=0)
    wav = audio.save(Path(tempfile.mkdtemp()) / "r.wav", y)
    r = analyze(wav)
    if not r.beats or abs(r.tempo - 100) > 4:
        raise RuntimeError(f"tempo {r.tempo} au lieu de 100 ({r.engine})")
    down = r.beats[r.downbeat]
    ok = min(abs(down - (0.5 + beat * (1 + 4 * k))) for k in range(10)) < 0.1
    from musiparts.core import rhythm

    if r.engine != "beat-this" and rhythm.beat_this_checkpoint() is not None:
        raise RuntimeError(f"modèle Beat This présent mais inutilisable : {rhythm.LAST_ERROR or 'raison inconnue'}")
    return f"{r.tempo:.0f} BPM, {r.beats_per_bar}/4, premier temps {'juste' if ok else 'décalé'} ({r.engine})"


def _check_score() -> str:
    """Chaîne complète de la partition (music21 → MusicXML → Verovio) dans un dossier avec accents."""
    import shutil
    import tempfile
    from pathlib import Path

    from musiparts.core.project import Project, Stem
    from musiparts.core.render import musicxml_to_svgs
    from musiparts.core.transcriber import TrParams, Transcription, export_score

    root = Path(tempfile.mkdtemp()) / "Hélène à l'école"
    try:
        p = Project.create(root, "Essai é")
        p.tempo = 120.0
        p.stems["piano"] = Stem(key="piano", file="stems/piano.flac")
        notes = [(i * 0.5, i * 0.5 + 0.45, 60 + (i * 5) % 12, 90) for i in range(16)]
        files = export_score(p, Transcription("piano", TrParams(), notes, "piano"))
        svgs = musicxml_to_svgs(files["musicxml"])
        if not svgs:
            raise RuntimeError("aucune page dessinée")
        return f"{len(svgs)} page(s)"
    finally:
        shutil.rmtree(root.parent, ignore_errors=True)


def _check_instrument_sound() -> str:
    """Le lecteur de partition joue-t-il le vrai son des instruments (banque GeneralUser GS) ?"""
    import numpy as np

    from musiparts.core import synth
    from musiparts.paths import soundfont_path

    sf = soundfont_path()
    if sf is None:
        raise RuntimeError("banque de sons absente")
    if not synth.instrument_sound_available():
        raise RuntimeError("tinysoundfont indisponible")
    a = synth.render_one(57, 42)      # violoncelle
    if float(np.abs(a).max()) < 0.05:
        raise RuntimeError("son muet")
    return f"{sf.name} ({sf.stat().st_size // 1_000_000} Mo)"


def _selftest_separation() -> bool:
    """Sépare 6 s de signal synthétique avec HT-Demucs (et la carte graphique si elle est disponible)."""
    import tempfile
    import time
    from pathlib import Path

    import numpy as np

    from musiparts.core import audio
    from musiparts.core import separator as S

    t = np.arange(6 * audio.SR) / audio.SR
    y = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sign(np.sin(2 * np.pi * 2 * t)) * (np.random.rand(len(t)) - 0.5)
    work = Path(tempfile.mkdtemp())
    wav = audio.save(work / "x.wav", np.stack([y, y], 1).astype(np.float32))
    dev = S.compute_device()[1]
    t0 = time.time()
    try:
        res = S.SeparationEngine().run_model(S.MODEL_6S, wav, work / "out")
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL séparation      {exc!r}")
        return False
    used = S.compute_device()[1]
    note = "" if used == dev else f" (échec sur {dev}, refait sur {used})"
    print(f"OK   séparation       {len(res)} pistes en {time.time() - t0:.0f} s sur {used}{note}")
    return True


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
