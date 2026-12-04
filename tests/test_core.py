"""Tests du moteur (sans téléchargement de modèle de séparation)."""
from pathlib import Path

import numpy as np
import pytest

from musiparts.core import audio
from musiparts.core.audio import SR


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSIPARTS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MUSIPARTS_PROJECTS", str(tmp_path / "projects"))


def melody(notes=(60, 62, 64, 65, 67), dur=0.9, sr=SR):
    t = np.arange(int(sr * len(notes))) / sr
    y = np.zeros_like(t)
    for i, n in enumerate(notes):
        f = 440 * 2 ** ((n - 69) / 12)
        s = (t >= i) & (t < i + dur)
        y[s] += 0.4 * np.sin(2 * np.pi * f * t[s]) * np.exp(-2 * (t[s] - i))
    return np.stack([y, y], 1).astype(np.float32)


def make_project(tmp_path, stems):
    from musiparts.core.project import Project, Stem

    p = Project.create(tmp_path / "projects", "Test")
    mix = sum(stems.values())
    audio.save(p.source_wav, mix)
    for k, v in stems.items():
        audio.save(p.folder / f"stems/{k}.flac", v)
        p.stems[k] = Stem(k, f"stems/{k}.flac", "htdemucs_6s.yaml", 0.5)
    p.save()
    return p


def test_project_roundtrip_and_undo(tmp_path):
    from musiparts.core.project import Project

    m = melody()
    p = make_project(tmp_path, {"piano": m, "other": m * 0.1})
    q = Project.load(p.folder)
    assert list(q.stems) == ["piano", "other"]
    q.write_stem("piano", m * 0.5)
    assert q.stems["piano"].corrections == 1
    assert q.undo_stem("piano")
    assert np.allclose(q.load_stem("piano"), m, atol=1e-3)


def test_antileak_keeps_mix_constant():
    from musiparts.core.separator import antileak

    rng = np.random.default_rng(0)
    a = melody()[: SR * 2]
    b = (rng.standard_normal(a.shape) * 0.1).astype(np.float32)
    leaked = a + 0.3 * b
    t, l2 = antileak(leaked, b, 1.0)
    assert np.allclose(t + l2, leaked + b, atol=1e-4)
    assert audio.rms_db(t - a) < audio.rms_db(leaked - a)


def test_move_candidate_and_apply(tmp_path):
    from musiparts.core.separator import SeparationEngine, apply_candidate

    m = melody()
    p = make_project(tmp_path, {"piano": m, "guitar": np.zeros_like(m)})
    cands = SeparationEngine().candidates(p, "piano", "wrong_instrument", 1.0, 3.0, "guitar", ["move"])
    assert len(cands) == 1
    apply_candidate(p, cands[0])
    g = p.load_stem("guitar")
    assert audio.rms_db(g[int(1.5 * SR):int(2.5 * SR)]) > -40
    assert audio.rms_db(p.load_stem("piano")[int(1.5 * SR):int(2.5 * SR)]) < -60


def test_transcription_finds_melody(tmp_path):
    from musiparts.core.transcriber import TrParams, Transcription, transcribe

    p = make_project(tmp_path, {"piano": melody()})
    tr = transcribe(p, "piano", TrParams(min_ms=80))
    pitches = [n[2] for n in sorted(tr.notes)]
    assert pitches[:5] == [60, 62, 64, 65, 67]
    assert Transcription.load(p, "piano").notes == tr.notes


def test_region_variants_change_only_region(tmp_path):
    from musiparts.core.transcriber import TrParams, retranscribe_region, transcribe, variants_for

    p = make_project(tmp_path, {"piano": melody()})
    tr = transcribe(p, "piano", TrParams(min_ms=80))
    vs = variants_for("pitch", tr.params, False)
    lab, params, octave = vs[0]
    assert octave == -1
    out = retranscribe_region(p, tr, 1.5, 3.5, params, octave)
    before = {n for n in tr.notes if not (1.5 <= n[0] < 3.5)}
    assert before <= set(out)
    inside = [n[2] for n in out if 1.5 <= n[0] < 3.5]
    assert inside == [64 - 12, 65 - 12]


def test_monophonic():
    from musiparts.core.transcriber import monophonic

    notes = [(0.0, 1.0, 60, 50), (0.01, 1.0, 64, 90), (0.5, 1.5, 67, 80)]
    out = monophonic(notes)
    assert [n[2] for n in out] == [64, 67]
    assert out[0][1] == 0.5


def test_score_export_and_render(tmp_path):
    from musiparts.core.render import musicxml_to_svgs, svgs_to_pdf
    from musiparts.core.transcriber import TrParams, Transcription, export_score

    p = make_project(tmp_path, {"piano": melody()})
    p.tempo, p.beat_offset = 120.0, 0.0
    tr = Transcription("piano", TrParams(), [(0.0, 0.5, 60, 80), (0.5, 1.0, 64, 80), (1.0, 2.0, 48, 80)])
    files = export_score(p, tr)
    assert files["midi"].exists() and files["musicxml"].exists()
    xml = files["musicxml"].read_text(encoding="utf-8")
    assert "<voice>0</voice>" not in xml
    svgs = musicxml_to_svgs(files["musicxml"])
    assert svgs and "<svg class=\"definition-scale\"" not in svgs[0]
    pdf = svgs_to_pdf(svgs, tmp_path / "out.pdf")
    assert pdf.stat().st_size > 1000


def test_drum_score(tmp_path):
    from musiparts.core.transcriber import TrParams, Transcription, export_score

    p = make_project(tmp_path, {"drums": melody()})
    p.tempo = 100.0
    tr = Transcription("drums", TrParams(), [(0.0, 0.1, 36, 100), (0.6, 0.7, 38, 100), (0.6, 0.65, 42, 80)])
    files = export_score(p, tr)
    assert files["musicxml"].exists()


def test_feedback_learning(tmp_path):
    from musiparts.core.feedback import FeedbackLog
    from musiparts.core.transcriber import TrParams, learn_from_choice, learned_params

    log = FeedbackLog(tmp_path / "j.sqlite")
    for _ in range(3):
        fid = log.add_separation_flag(project="x", stem="bass", start=0, end=1, error_type="leak",
                                      candidates=["antileak", "alt_model", "precise"])
        log.resolve_separation_flag(fid, "alt_model")
    assert log.ranked_strategies("bass", "leak", ["antileak", "alt_model", "precise"])[0] == "alt_model"

    base = learned_params("vocals", log)
    learn_from_choice(log, "vocals", "extra", TrParams(onset=0.8, frame=0.5, min_ms=200, mono=True))
    after = learned_params("vocals", log)
    assert base.onset < after.onset < 0.8
    zip_path = log.export(tmp_path / "j.zip")
    assert zip_path.stat().st_size > 100


def test_spotify_query(monkeypatch):
    from musiparts.core import importer

    page = ('<meta property="og:title" content="Bohemian Rhapsody"/>'
            '<meta property="og:description" content="Queen · A Night at the Opera · Song · 1975"/>')

    class R:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return page.encode()

    monkeypatch.setattr(importer.urllib.request, "urlopen", lambda *a, **k: R())
    assert importer.spotify_to_query("https://open.spotify.com/track/abc") == "Queen Bohemian Rhapsody"


def test_local_import(tmp_path):
    from musiparts.core.importer import import_source

    src = audio.save(tmp_path / "in.flac", melody())
    res = import_source(str(src), tmp_path / "out.wav")
    assert res.wav_path.exists() and res.title == "in"


def test_streams_redirected_when_missing(monkeypatch, tmp_path):
    import sys

    from musiparts.__main__ import _ensure_std_streams

    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    _ensure_std_streams()
    print("progression")          # ne doit plus lever « 'NoneType' object has no attribute 'write' »
    sys.stderr.write("ok\n")
    import tqdm

    for _ in tqdm.tqdm(range(3)):
        pass
    assert (tmp_path / "home" / "logs" / "musiparts.log").exists()
