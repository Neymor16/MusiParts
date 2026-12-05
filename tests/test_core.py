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


# ---------------------------------------------------------------- V1.1

def test_instrument_catalog_and_detection():
    from musiparts.core import instruments as I

    assert I.get("inconnu").key == "other"
    for k, inst in I.CATALOG.items():
        assert inst.key == k and inst.color.startswith("#") and inst.fmin < inst.fmax
    labels = ["Violin, fiddle", "Singing", "Speech"]
    probs = np.zeros((20, 3), dtype=np.float32)
    probs[:, 0] = 0.6
    scores = I.detect_scores(probs, labels)
    assert I.present(scores, "violin")
    assert not I.present(scores, "vocals")


def test_split_by_register_sums_to_original():
    from musiparts.core.split import auto_split_pitch, split_by_register

    lo = melody((40, 40, 41, 43))
    hi = melody((76, 77, 79, 81))
    mix = lo + hi
    notes = [(i, i + 0.9, p, 80) for i, p in enumerate((40, 40, 41, 43))] + \
            [(i, i + 0.9, p, 80) for i, p in enumerate((76, 77, 79, 81))]
    cut = auto_split_pitch(notes)
    assert 43 < cut < 76
    low, high, rest = split_by_register(mix, cut, notes)
    assert np.allclose(low + high + rest, mix, atol=1e-4)
    # chaque moitié récupère surtout son registre
    assert np.abs(low - lo).mean() < np.abs(low - hi).mean()
    assert np.abs(high - hi).mean() < np.abs(high - lo).mean()


def test_separation_doubts_and_remove_zone():
    from musiparts.core.doubts import remove_zone, separation_doubts

    a = melody((60, 62, 64, 65, 67, 69, 71, 72))
    b = np.zeros_like(a)
    b[3 * SR:4 * SR] = a[3 * SR:4 * SR] * 0.9   # la même note fuit dans l'autre piste
    zones = separation_doubts({"x": a, "y": b})
    assert set(zones) == {"x", "y"}
    for zs in zones.values():
        for z in zs:
            assert z[0] < z[1]
    assert remove_zone([[1, 2], [5, 6]], 1.5, 3) == [[5, 6]]


def test_rename_merge_unhide(tmp_path):
    from musiparts.core.actions import merge_stems, rename_stem, unhide_stem
    from musiparts.core.feedback import FeedbackLog

    p = make_project(tmp_path, {"other": melody(), "vocals": melody()})
    log = FeedbackLog(tmp_path / "fb.db")
    rename_stem(p, "other", "violin", feedback=log)
    assert p.stems["other"].inst == "violin" and p.stems["other"].label == "Violon"
    assert log.get_pref("rename.other")["violin"] == 1
    p.stems["vocals"].hidden = True
    unhide_stem(p, "vocals", feedback=log)
    assert not p.stems["vocals"].hidden
    merge_stems(p, "vocals", "other", feedback=log)
    assert "vocals" not in p.stems
    assert np.allclose(p.load_stem("other"), melody() * 2, atol=1e-3)


def test_score_transposition_and_settings(tmp_path):
    import music21 as m21

    from musiparts.core.transcriber import build_score, preset_for

    notes = [(i * 0.5, i * 0.5 + 0.45, 60 + i, 80) for i in range(8)]
    sc = build_score(notes, 120, 0, "clarinet", preset_for("clarinet").params, "T", time_sig="3/4", key_sharps=2)
    part = sc.parts[0]
    first = part.recurse().notes.first()
    assert first.pitch.midi == 62                       # clarinette en si bémol : +2
    assert part.recurse().getElementsByClass(m21.meter.TimeSignature).first().ratioString == "3/4"
    assert part.recurse().getElementsByClass(m21.key.KeySignature).first().sharps == 4  # ré (concert) -> mi écrit
    # voix grave -> clé de fa
    low = [(i * 0.5, i * 0.5 + 0.45, 45 + i % 3, 80) for i in range(8)]
    sc = build_score(low, 120, 0, "vocals", preset_for("vocals").params, "T")
    assert isinstance(sc.parts[0].recurse().getElementsByClass(m21.clef.Clef).first(), m21.clef.BassClef)


def test_verification_judge():
    from musiparts.core import verify as V

    # piste « Guitare » qui contient en fait des violoncelles -> renommée
    sc = {"cello": 0.33, "violin": 0.28, "guitar": 0.07, "bass": 0.22}
    check, new = V.judge("guitar", "guitar", sc, -30, False)
    assert check == "renamed:Guitare" and new == "cello"
    # piste « Piano » qui est un célesta
    check, new = V.judge("piano", "piano", {"mallets": 0.22, "piano": 0.09}, -30, False)
    assert new == "mallets"
    # vraie guitare
    assert V.judge("guitar", "guitar", {"guitar": 0.4, "violin": 0.05}, -25, False) == ("ok", None)
    # piste quasi vide : fuites
    assert V.judge("drums", "drums", {"drums": 0.005, "guitar": 0.03}, -40, False)[0] == "hidden_leak"
    # « Autres » : jamais renommée par judge, son nom vient de son contenu
    assert V.judge("other", "other", {"violin": 0.4}, -20, True) == ("ok", None)
    assert V.other_name(["violin"])[0] == "violin"
    assert V.other_name(["violin", "flute", "guitar"])[0] == ""
    assert V.other_name(["violin", "cello"])[0] == "violin"       # même famille (cordes)


def test_verify_stem_fills_contains(tmp_path):
    from musiparts.core import verify as V
    from musiparts.core.project import Stem

    st = Stem("other", "stems/other.flac")
    starts = np.array([0.0, 2.5, 5.0])
    pw = {"violin": np.array([0.5, 0.5, 0.0]), "flute": np.array([0.0, 0.3, 0.4])}
    V.verify_stem(st, melody(), tag=lambda d: ({"violin": 0.5, "flute": 0.4}, starts, pw))
    assert st.contains == ["violin", "flute"]
    assert st.presence["violin"] == [[0.0, 5.0]]
    assert "violon" in V.describe(st) and "flûte" in V.describe(st)


def test_stem_key_uses_last_parenthesis():
    from musiparts.core.separator import stem_key

    assert stem_key("mix_(Instrumental)_model_bs_roformer_ep_317_sdr_12_(Drums)_htdemucs_6s.flac") == "drums"
    assert stem_key("mix_(Vocals)_model_bs_roformer_ep_317_sdr_12.wav") == "vocals"
    assert stem_key("x_(No Woodwinds)_17_HP-Wind_Inst-UVR.wav") == "no_woodwinds"
    assert stem_key("sans_parentheses.wav") is None


def test_winds_naming():
    from musiparts.core import verify as V

    assert V.winds_name(["clarinet", "trombone", "trumpet"]) == ("woodwinds", "Vents (bois et cuivres)")
    assert V.winds_name(["flute"]) == ("flute", "")
    assert V.winds_name(["trumpet", "brass"])[0] == "trumpet"
    # une piste « vents » qui contient des cuivres n'est pas « fausse »
    assert V.judge("woodwinds", "clarinet", {"clarinet": 0.39, "brass": 0.34, "trombone": 0.2}, -25, False)[0] == "ok"


def test_manual_choice_is_respected():
    from musiparts.core import verify as V
    from musiparts.core.project import Stem

    st = Stem("violin", "stems/violin.flac", instrument="violin")
    tag = lambda d: ({"flute": 0.4, "violin": 0.01}, np.array([0.0]), {"flute": np.array([0.4])})
    V.verify_stem(st, melody(), tag=tag, respect_choice=True)
    assert st.inst == "violin" and st.check == "mismatch:flute"
    assert "flûte" in V.describe(st)
    st2 = Stem("guitar", "stems/guitar.flac")
    V.verify_stem(st2, melody(), tag=tag)
    assert st2.inst == "flute" and st2.check == "renamed:Guitare"


def test_autofix_sharpen_reduces_bleed_and_keeps_sum():
    from musiparts.core.autofix import sharpen

    t = np.arange(SR * 2) / SR
    a = 0.4 * np.sin(2 * np.pi * 440 * t)
    b = 0.4 * np.sin(2 * np.pi * 1250 * t)
    st = lambda x: np.stack([x, x], 1).astype(np.float32)
    seg = {"x": st(a + 0.3 * b), "y": st(0.7 * b)}      # x « bave » : il contient 30 % de y
    out = sharpen(seg)
    assert np.allclose(out["x"] + out["y"], seg["x"] + seg["y"], atol=1e-4)
    leak_before = np.abs(np.fft.rfft(seg["x"][:, 0]))[2500]
    leak_after = np.abs(np.fft.rfft(out["x"][:, 0]))[2500]
    assert leak_after < 0.2 * leak_before


def test_presence_ratio_and_register_pair():
    from musiparts.core.separator import _register_pair, presence_ratio

    mix = melody()
    assert presence_ratio(mix, mix) > 0.5
    assert presence_ratio(mix * 0.001, mix) == 0.0          # simple fuite, 60 dB sous le mélange
    assert _register_pair(["violin", "cello"]) == ("cello", "violin")
    assert _register_pair(["violin", "viola"]) is None or _register_pair(["violin", "viola"])[1] == "violin"
    assert _register_pair(["violin"]) is None


def test_fit_track_count():
    """Nombre de pistes demandé : on regroupe les moins présentes, ou on reprend celles écartées par les 10 %."""
    import numpy as np

    from musiparts.core.audio import SR
    from musiparts.core.separator import SeparationEngine

    n = SR * 10
    mix = np.zeros((n, 2), dtype=np.float32)

    def part(seconds):
        x = np.zeros((n, 2), dtype=np.float32)
        x[: int(seconds * SR)] = 0.2 * np.sin(np.arange(int(seconds * SR)) * 0.05)[:, None]
        return x

    eng = SeparationEngine.__new__(SeparationEngine)
    stems = {"drums": part(9), "bass": part(6), "piano": part(3), "other": part(5)}
    for v in stems.values():
        mix += v
    eng._moved_audio = {}
    moved = eng._fit_track_count(stems, set(), mix, 2, set(), False, [], 0.02)
    assert set(stems) == {"drums", "other"} and set(moved) == {"bass", "piano"}

    stems = {"drums": part(9), "other": part(5) + part(0.5)}
    eng._moved_audio = {"guitar": part(0.5)}
    moved = eng._fit_track_count(stems, set(), mix, 4, set(), False, ["guitar"], 0.02)
    assert "guitar" in stems and moved == []          # 3 pistes seulement : on ne fabrique rien de plus
