"""Nouveautés de la 1.0 : paramètres, rythme, nettoyage, apprentissage, signalement, ligne de lecture."""
import os

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSIPARTS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MUSIPARTS_PROJECTS", str(tmp_path / "projects"))
    from musiparts.core import settings

    settings.reset_cache()
    yield
    settings.reset_cache()


def _raw_with(notes, seconds=6.0):
    """Sortie d'analyse factice : du son aux hauteurs et instants donnés."""
    from basic_pitch.note_creation import model_frames_to_time

    n = 1
    while model_frames_to_time(n)[-1] < seconds:
        n *= 2
    t = model_frames_to_time(n)
    a = np.zeros((n, 88), dtype=np.float32)
    for s, e, p, lvl in notes:
        a[(t >= s) & (t < e), p - 21] = lvl
    return {"note": a, "onset": a * 0, "contour": np.zeros((n, 264), dtype=np.float32)}


def test_settings_roundtrip():
    from musiparts.core import settings

    assert settings.get("power") == "max"
    settings.set("power", "eco")
    settings.reset_cache()
    assert settings.get("power") == "eco"
    assert 1 <= settings.threads() <= (os.cpu_count() or 1)


def test_quantize_follows_variable_tempo():
    from musiparts.core.transcriber import quantize

    # tempo qui ralentit : 0.5 s puis 0.75 s par temps
    beats = [0.0, 0.5, 1.0, 1.5, 2.0, 2.75, 3.5, 4.25, 5.0]
    notes = [(b, b + 0.2, 60, 80) for b in beats]
    q = quantize(notes, 120.0, 0.0, 4, (beats, 0, 4))
    assert [x[0] for x in q] == [float(i) for i in range(len(beats))]


def test_cleanup_removes_ghost_and_keeps_real_notes():
    from musiparts.core.cleanup import clean_notes

    raw = _raw_with([(0.5, 1.5, 67, 0.9), (2.0, 3.0, 69, 0.9)])
    notes = [(0.5, 1.5, 67, 90), (2.0, 3.0, 69, 90), (3.6, 3.65, 50, 20)]   # dernière : parasite
    out, report = clean_notes(notes, raw, "flute", mono=True)
    pitches = [n[2] for n in out]
    assert 67 in pitches and 69 in pitches and 50 not in pitches
    assert sum(report.values()) >= 1


def test_learning_checks_corrections_before_using_them():
    from musiparts.core import learning

    raw = _raw_with([(0.5, 1.5, 67, 0.9)])
    # supprimer une note bien présente : refusé ; supprimer une note sans son : retenu
    assert not learning.verify_edit("delete", {"note": [0.5, 1.5, 67, 90]}, raw)[0]
    assert learning.verify_edit("delete", {"note": [2.0, 2.5, 40, 90]}, raw)[0]
    # ajouter une note qui ne sonne pas : refusé
    assert not learning.verify_edit("add", {"note": [3.0, 3.5, 80, 90]}, raw)[0]

    class P:
        title = "Essai"

    kept = learning.record_edit(P(), "s", "flute", "delete", {"note": [2.0, 2.5, 40, 90]}, raw,
                                [(0.5, 1.5, 67, 90)])
    assert kept
    learning.record_edit(P(), "s", "flute", "add", {"note": [3.0, 3.5, 80, 90]}, raw, [])
    rows = learning.samples("flute")
    assert len(rows) == 1 and rows[0]["label"] == 0
    zf, n = learning.export_shared(learning._dir() / "partage.zip")
    assert n == 1
    import zipfile

    txt = zipfile.ZipFile(zf).read("exemples.json").decode("utf-8")
    assert "Essai" not in txt          # titre anonymisé


def test_learning_trains_only_with_enough_consistent_examples():
    from musiparts.core import learning

    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        good = i % 2 == 0
        x = [0.8 if good else 0.1, 0.5, 0.7, 60, 0.6, 0.0, 1, -20]
        x = [v + rng.normal(0, 0.03) for v in x]
        rows.append({"inst": "violin", "verified": True, "label": int(good), "x": x})
    import json

    with open(learning._dir() / "exemples.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    info = learning.train("violin")
    assert info and info["active"]
    m = learning.load_model("violin")
    assert m is not None


def test_report_urls():
    from musiparts.core import report

    u = report.issue_url("Erreur : C:\\Users\\Hélène\\morceau.wav")
    assert u.startswith("https://github.com/Neymor16/MusiParts/issues/new")
    assert "H%C3%A9l%C3%A8ne" not in u        # chemin personnel retiré
    assert "labels=corrections" in report.share_url("3 corrections")


def test_extras_of_lists_other_families():
    from musiparts.core.extract import extras_of
    from musiparts.core.project import Stem

    st = Stem("vocals", "vocals.flac", instrument="vocals", contains=["vocals", "flute", "strings"])
    assert extras_of(st) == ["flute"]
    assert extras_of(Stem("other", "o.flac", instrument="other", contains=["flute"])) == []


def test_score_cursor_follows_notes(tmp_path):
    import music21 as m21

    from musiparts.core.render import cursor_at, musicxml_render

    s = m21.stream.Stream()
    for i in range(16):
        s.append(m21.note.Note(60 + i % 8, quarterLength=1))
    xml = s.write("musicxml", fp=str(tmp_path / "t.musicxml"))
    svgs, cur = musicxml_render(xml)
    assert svgs and len(cur) == 16
    a, b = cursor_at(cur, 0.0), cursor_at(cur, 1.5)
    assert a[0] == 0 and 0 < a[1] < b[1] < 1 and 0 < a[2] < a[3] < 1


def test_quality_dialog_numbers():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from musiparts.gui.dialogs import QualityOptionsDialog

    d = QualityOptionsDialog()
    ids = sorted(d.count_group.id(b) for b in d.count_group.buttons())
    assert ids == list(range(2, 17))
    d.count_group.button(7).click()
    assert d.values()[1] == 7
    app.processEvents()


def test_learning_stays_off_with_random_corrections():
    import json

    from musiparts.core import learning

    rng = np.random.default_rng(1)
    with open(learning._dir() / "exemples.jsonl", "w", encoding="utf-8") as f:
        for i in range(80):
            f.write(json.dumps({"inst": "cello", "verified": True, "label": int(rng.random() < 0.5),
                                "x": rng.normal(0, 1, len(learning.FEATURES)).tolist()}) + "\n")
    info = learning.train("cello")
    assert info and not info["active"]
    assert learning.load_model("cello") is None
