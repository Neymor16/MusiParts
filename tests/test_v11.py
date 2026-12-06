"""1.1 : Nettoyeur, Très haute qualité, corrections de pistes ajoutées."""
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSIPARTS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MUSIPARTS_PROJECTS", str(tmp_path / "projects"))


def test_ensemble_keeps_mix_sum():
    from musiparts.core.separator import ensemble_stems

    rng = np.random.default_rng(0)
    mix = rng.normal(0, 0.1, (1000, 2)).astype(np.float32)
    a = {"vocals": mix * 0.6, "other": mix * 0.4}
    b = {"vocals": mix * 0.3, "other": mix * 0.7}
    out = ensemble_stems(a, b)
    assert np.allclose(out["vocals"] + out["other"], mix, atol=1e-5)
    assert not np.allclose(out["vocals"], a["vocals"])


def test_transfer_share_keeps_proportion():
    from musiparts.core.audio import SR
    from musiparts.core.separator import transfer_share

    t = np.arange(SR) / SR
    hi = np.sin(2 * np.pi * 1200 * t)[:, None].repeat(2, 1).astype(np.float32) * 0.3
    lo = np.sin(2 * np.pi * 150 * t)[:, None].repeat(2, 1).astype(np.float32) * 0.3
    out = transfer_share(hi, hi + lo, (hi + lo) * 2.0)   # nouvelle version deux fois plus forte
    spec = np.abs(np.fft.rfft(out[:, 0]))
    f = np.fft.rfftfreq(len(out), 1 / SR)
    assert spec[np.argmin(abs(f - 1200))] > 20 * spec[np.argmin(abs(f - 150))]


def test_cleaner_fills_tiny_gaps():
    from musiparts.core.cleanup import clean_notes
    from tests.test_v1 import _raw_with

    raw = _raw_with([(0.5, 1.0, 67, 0.9), (1.05, 1.5, 69, 0.9)])
    out, rep = clean_notes([(0.5, 0.98, 67, 90), (1.05, 1.5, 69, 90)], raw, "flute", mono=True, beat=0.5,
                           rules={"silences"})
    assert out[0][1] == pytest.approx(1.05) and rep["silences"] == 1


def test_out_of_range_ghost_is_removed_not_moved():
    from musiparts.core.cleanup import clean_notes
    from tests.test_v1 import _raw_with

    raw = _raw_with([(0.5, 1.5, 67, 0.9)])
    out, _ = clean_notes([(0.5, 1.5, 67, 90), (2.0, 2.05, 50, 20)], raw, "flute", mono=True)
    assert [n[2] for n in out] == [67]


def test_clean_summary_text():
    from musiparts.gui.scores_page import _clean_summary

    before = [(0.0, 0.5, 60, 90), (1.0, 1.02, 90, 20), (2.0, 2.5, 62, 90)]
    after = [(0.0, 0.5, 60, 90), (2.0, 2.5, 74, 90), (3.0, 3.5, 64, 80)]
    msg = _clean_summary(before, after, (0.0, 4.0))
    assert "1 note(s) parasite(s)" in msg and "1 note(s) oubliée(s)" in msg and "1 note(s) corrigée(s)" in msg


def test_harmonic_filter_removes_foreign_note():
    from musiparts.core.audio import SR
    from musiparts.core.separator import harmonic_filter

    t = np.arange(2 * SR) / SR
    a4 = np.sin(2 * np.pi * 440 * t)              # note de l'instrument (la 4)
    eb = np.sin(2 * np.pi * 311.1 * t)            # fuite : mi bémol 4
    x = np.stack([a4 + eb] * 2, 1).astype(np.float32) * 0.2
    y = harmonic_filter(x, [(0.0, 2.0, 69)])
    spec = np.abs(np.fft.rfft(y[SR // 2: 3 * SR // 2, 0]))
    f = np.fft.rfftfreq(SR, 1 / SR)
    assert spec[np.argmin(abs(f - 440))] > 30 * spec[np.argmin(abs(f - 311.1))]
