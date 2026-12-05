"""Reconnaissance des sons (AudioSet, 527 classes) avec EfficientAT MobileNet (MIT, F. Schmid).

Le modèle (≈ 20 Mo) est téléchargé au premier usage depuis les versions publiées du projet EfficientAT.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

SR_TAG = 32000
MODEL_NAME = "mn10_as"
_HERE = Path(__file__).resolve().parent

_MODEL = None
_MEL = None
LABELS: list[str] = []


def labels() -> list[str]:
    global LABELS
    if not LABELS:
        with open(_HERE / "class_labels_indices.csv", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        LABELS = [r[2] for r in rows[1:]]
    return LABELS


def _mel_banks(n_mels: int, n_fft: int, sr: int, fmin: float, fmax: float):
    """Bancs de filtres mel au format Kaldi (repris de torchaudio.compliance.kaldi, licence BSD-2)."""
    import math

    import torch

    def mel(f):
        return 1127.0 * (1.0 + f / 700.0).log()

    num_fft_bins = n_fft / 2
    mel_low = 1127.0 * math.log(1.0 + fmin / 700.0)
    mel_high = 1127.0 * math.log(1.0 + fmax / 700.0)
    delta = (mel_high - mel_low) / (n_mels + 1)
    b = torch.arange(n_mels).unsqueeze(1)
    left = mel_low + b * delta
    center = mel_low + (b + 1.0) * delta
    right = mel_low + (b + 2.0) * delta
    m = mel(sr / n_fft * torch.arange(num_fft_bins)).unsqueeze(0)
    up = (m - left) / (center - left)
    down = (right - m) / (right - center)
    bins = torch.max(torch.zeros(1), torch.min(up, down))
    return torch.nn.functional.pad(bins, (0, 1), mode="constant", value=0)


class _Mel:
    def __init__(self, n_mels=128, sr=SR_TAG, win_length=800, hop=320, n_fft=1024):
        import torch

        self.n_fft, self.hop, self.win = n_fft, hop, win_length
        self.window = torch.hann_window(win_length, periodic=False)
        self.pre = torch.as_tensor([[[-.97, 1]]])
        self.basis = _mel_banks(n_mels, n_fft, sr, 0.0, sr // 2 - 1000)

    def __call__(self, x):
        import torch

        x = torch.nn.functional.conv1d(x.unsqueeze(1), self.pre).squeeze(1)
        x = torch.stft(x, self.n_fft, hop_length=self.hop, win_length=self.win, center=True,
                       normalized=False, window=self.window, return_complex=True)
        x = x.abs() ** 2
        mel = torch.matmul(self.basis, x)
        return ((mel + 0.00001).log() + 4.5) / 5.0


def _load():
    global _MODEL, _MEL
    if _MODEL is None:
        import torch

        from musiparts.core.tagger import mn_model
        from musiparts.paths import models_dir

        mn_model.model_dir = str(models_dir())
        url = mn_model.pretrained_models.get(MODEL_NAME)
        if url:
            target = models_dir() / url.rsplit("/", 1)[-1]
            if not target.exists():
                from musiparts.core.download import download
                download(url, target)
        _MODEL = mn_model.get_model(width_mult=1.0, pretrained_name=MODEL_NAME, head_type="mlp",
                                    strides=(2, 2, 2, 2))
        _MODEL.eval()
        _MEL = _Mel()
        torch.set_grad_enabled(False)
    return _MODEL, _MEL


def tag_windows(mono_32k: np.ndarray, win_s: float = 5.0, hop_s: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """Probabilités AudioSet par fenêtre. Renvoie (temps de début, probas [fenêtres, 527])."""
    import torch

    model, mel = _load()
    win, hop = int(win_s * SR_TAG), int(hop_s * SR_TAG)
    if len(mono_32k) < win:
        mono_32k = np.pad(mono_32k, (0, win - len(mono_32k)))
    starts = list(range(0, max(1, len(mono_32k) - win + 1), hop))
    out = []
    batch = 8
    for i in range(0, len(starts), batch):
        chunk = np.stack([mono_32k[s:s + win] for s in starts[i:i + batch]]).astype(np.float32)
        with torch.no_grad():
            spec = mel(torch.from_numpy(chunk))
            logits, _ = model(spec.unsqueeze(1))
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.array(starts) / SR_TAG, np.concatenate(out)
