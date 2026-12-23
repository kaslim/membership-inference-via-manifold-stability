"""Local measurements for labelled audio privacy evaluation."""

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Callable

from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True, eq=False)
class Denoiser:
    """A noise predictor in evaluation mode and its cumulative alpha schedule.

    predict(x, t) returns epsilon with the latent input shape.
    scale multiplies the posterior mode before adding noise.
    """

    predict: Callable
    alpha_bar: object
    scale: float = 1.0
    _schedule: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        if not callable(self.predict) or getattr(self.predict, "training", False):
            raise ValueError("Pass an epsilon predictor in eval() mode.")
        a = self.alpha_bar
        if torch.is_tensor(a):
            a = a.detach().cpu().double().numpy()
        a = np.array(a, dtype=np.float64, copy=True)
        if (a.ndim != 1 or a.size < 8 or not np.all((a > 0) & (a < 1))
                or not np.all(np.diff(a) < 0)):
            raise ValueError("alpha_bar must decrease strictly inside (0, 1).")
        scale = float(self.scale)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Latent scale must be positive and finite.")
        object.__setattr__(self, "scale", scale)
        a.setflags(write=False)
        object.__setattr__(self, "_schedule", a)

    def _pair(self, x, time):
        steps = torch.full((len(x),), time, dtype=torch.long, device=x.device)
        amp = torch.autocast("cuda", dtype=torch.float16) if x.is_cuda else nullcontext()
        with amp:
            out = self.predict(x, steps)
        if not torch.is_tensor(out):
            raise TypeError("The predictor must return the epsilon tensor.")
        if out.shape != x.shape or out.device != x.device:
            raise ValueError("Predicted noise and input must have the same shape and device.")
        return out.float().chunk(2)


def _crop(audio, rate, position):
    """First channel, 10.24 seconds, then resample, center and normalize."""
    if not isinstance(rate, (int, np.integer)) or rate <= 0:
        raise ValueError("Expected a positive integer sample rate.")
    w = torch.as_tensor(audio)
    if w.ndim == 2 and len(w):
        w = w[0]
    if w.ndim != 1 or not w.is_floating_point():
        raise ValueError("Expected floating point audio [T] or [channels, T].")
    length = int(rate * 10.24)
    start = max(0, int((len(w) - length) * position))
    w = w[start:start + length].float().cpu()
    if rate != 16000:
        from torchaudio.functional import resample
        w = resample(w, int(rate), 16000)
    if len(w) < 101 or not torch.isfinite(w).all():
        raise ValueError("Missing, non-finite or excessively short audio.")
    w = w - w.mean()
    w = w * (0.5 / (w.abs().max() + 1e-8))
    return F.pad(w[:163840], (0, max(0, 163840 - len(w))))


def _blocks(x):
    x = x.transpose(1, 2).contiguous()
    return x.reshape(len(x), 16, -1)


def _noise(x, seed):
    rng = torch.Generator(device=x.device).manual_seed(seed)
    return tuple(torch.randn(x.shape, device=x.device, generator=rng) for _ in range(2))


TIMES = (40, 110, 190, 280, 370, 470, 590, 740)
VIEWS = ((0.50, 0), (0.18, 1 << 30))
SPLIT_SEED = 0


def _contraction(x, model, seed):
    """Measure directional contraction over 16 regions at each time."""
    eps, u = _noise(x, seed)
    direction = _blocks(u)
    denom = direction.square().mean(-1).clamp_min(1e-12)
    a = torch.tensor(model._schedule, device=x.device, dtype=torch.float32)
    by_time = []
    for t in TIMES:
        signal, sigma = a[t].sqrt(), (1 - a[t]).sqrt()
        center = signal * x + sigma * eps
        delta = 0.0625 * sigma * u
        plus, minus = model._pair(torch.cat([center + delta, center - delta]), t)
        response = (direction - _blocks((plus - minus) / 0.125)) / signal
        ratio = response.square().mean(-1) / denom
        by_time.append((0.5 * ratio.clamp_min(1e-12).log()).mean(1))
    return torch.stack(by_time, dim=1)


@torch.inference_mode()
def measure_batch(batch, offset, model, encode, device):
    """Use fixed noise streams indexed by batch offset, independent of sample seed."""
    views = []
    for pos, base in VIEWS:
        audio = torch.stack([_crop(w, sr, pos) for w, sr in batch]).to(device)
        x = encode(audio).float() * model.scale
        if x.shape != (len(batch), 8, 256, 16):
            raise ValueError(f"Unexpected latent shape {tuple(x.shape)}")
        views.append(_contraction(x, model, base + offset))
    values = torch.stack(views, 1).cpu().numpy().astype(np.float64).mean(1)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite response in batch at offset {offset}")
    return values


def _standardize(x, ref):
    lo, mid, hi = np.quantile(x[ref], [0.25, 0.5, 0.75], axis=0)
    scale = np.where(hi - lo > 1e-7, (hi - lo) / 1.349,
                     np.maximum(x[ref].std(0), 1e-7))
    return np.clip((x - mid) / scale, -6, 6)


def score_tracks(x, labels):
    """Five disjoint test folds, using other folds for reference and calibration."""
    labels = np.asarray(labels, dtype=bool)
    if x.shape != (len(labels), len(TIMES)) or not np.isfinite(x).all():
        raise ValueError("Expected one finite eight-step response per track.")
    if min(labels.sum(), (~labels).sum()) < 120:
        raise ValueError("At least 120 tracks per class are required.")
    curvature = (x[:, :-2] + x[:, 2:]) * 0.5 - x[:, 1:-1]
    split = StratifiedKFold(5, shuffle=True, random_state=SPLIT_SEED)
    fold = np.empty(len(labels), dtype=int)
    for i, (_, idx) in enumerate(split.split(x, labels)):
        fold[idx] = i
    scores = np.full(len(labels), np.nan)
    for i in range(5):
        role = (fold - i) % 5
        ref = ((role == 1) | (role == 2)) & ~labels
        cal = (role >= 3) & ~labels
        test = role == 0
        if ref.sum() < 48:
            raise ValueError("Too few reference tracks in fold.")
        raw = _standardize(curvature, ref)[:, 1:5].max(1)
        lo, mid, hi = np.quantile(raw[cal], [0.25, 0.50, 0.75])
        scores[test] = (raw[test] - mid) / max(hi - lo, 1e-8)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores.")
    return scores, fold


def roc_metrics(labels, scores):
    """Pooled out-of-fold empirical ROC with no interpolation. Rates are fractions."""
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    results = {"auc": float(roc_auc_score(labels, scores)), "roc": []}
    for limit in (0.005, 0.01, 0.05):
        i = np.flatnonzero(fpr <= limit)[-1]
        results["roc"].append({"target_fpr": limit, "actual_fpr": float(fpr[i]),
                               "tpr": float(tpr[i])})
    return results
