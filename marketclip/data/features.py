"""Feature engineering for the market (time-series) modality.

Turns a variable-length price trajectory into a fixed-length, multi-channel
tensor-ready array plus a set of scalar market statistics. Pure numpy so it can
be unit-tested without torch or network access.

Per-timestep channels (configurable):
  * price        - implied probability in [0, 1]
  * log_return   - log(p_t / p_{t-1}), clipped
  * rolling_vol  - rolling std of log returns
  * dt_norm      - normalized gap to previous point (irregular sampling signal)

Scalar features (market-level), all roughly standardized for stability:
  * log1p(volume), log1p(liquidity)
  * realized_vol, price_range, mean_price, final_price
  * log1p(n_points), log1p(duration_seconds)
"""
from __future__ import annotations

from typing import Sequence
import numpy as np

from .schema import MarketRecord

DEFAULT_CHANNELS = ("price", "log_return", "rolling_vol", "dt_norm")
SCALAR_NAMES = (
    "log_volume", "log_liquidity", "realized_vol", "price_range",
    "mean_price", "final_price", "log_n_points", "log_duration",
)


def _resample_fixed(t: np.ndarray, p: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Resample an irregular (t, p) series onto `length` evenly spaced points.

    Uses linear interpolation across the observed time span. Returns the
    resampled times and prices. If only one point exists, repeats it.
    """
    if len(t) == 1:
        return np.full(length, t[0], dtype=float), np.full(length, p[0], dtype=float)
    grid = np.linspace(t[0], t[-1], length)
    p_rs = np.interp(grid, t, p)
    return grid, p_rs


def _rolling_std(x: np.ndarray, window: int) -> np.ndarray:
    """Causal rolling std (NaN-safe, expanding for the first `window` points)."""
    out = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        lo = max(0, i - window + 1)
        seg = x[lo:i + 1]
        out[i] = seg.std() if len(seg) > 1 else 0.0
    return out


def build_series_tensor(
    record: MarketRecord,
    length: int = 128,
    channels: Sequence[str] = DEFAULT_CHANNELS,
    rolling_vol_window: int = 8,
    clip_return: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (series, mask).

    series : float32 array [length, n_channels]
    mask   : bool array  [length]  (True where the timestep is real, not padding)

    With linear resampling every output step is "real" unless the source series
    is shorter than 2 points; the mask still supports padding-based collation and
    downstream attention masking.
    """
    pts = sorted(record.history, key=lambda pp: pp.t)
    t = np.array([pp.t for pp in pts], dtype=float)
    p = np.array([pp.p for pp in pts], dtype=float)
    p = np.clip(p, 1e-6, 1 - 1e-6)  # keep log-odds well-defined

    n = len(t)
    mask = np.ones(length, dtype=bool)
    if n == 0:
        return np.zeros((length, len(channels)), dtype=np.float32), np.zeros(length, dtype=bool)

    grid_t, grid_p = _resample_fixed(t, p, length)

    # derived channels
    log_ret = np.zeros(length, dtype=float)
    log_ret[1:] = np.clip(np.log(grid_p[1:] / grid_p[:-1]), -clip_return, clip_return)
    roll_vol = _rolling_std(log_ret, rolling_vol_window)
    dt = np.zeros(length, dtype=float)
    dt[1:] = np.diff(grid_t)
    dt_norm = dt / (dt.max() + 1e-9)

    available = {
        "price": grid_p,
        "log_return": log_ret,
        "rolling_vol": roll_vol,
        "dt_norm": dt_norm,
    }
    cols = []
    for ch in channels:
        if ch not in available:
            raise KeyError(f"unknown channel '{ch}'; valid: {sorted(available)}")
        cols.append(available[ch])
    series = np.stack(cols, axis=-1).astype(np.float32)
    return series, mask


def build_scalar_features(record: MarketRecord) -> np.ndarray:
    """Market-level scalar descriptors, lightly standardized. Shape [len(SCALAR_NAMES)]."""
    pts = sorted(record.history, key=lambda pp: pp.t)
    p = np.array([pp.p for pp in pts], dtype=float) if pts else np.array([0.5])
    p = np.clip(p, 1e-6, 1 - 1e-6)
    t = np.array([pp.t for pp in pts], dtype=float) if pts else np.array([0.0])

    log_ret = np.diff(np.log(p)) if len(p) > 1 else np.array([0.0])
    realized_vol = float(np.std(log_ret)) if len(log_ret) > 0 else 0.0
    duration = float(t[-1] - t[0]) if len(t) > 1 else 0.0

    feats = np.array([
        np.log1p(max(record.volume, 0.0)),
        np.log1p(max(record.liquidity, 0.0)),
        realized_vol,
        float(p.max() - p.min()),
        float(p.mean()),
        float(p[-1]),
        np.log1p(len(pts)),
        np.log1p(max(duration, 0.0)),
    ], dtype=np.float32)
    return feats
