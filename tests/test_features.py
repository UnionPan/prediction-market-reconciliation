import numpy as np
import pytest

from marketclip.data import features as F
from marketclip.data.schema import MarketRecord, PricePoint
from conftest import make_synthetic_record


def test_series_tensor_shape_and_mask():
    rec = make_synthetic_record(seed=1, n_points=40)
    L = 128
    series, mask = F.build_series_tensor(rec, length=L)
    assert series.shape == (L, len(F.DEFAULT_CHANNELS))
    assert series.dtype == np.float32
    assert mask.shape == (L,)
    assert mask.dtype == np.bool_
    assert mask.all()  # interpolated series is fully real


def test_price_channel_in_unit_interval():
    rec = make_synthetic_record(seed=2)
    series, _ = F.build_series_tensor(rec, channels=("price",))
    price = series[:, 0]
    assert price.min() >= 0.0 and price.max() <= 1.0


def test_returns_and_vol_finite():
    rec = make_synthetic_record(seed=3, n_points=64)
    series, _ = F.build_series_tensor(rec, channels=("log_return", "rolling_vol"))
    assert np.isfinite(series).all()
    assert series[0, 0] == 0.0  # first return is zero by construction


def test_single_point_series_is_safe():
    rec = MarketRecord(
        market_id="x", question="q", history=[PricePoint(t=100, p=0.5)],
    )
    series, mask = F.build_series_tensor(rec, length=16)
    assert series.shape == (16, len(F.DEFAULT_CHANNELS))
    assert np.isfinite(series).all()


def test_empty_series_returns_zeros():
    rec = MarketRecord(market_id="x", question="q", history=[])
    series, mask = F.build_series_tensor(rec, length=16)
    assert series.shape == (16, len(F.DEFAULT_CHANNELS))
    assert not mask.any()


def test_scalar_features_shape_and_finiteness():
    rec = make_synthetic_record(seed=4)
    feats = F.build_scalar_features(rec)
    assert feats.shape == (len(F.SCALAR_NAMES),)
    assert np.isfinite(feats).all()
    # final_price channel must equal the last observed price
    assert abs(feats[5] - rec.history[-1].p) < 1e-5


def test_unknown_channel_raises():
    rec = make_synthetic_record(seed=5)
    with pytest.raises(KeyError):
        F.build_series_tensor(rec, channels=("price", "bogus"))


def test_resample_preserves_endpoints():
    rec = make_synthetic_record(seed=6, n_points=20, irregular=True)
    series, _ = F.build_series_tensor(rec, length=128, channels=("price",))
    p = np.array([pp.p for pp in sorted(rec.history, key=lambda x: x.t)])
    assert abs(series[0, 0] - p[0]) < 1e-5
    assert abs(series[-1, 0] - p[-1]) < 1e-5
