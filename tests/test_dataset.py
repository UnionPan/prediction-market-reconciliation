import numpy as np
import pytest

from marketclip.data.dataset import MarketClipDataset, contrastive_collate
from marketclip.data.text import build_text
from marketclip.data.sources.polymarket import _parse_listish, _to_float, _to_unix
from conftest import make_synthetic_record


def test_dataset_filters_invalid_records(synthetic_records):
    ds = MarketClipDataset(synthetic_records, min_points=4)
    # the n_points=2 record should be dropped (min_points=4)
    assert len(ds) == sum(1 for r in synthetic_records if len(r.history) >= 4)


def test_dataset_item_keys_and_types(synthetic_records):
    ds = MarketClipDataset(synthetic_records, series_length=64)
    item = ds[0]
    assert set(item) == {"market_id", "text", "series", "series_mask", "market_scalars"}
    assert item["series"].shape == (64, ds.n_channels)
    assert item["market_scalars"].shape == (ds.n_scalars,)
    assert isinstance(item["text"], str) and item["text"]


def test_text_view_contains_fields():
    rec = make_synthetic_record(seed=7)
    txt = build_text(rec)
    assert "Question:" in txt
    assert "Category:" in txt
    assert "Tags:" in txt
    assert "election" in txt


def test_text_respects_max_chars():
    rec = make_synthetic_record(seed=8)
    rec.description = "x" * 5000
    txt = build_text(rec, max_chars=200)
    assert len(txt) == 200


# ---- polymarket parsing helpers (offline) ----

def test_parse_listish_handles_json_string():
    assert _parse_listish('["123","456"]') == ["123", "456"]
    assert _parse_listish('["Yes","No"]') == ["Yes", "No"]


def test_parse_listish_handles_real_list_and_none():
    assert _parse_listish(["a", "b"]) == ["a", "b"]
    assert _parse_listish(None) == []
    assert _parse_listish("") == []


def test_to_float_and_unix():
    assert _to_float("1.5") == 1.5
    assert _to_float(None, default=-1.0) == -1.0
    assert _to_unix("2026-01-01T00:00:00Z") is not None
    assert _to_unix(None) is None


# ---- collate (requires torch) ----

def test_contrastive_collate_shapes(synthetic_records):
    torch = pytest.importorskip("torch")
    ds = MarketClipDataset(synthetic_records, series_length=32)
    items = [ds[i] for i in range(len(ds))]
    batch = contrastive_collate(items)
    B = len(items)
    assert tuple(batch["series"].shape) == (B, 32, ds.n_channels)
    assert tuple(batch["series_mask"].shape) == (B, 32)
    assert tuple(batch["market_scalars"].shape) == (B, ds.n_scalars)
    assert len(batch["text"]) == B
    assert batch["series"].dtype == torch.float32
