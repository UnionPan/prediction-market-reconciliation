"""PyTorch Dataset producing aligned (text, market-series) pairs for MarketCLIP.

Each item is one market: its semantic view (text) and its market view
(time-series tensor + scalar features). In a contrastive batch of N markets,
the i-th text is the positive for the i-th series and a negative for all others
(the standard CLIP / InfoNCE setup) — so the Dataset only needs to guarantee
that text[i] and series[i] describe the *same* market.

torch is imported lazily so the rest of the pipeline (fetch, features, text) can
be used and tested without it.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np

from .schema import MarketRecord
from . import features as F
from . import text as T


class MarketClipDataset:
    """Map-style dataset over a list of MarketRecords.

    Parameters
    ----------
    records      : list of MarketRecord (already fetched / loaded from jsonl)
    series_length, channels, rolling_vol_window : time-series featurization
    text_fields, max_chars                       : semantic view assembly
    tokenizer    : optional callable(list[str]) -> dict of tensors. If given,
                   the collate fn will tokenize text into input_ids/attention_mask.
    """

    def __init__(
        self,
        records: Sequence[MarketRecord],
        series_length: int = 128,
        channels: Sequence[str] = F.DEFAULT_CHANNELS,
        rolling_vol_window: int = 8,
        text_fields: Sequence[str] = T.DEFAULT_FIELDS,
        max_chars: int = 2000,
        tokenizer: Optional[Callable] = None,
        min_points: int = 4,
    ):
        self.records = [r for r in records if r.is_valid(min_points=min_points)]
        self.series_length = series_length
        self.channels = tuple(channels)
        self.rolling_vol_window = rolling_vol_window
        self.text_fields = tuple(text_fields)
        self.max_chars = max_chars
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.records)

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    @property
    def n_scalars(self) -> int:
        return len(F.SCALAR_NAMES)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        series, mask = F.build_series_tensor(
            rec,
            length=self.series_length,
            channels=self.channels,
            rolling_vol_window=self.rolling_vol_window,
        )
        scalars = F.build_scalar_features(rec)
        text = T.build_text(rec, fields=self.text_fields, max_chars=self.max_chars)
        return {
            "market_id": rec.market_id,
            "text": text,
            "series": series,             # np.float32 [L, C]
            "series_mask": mask,          # np.bool_   [L]
            "market_scalars": scalars,    # np.float32 [S]
        }


def contrastive_collate(batch: list[dict], tokenizer: Optional[Callable] = None) -> dict:
    """Stack a list of dataset items into batched tensors for InfoNCE training.

    Output keys:
      series         FloatTensor [B, L, C]
      series_mask    BoolTensor  [B, L]
      market_scalars FloatTensor [B, S]
      text           list[str]   (length B)  -- raw text, kept for logging
      input_ids / attention_mask  (only if a tokenizer is provided)
      market_id      list[str]
    """
    import torch

    series = torch.from_numpy(np.stack([b["series"] for b in batch]))
    series_mask = torch.from_numpy(np.stack([b["series_mask"] for b in batch]))
    scalars = torch.from_numpy(np.stack([b["market_scalars"] for b in batch]))
    texts = [b["text"] for b in batch]
    ids = [b["market_id"] for b in batch]

    out = {
        "series": series.float(),
        "series_mask": series_mask.bool(),
        "market_scalars": scalars.float(),
        "text": texts,
        "market_id": ids,
    }
    if tokenizer is not None:
        enc = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        out["input_ids"] = enc["input_ids"]
        out["attention_mask"] = enc["attention_mask"]
    return out


def make_dataloader(
    dataset: "MarketClipDataset",
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 0,
    tokenizer: Optional[Callable] = None,
    drop_last: bool = True,
):
    """Convenience wrapper returning a torch DataLoader with the right collate fn.

    `drop_last=True` is recommended for contrastive training so every batch has a
    full NxN similarity matrix.
    """
    from functools import partial
    from torch.utils.data import DataLoader

    collate = partial(contrastive_collate, tokenizer=tokenizer)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate,
        drop_last=drop_last,
    )
