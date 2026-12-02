"""Inference FX decoding and vocabulary sanity tests."""

import pytest

from stemfx import FXChainTokenizer
from stemfx.normalization import get_param_range


def test_special_tokens_at_known_indices():
    t = FXChainTokenizer()
    assert t.pad_token_idx == 0
    assert t.bos_token_idx == 1
    assert t.eos_token_idx == 2
    assert t.sep_token_idx == 3


def test_value_token_range_is_contiguous():
    t = FXChainTokenizer()
    assert t.value_token_end - t.value_token_start + 1 == t.NUM_VALUE_BINS
    assert t.is_value_token(t.value_token_start)
    assert t.is_value_token(t.value_token_end)
    assert not t.is_value_token(t.value_token_start - 1)


def test_decode_fx_chain():
    t = FXChainTokenizer()
    tokens = [
        t.bos_token_idx,
        t.token_to_idx["vocals"],
        t.token_to_idx["sox_gain"],
        t.token_to_idx["sox_gain_gain_db"],
        t.value_token_start + 50,
        t.sep_token_idx,
        t.eos_token_idx,
    ]
    values = [0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0]
    decoded = t.decode_fx_chain(tokens, values)
    effect = decoded["stems"]["vocals"]["fx_chain"][0]
    lo, hi = get_param_range("gain_db", "sox_gain")
    assert effect["effect"] == "sox_gain"
    assert effect["params"]["gain_db"] == pytest.approx((lo + hi) / 2)
