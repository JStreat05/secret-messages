"""Tests for stego/dct.py. They fail until embed/extract are implemented.

Run just these:  python -m pytest tests/test_dct.py -v
"""
import numpy as np
import pytest
from skimage import data

from stego import attacks, dct, metrics
from stego.payload import HEADER_BITS, bits_to_text, text_to_bits

MESSAGE = "meet at the fountain at noon"


@pytest.fixture(scope="module")
def cover():
    return data.astronaut()  # 512x512x3 uint8, 4096 blocks -> 4096 bits capacity


@pytest.fixture(scope="module")
def bits():
    return text_to_bits(MESSAGE)


def test_capacity(cover):
    assert dct.capacity_bits(cover.shape) == (512 // 8) * (512 // 8)


def test_embed_keeps_shape_and_dtype(cover, bits):
    stego = dct.embed(cover, bits)
    assert stego.shape == cover.shape
    assert stego.dtype == np.uint8


def test_clean_roundtrip(cover, bits):
    assert bits_to_text(dct.extract(dct.embed(cover, bits))) == MESSAGE


def test_too_large_payload_raises(cover):
    too_big = np.ones(dct.capacity_bits(cover.shape) - HEADER_BITS + 1, dtype=np.uint8)
    with pytest.raises(ValueError):
        dct.embed(cover, too_big)


def test_imperceptible(cover, bits):
    stego = dct.embed(cover, bits)
    assert metrics.psnr(cover, stego) > 35
    assert metrics.ssim(cover, stego) > 0.95


@pytest.mark.parametrize("quality", [90, 75])
def test_survives_jpeg(cover, bits, quality):
    attacked = attacks.jpeg(dct.embed(cover, bits), quality)
    assert metrics.bit_error_rate(bits, dct.extract(attacked)) < 0.05


def test_more_robust_than_lsb(cover, bits):
    from stego import lsb

    ber_lsb = metrics.bit_error_rate(bits, lsb.extract(attacks.jpeg(lsb.embed(cover, bits), 75)))
    ber_dct = metrics.bit_error_rate(bits, dct.extract(attacks.jpeg(dct.embed(cover, bits), 75)))
    assert ber_dct < ber_lsb
