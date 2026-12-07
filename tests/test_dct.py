"""Tests for stego/dct.py. They fail until embed/extract are implemented.

Run just these:  python -m pytest tests/test_dct.py -v
"""
import numpy as np
import pytest
from skimage import data

from stego import attacks, dct, metrics
from stego.payload import ROBUST_HEADER_BITS, bits_to_text, text_to_bits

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
    too_big = np.ones(dct.capacity_bits(cover.shape) - ROBUST_HEADER_BITS + 1, dtype=np.uint8)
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


def test_full_capacity_nearly_clean(cover):
    """At full capacity a few blocks in saturated (pure black/white) areas lose their bit
    when pixels are clipped to 0..255, so allow a tiny error rate."""
    fits = np.random.default_rng(0).integers(0, 2, dct.capacity_bits(cover.shape) - ROBUST_HEADER_BITS, dtype=np.uint8)
    assert metrics.bit_error_rate(fits, dct.extract(dct.embed(cover, fits))) < 0.01


@pytest.mark.parametrize("fraction", [0.05, 0.25])
def test_survives_bottom_right_crop(cover, bits, fraction):
    attacked = attacks.crop(dct.embed(cover, bits), fraction)
    assert bits_to_text(dct.extract(attacked)) == MESSAGE


def test_robust_header_survives_two_flips_per_bit():
    from stego.payload import HEADER_REPEAT, read_robust_header, robust_header

    hdr = robust_header(1234)
    hdr[0::HEADER_REPEAT] ^= 1
    hdr[1::HEADER_REPEAT] ^= 1
    assert read_robust_header(hdr) == 1234
