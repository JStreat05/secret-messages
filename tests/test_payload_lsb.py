import numpy as np
import pytest

from stego import attacks, ecc, lsb, metrics
from stego.payload import bits_to_image, bits_to_text, image_to_bits, text_to_bits


@pytest.fixture
def cover():
    return np.random.default_rng(1).integers(0, 256, (64, 64, 3), dtype=np.uint8)


def test_text_roundtrip():
    assert bits_to_text(text_to_bits("secret ✓")) == "secret ✓"


def test_image_roundtrip():
    img = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    assert np.array_equal(bits_to_image(image_to_bits(img), img.shape), img)


@pytest.mark.parametrize("n_bits", [1, 2, 3])
def test_lsb_roundtrip(cover, n_bits):
    bits = text_to_bits("meet me at the fountain")
    stego = lsb.embed(cover, bits, n_bits)
    assert np.array_equal(lsb.extract(stego, n_bits), bits)
    assert metrics.psnr(cover, stego) > 35


def test_lsb_capacity_error(cover):
    with pytest.raises(ValueError):
        lsb.embed(cover, np.ones(lsb.capacity_bits(cover.shape), dtype=np.uint8))


def test_lsb_breaks_under_jpeg(cover):
    bits = text_to_bits("fragile")
    attacked = attacks.jpeg(lsb.embed(cover, bits), 90)
    assert metrics.bit_error_rate(bits, lsb.extract(attacked)) > 0.1


def test_repetition_corrects_single_flip():
    bits = np.array([1, 0, 1, 1], dtype=np.uint8)
    coded = ecc.repetition_encode(bits, 3)
    coded[0] ^= 1
    assert np.array_equal(ecc.repetition_decode(coded, 3), bits)
