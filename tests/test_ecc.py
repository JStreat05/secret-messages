import itertools

import numpy as np
import pytest
from skimage import data

from stego import attacks, dct, ecc, lsb, metrics
from stego.payload import text_to_bits


def test_hamming_roundtrip_all_nibbles():
    bits = np.array(list(itertools.product([0, 1], repeat=4)), dtype=np.uint8).ravel()
    assert np.array_equal(ecc.hamming74_decode(ecc.hamming74_encode(bits)), bits)


def test_hamming_pads_to_multiple_of_4():
    bits = np.array([1, 0, 1, 1, 1], dtype=np.uint8)
    coded = ecc.hamming74_encode(bits)
    assert len(coded) == 14
    assert np.array_equal(ecc.hamming74_decode(coded)[:5], bits)


@pytest.mark.parametrize("pos", range(7))
def test_hamming_fixes_any_single_error(pos):
    bits = np.random.default_rng(pos).integers(0, 2, 40, dtype=np.uint8)
    coded = ecc.hamming74_encode(bits)
    coded[pos::7] ^= 1  # one flip in every codeword
    assert np.array_equal(ecc.hamming74_decode(coded), bits)


def test_hamming_cannot_fix_two_errors():
    bits = np.zeros(4, dtype=np.uint8)
    coded = ecc.hamming74_encode(bits)
    coded[[0, 1]] ^= 1
    assert not np.array_equal(ecc.hamming74_decode(coded), bits)


@pytest.mark.parametrize("code", ["none", "rep3", "ham74"])
@pytest.mark.parametrize("method", ["lsb", "dct"])
def test_protect_recover_through_image(code, method):
    cover = data.astronaut()
    bits = text_to_bits("error correction test")
    mod = {"lsb": lsb, "dct": dct}[method]
    stego = mod.embed_raw(cover, ecc.protect(bits, code))
    assert np.array_equal(ecc.recover(mod.extract_raw(stego), code), bits)


@pytest.mark.parametrize("code", ["rep3", "ham74"])
def test_ecc_lowers_ber_on_noisy_channel(code):
    """With 2% random bit flips, both codes should beat sending the bits uncoded."""
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, 4000, dtype=np.uint8)

    def channel(x):
        return x ^ (rng.random(len(x)) < 0.02).astype(np.uint8)

    ber_none = metrics.bit_error_rate(bits, ecc.recover(channel(ecc.protect(bits, "none")), "none"))
    ber_code = metrics.bit_error_rate(bits, ecc.recover(channel(ecc.protect(bits, code)), code))
    assert ber_code < ber_none / 2
