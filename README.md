# Hidden in Plain Sight: Secret Messages Inside Images

ECE4580 final project by **Amir Winfield** and **Joshua Streat**.

Steganography hides a message inside an image so nobody can tell it is there. Hiding
in the **least significant bits (LSB)** of pixels is invisible and high-capacity but
probably won't survive everyday processing like JPEG compression. Hiding in the
**frequency (DCT) domain** should be more robust but holds less data. This project
measures that tradeoff and tests whether the hidden messages can be detected.

## Plan

1. **LSB embedding** of text and small images in color photos (`stego/lsb.py`).
2. **DCT embedding** by adjusting mid-frequency coefficients in 8x8 blocks, the same
   blocks JPEG uses (`stego/dct.py`).
3. **Attacks** on each stego image: JPEG (quality 90 down to 30), resizing, Gaussian
   noise, brightness changes, cropping, and a real phone-app / social-media round trip
   (`stego/attacks.py`).
4. **Extension:** repetition or Hamming error-correcting codes, and how much robustness
   they buy (`stego/ecc.py`).
5. **Steganalysis:** chi-square / histogram attack to see whether each method can be
   detected (`stego/steganalysis.py`).

### What we measure

| Outcome | Metric | Where |
|---|---|---|
| Imperceptibility | PSNR, SSIM (original vs. stego) | `experiments/run_imperceptibility.py` |
| Capacity | bits hidden per pixel | `experiments/run_imperceptibility.py` |
| Robustness | bit error rate vs. attack strength | `experiments/run_robustness.py` |
| Detectability | chi-square embedding probability | `experiments/run_steganalysis.py` |
| Demo | decode a message after posting and downloading | `experiments/demo.py` |

**Hypothesis:** LSB holds far more data but fails under even mild JPEG compression,
while DCT survives moderate compression at lower capacity.

See [TASKS.md](TASKS.md) for the 7-day schedule and who owns what (Joshua: embedding & robustness, Amir: evaluation & detection).

## Layout

```
stego/            core library
  payload.py      text / image <-> bits, length header        (done)
  lsb.py          spatial LSB embed / extract                 (done, reference)
  dct.py          8x8 block DCT embed / extract               (TODO)
  ecc.py          repetition (done), Hamming(7,4) (TODO)
  attacks.py      JPEG, resize, noise, brightness, crop       (done)
  metrics.py      PSNR, SSIM, bpp, bit error rate             (done)
  steganalysis.py chi-square attack                           (TODO)
experiments/      scripts that produce tables and figures
tests/            pytest unit tests
data/covers/      cover photos (not committed)
data/payloads/    secret images / text (not committed)
results/          generated tables and figures (not committed)
notebooks/        exploration
report/           final write-up
docs/             references and notes
```

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
```

Put a few lossless cover photos (PNG) in `data/covers/`, then:

```bash
python -m experiments.run_imperceptibility
python -m experiments.run_robustness
python -m experiments.demo hide data/covers/photo.png "meet at noon" stego.png
python -m experiments.demo reveal stego.png
```

Covers must be saved as PNG for LSB; saving a stego image as JPEG is itself an attack.

## References

1. I. Cox, J. Kilian, F. T. Leighton, T. Shamoon, "Secure Spread Spectrum Watermarking for Multimedia," *IEEE Trans. Image Processing*, 1997.
2. A. Westfeld, A. Pfitzmann, "Attacks on Steganographic Systems," *Information Hiding Workshop*, 1999.
3. J. Fridrich, M. Goljan, R. Du, "Detecting LSB Steganography in Color and Gray-Scale Images," *IEEE Multimedia*, 2001.
4. G. K. Wallace, "The JPEG Still Picture Compression Standard," *Communications of the ACM*, 1991.
