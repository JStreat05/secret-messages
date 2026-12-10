# Hidden in Plain Sight: Secret Messages Inside Images

ECE 4580 final project by **Amir Winfield** and **Joshua Streat**.

This project explores image steganography: hiding secret messages inside images. It implements two approaches: Least Significant Bit (LSB) embedding in the spatial domain and Discrete Cosine Transform (DCT) embedding in the frequency domain.

LSB offers high capacity and minimal visual distortion but is vulnerable to JPEG compression. DCT embedding offers greater resistance to compression, with a trade-off in image quality and capacity. The project evaluates imperceptibility, capacity, robustness, error correction, and detectability.

## Implemented Methods

1. **LSB embedding** - Hides text and image payloads in pixel values (`stego/lsb.py`).
2. **DCT embedding** - Embeds data by adjusting mid-frequency coefficients in 8x8 image blocks (`stego/dct.py`).
3. **Attack simulation** - Evaluates JPEG compression, resizing, Gaussian noise, brightness changes, and cropping (`stego/attacks.py`).
4. **Error correction** - Implements repetition coding and Hamming(7,4) error correction (`stego/ecc.py`).
5. **Steganalysis** - Uses chi-square analysis to investigate whether LSB embedding can be detected (`stego/steganalysis.py`).

## Evaluation

| Outcome | Metric | Experiment |
|---|---|---|
| Imperceptibility | PSNR and SSIM | `experiments/run_imperceptibility.py` |
| Capacity | Bits embedded per pixel | `experiments/run_imperceptibility.py` |
| Robustness | Bit error rate under image attacks | `experiments/run_robustness.py` |
| DCT strength trade-off | PSNR and JPEG bit error rate | `experiments/run_strength.py` |
| Detectability | Chi-square analysis | `experiments/run_steganalysis.py` |
| Social-media robustness | Message recovery after Instagram upload/download | `experiments/social_upload_test.py` |

## Project Structure

- `stego/` - Core embedding, extraction, attack, metric, payload, error-correction, and steganalysis modules.
- `experiments/` - Evaluation scripts and a command-line example.
- `tests/` - Unit and integration tests.
- `data/covers/` - Cover images used in the experiments.
- `data/stego/` - Prepared stego image for the Instagram test.
- `data/attacked/` - Image downloaded after the Instagram upload.
- `results/tables/` - Saved experimental CSV results.
- `report/` - Final report, LaTeX source, figure-generation script, and figures.

## Getting Started

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Run the test suite:

```bash
python -m pytest
```

## Running the Experiments

Run the evaluation scripts from the project root:

```bash
python -m experiments.run_imperceptibility
python -m experiments.run_robustness
python -m experiments.run_strength
python -m experiments.run_steganalysis
```

The scripts use the cover images in `data/covers/` and generate experimental tables and figures in `results/`.

## Command-line Example

Hide and reveal a message with LSB embedding:

```bash
python -m experiments.demo hide data/covers/cover1.png "meet at noon" data/stego/demo.png
python -m experiments.demo reveal data/stego/demo.png
```

LSB is highly sensitive to JPEG compression. Keep the stego image as a lossless PNG.

## Instagram Robustness Test

The social-media test uses DCT embedding at strength 40 with Hamming(7,4) error correction.

Prepare and verify the image:

```bash
python -m experiments.social_upload_test prepare
```

Upload `data/stego/instagram_test.png` to Instagram, then save the downloaded image as `data/attacked/instagram_downloaded.jpg`.

Evaluate the downloaded image:

```bash
python -m experiments.social_upload_test evaluate data/attacked/instagram_downloaded.jpg
```

## References

1. I. Cox, J. Kilian, F. T. Leighton, and T. Shamoon, "Secure Spread Spectrum Watermarking for Multimedia," *IEEE Transactions on Image Processing*, 1997.
2. A. Westfeld and A. Pfitzmann, "Attacks on Steganographic Systems," *Information Hiding*, LNCS 1768, Springer, 2000.
3. J. Fridrich, M. Goljan, and R. Du, "Detecting LSB Steganography in Color and Gray-Scale Images," *IEEE Multimedia*, 2001.
4. G. K. Wallace, "The JPEG Still Picture Compression Standard," *Communications of the ACM*, 1991.
