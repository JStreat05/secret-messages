"""Prepare and evaluate the real-world Instagram upload test.

Prepare:
    python -m experiments.social_upload_test prepare

Evaluate:
    python -m experiments.social_upload_test evaluate data/attacked/instagram_downloaded.jpg
"""

import argparse
from pathlib import Path

import numpy as np

from stego import dct, ecc, metrics
from stego.attacks import load_image, save_png
from stego.payload import bits_to_text, text_to_bits


COVER_PATH = Path("data/covers/cover1.png")
STEGO_PATH = Path("data/stego/instagram_test.png")
MESSAGE = "Hidden in plain sight! " * 3
STRENGTH = 40
ECC_CODE = "ham74"


def prepare():
    """Create a DCT stego image and verify extraction before uploading."""
    if not COVER_PATH.exists():
        raise FileNotFoundError(f"Cover image not found: {COVER_PATH}")

    cover = load_image(COVER_PATH)
    original_bits = text_to_bits(MESSAGE)

    # Add the robust header and Hamming(7,4) error correction.
    protected_bits = ecc.protect(original_bits, ECC_CODE)

    # Embed the protected message using DCT strength 40.
    stego_image = dct.embed_raw(
        cover, protected_bits, strength=STRENGTH
    )

    STEGO_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_png(stego_image, str(STEGO_PATH))

    # Verify that the message can be recovered before uploading.
    extracted_raw = dct.extract_raw(stego_image)
    recovered_bits = ecc.recover(extracted_raw, ECC_CODE)

    ber = metrics.bit_error_rate(original_bits, recovered_bits)
    recovered_message = bits_to_text(recovered_bits)

    print("\nINSTAGRAM UPLOAD TEST - PREPARATION")
    print("-----------------------------------")
    print(f"Cover image:       {COVER_PATH}")
    print(f"Stego image:       {STEGO_PATH}")
    print(f"DCT strength:      {STRENGTH}")
    print(f"Error correction:  Hamming(7,4)")
    print(f"Original bits:     {len(original_bits)}")
    print(f"Protected bits:    {len(protected_bits)}")
    print(f"Original BER:      {ber:.6f}")
    print(f"Message verified:  {recovered_message == MESSAGE}")

    if recovered_message != MESSAGE or ber != 0:
        raise RuntimeError("Pre-upload verification failed.")

    print("\nReady to upload the PNG to Instagram.")


def evaluate(downloaded_path):
    """Evaluate the image downloaded from Instagram."""
    downloaded_path = Path(downloaded_path)

    if not downloaded_path.exists():
        raise FileNotFoundError(
            f"Downloaded image not found: {downloaded_path}"
        )

    original_stego = load_image(STEGO_PATH)
    downloaded = load_image(downloaded_path)
    original_bits = text_to_bits(MESSAGE)

    print("\nINSTAGRAM UPLOAD TEST - EVALUATION")
    print("----------------------------------")
    print(f"Downloaded image: {downloaded_path}")
    print(f"Original dimensions:   {original_stego.shape}")
    print(f"Downloaded dimensions: {downloaded.shape}")

    if original_stego.shape == downloaded.shape:
        identical = np.array_equal(original_stego, downloaded)
        print(f"Pixel-identical:       {identical}")

        if not identical:
            print(
                f"Image PSNR:            "
                f"{metrics.psnr(original_stego, downloaded):.4f} dB"
            )
            print(
                f"Image SSIM:            "
                f"{metrics.ssim(original_stego, downloaded):.6f}"
            )
    else:
        print("Pixel comparison skipped because image dimensions changed.")

    # Extract the embedded data and apply Hamming error correction.
    extracted_raw = dct.extract_raw(downloaded)
    recovered_bits = ecc.recover(extracted_raw, ECC_CODE)

    # Compare the original message with the recovered message.
    ber = metrics.bit_error_rate(original_bits, recovered_bits)
    recovered_message = bits_to_text(recovered_bits)

    print(f"\nDCT strength:           {STRENGTH}")
    print(f"Error correction:       Hamming(7,4)")
    print(f"Recovered payload BER:  {ber:.6f}")
    print(f"Message recovered:      {recovered_message == MESSAGE}")
    print(f"Recovered message:      {recovered_message!r}")

    if recovered_message == MESSAGE:
        print("\nRESULT: SUCCESS - the complete message survived the upload.")
    else:
        print("\nRESULT: MESSAGE NOT RECOVERED EXACTLY.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=["prepare", "evaluate"],
        help="Prepare the image or evaluate a downloaded image."
    )
    parser.add_argument(
        "downloaded_image",
        nargs="?",
        help="Path to the image downloaded from Instagram."
    )

    args = parser.parse_args()

    if args.action == "prepare":
        prepare()
    elif args.action == "evaluate":
        if not args.downloaded_image:
            parser.error("evaluate requires the downloaded image path.")
        evaluate(args.downloaded_image)


if __name__ == "__main__":
    main()
