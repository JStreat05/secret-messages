"""Command-line example: hide a text message in a PNG with LSB, then reveal it.

  python -m experiments.demo hide  data/covers/cover1.png "meet at noon" data/stego/demo.png
  python -m experiments.demo reveal data/stego/demo.png

LSB does not survive JPEG, so keep the stego image as PNG. For the DCT + Hamming
social-media test, use experiments/social_upload_test.py.
"""
import sys

from stego import lsb
from stego.attacks import load_image, save_png
from stego.payload import bits_to_text, text_to_bits

METHOD = lsb


def main(argv):
    if argv[0] == "hide":
        cover, message, out = argv[1], argv[2], argv[3]
        save_png(METHOD.embed(load_image(cover), text_to_bits(message)), out)
        print(f"saved {out}")
    elif argv[0] == "reveal":
        print(bits_to_text(METHOD.extract(load_image(argv[1]))))
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:] or ["help"])
