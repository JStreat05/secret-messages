"""The fun demo: hide a message, post the image, download it, decode it.

  python -m experiments.demo hide  data/covers/photo.png "meet at noon" data/stego/photo_stego.png
  python -m experiments.demo reveal data/attacked/photo_downloaded.jpg
"""
import sys

from stego import lsb
from stego.attacks import load_image, save_png
from stego.payload import bits_to_text, text_to_bits

# Switch to stego.dct (+ ECC) for the social-media round trip; LSB will not survive JPEG.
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
