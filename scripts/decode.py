"""Decode a .lbc file to PNG.   python scripts/decode.py photo.lbc photo_decoded.png"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from PIL import Image
from lbcodec.bitstream import decode

src, dst = sys.argv[1], sys.argv[2]
Image.fromarray(decode(open(src, "rb").read())).save(dst)
print("wrote", dst)
