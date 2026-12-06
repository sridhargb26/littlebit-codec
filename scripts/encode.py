"""Compress one image to a .lbc file.

  python scripts/encode.py photo.png photo.lbc --lam 2e-3 --preset large --weights lb --bpw 0.5
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from PIL import Image
from lbcodec.train import encode_image, load_image

p = argparse.ArgumentParser()
p.add_argument("input"); p.add_argument("output")
p.add_argument("--lam", type=float, default=2e-3, help="bigger = smaller file, lower quality")
p.add_argument("--preset", default="large", choices=["small", "large"])
p.add_argument("--weights", default="lb", choices=["lb", "q8"], help="lb = LittleBit, q8 = 8-bit baseline")
p.add_argument("--bpw", type=float, default=0.5, help="LittleBit bits per weight")
p.add_argument("--iters", type=int, nargs=3, default=[6000, 6000, 3000], help="float / converted / exact-rounding steps")
p.add_argument("--lb-min-size", type=int, default=4096, help="layers with fewer weights stay 8-bit")
p.add_argument("--lb-rank", type=int, default=16, help="minimum LittleBit rank for big layers")
p.add_argument("--device", default=None, help="mps, cuda or cpu (auto by default)")
p.add_argument("--save-decoded", default=None, help="also write the decoded image (PNG)")
a = p.parse_args()

data, dec, info = encode_image(load_image(a.input), a.lam, a.preset, a.weights, a.bpw, tuple(a.iters), device=a.device,
                              lb_min_size=a.lb_min_size, lb_rank=a.lb_rank)
open(a.output, "wb").write(data)
if a.save_decoded:
    Image.fromarray(dec).save(a.save_decoded)
print(f"wrote {a.output}: {info['bytes']} bytes, {info['bpp']:.3f} bpp, PSNR {info['psnr']:.2f} dB, exact decode: {info['exact']}")
