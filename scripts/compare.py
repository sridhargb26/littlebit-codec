"""Quality vs file size: LittleBit codec vs 8-bit baseline vs JPEG / WebP / AVIF.

  python scripts/compare.py photo.png --lams 8e-3 4e-3 2e-3 1e-3 --out results
Writes results/results.json and results/chart.png.
"""
import argparse, io, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from PIL import Image
from lbcodec.train import encode_image, load_image, psnr

p = argparse.ArgumentParser()
p.add_argument("input")
p.add_argument("--lams", type=float, nargs="+", default=[8e-3, 4e-3, 2e-3, 1e-3])
p.add_argument("--configs", nargs="+", default=["large:lb:0.5", "small:q8:0"],
               help="preset:weights:bpw  (e.g. large:lb:0.5 small:q8:0 small:lb:1.0)")
p.add_argument("--iters", type=int, nargs=3, default=[6000, 6000, 3000])
p.add_argument("--out", default="results")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
img = load_image(a.input)
res = {"jpeg": [], "webp": [], "avif": []}
for q in [5, 10, 15, 20, 30, 40, 50, 60, 75, 85]:
    for key, fmt, kw in [("jpeg", "JPEG", {"optimize": True}), ("webp", "WEBP", {"method": 6}), ("avif", "AVIF", {"speed": 4})]:
        try:
            buf = io.BytesIO(); Image.fromarray(img).save(buf, fmt, quality=q, **kw); n = len(buf.getvalue()); buf.seek(0)
            res[key].append((n, psnr(np.array(Image.open(buf).convert("RGB")), img)))
        except Exception as e:  # e.g. Pillow without AVIF support
            pass
for cfg in a.configs:
    preset, weights, bpw = cfg.split(":")
    res[cfg] = []
    for lam in a.lams:
        print(f"== {cfg}  lambda={lam}", flush=True)
        data, dec, info = encode_image(img, lam, preset, weights, float(bpw) or 1.0, tuple(a.iters))
        res[cfg].append((info["bytes"], info["psnr"]))
        open(os.path.join(a.out, f"{cfg.replace(':','_')}_{lam}.lbc"), "wb").write(data)
        json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
fig, ax = plt.subplots(figsize=(8, 5.5))
for (k, pts), c in zip(res.items(), colors):
    if not pts: continue
    x, y = zip(*sorted((n / 1024, q) for n, q in pts))
    ax.plot(x, y, "o-", color=c, lw=2, ms=5, label=k)
ax.set_xlabel("File size (KB)"); ax.set_ylabel("PSNR (dB)"); ax.grid(alpha=0.3); ax.legend(frameon=False)
ax.set_title(f"{os.path.basename(a.input)}: quality vs file size")
plt.savefig(os.path.join(a.out, "chart.png"), dpi=130, bbox_inches="tight")
print("wrote", os.path.join(a.out, "chart.png"))
