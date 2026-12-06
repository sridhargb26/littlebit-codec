"""Run the codec on every image in a folder (e.g. on Kaggle) and compare with JPEG / WebP / AVIF.

  python scripts/batch.py --images /kaggle/input/kodak --out /kaggle/working/results \
      --lams 1e-2 4e-3 2e-3 1e-3 --configs large:lb small:q8

* Resumable: finished (image, config, lambda) runs are skipped if you restart.
* Writes results.json (every point), summary.txt (BD-rate vs AVIF per image + average) and
  one chart per image.
"""
import argparse, glob, io, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from PIL import Image
from lbcodec.train import encode_image, load_image, psnr


def bd_rate(ref, test):
    """Bjontegaard delta rate (%): average file-size change of `test` vs `ref` at equal PSNR.
    Negative = test is smaller. Points: list of (bytes, psnr)."""
    if len(ref) < 4 or len(test) < 4:
        return None
    r1, p1 = np.log([b for b, _ in ref]), np.array([p for _, p in ref])
    r2, p2 = np.log([b for b, _ in test]), np.array([p for _, p in test])
    lo, hi = max(p1.min(), p2.min()), min(p1.max(), p2.max())
    if hi <= lo:
        return None
    f1, f2 = np.polyfit(p1, r1, 3), np.polyfit(p2, r2, 3)
    i1, i2 = np.polyint(f1), np.polyint(f2)
    a1 = (np.polyval(i1, hi) - np.polyval(i1, lo)) / (hi - lo)
    a2 = (np.polyval(i2, hi) - np.polyval(i2, lo)) / (hi - lo)
    return (np.exp(a2 - a1) - 1) * 100


def reference_codecs(img):
    out = {"jpeg": [], "webp": [], "avif": []}
    for q in [5, 10, 15, 20, 30, 40, 50, 60, 75, 85]:
        for key, fmt, kw in [("jpeg", "JPEG", {"optimize": True}), ("webp", "WEBP", {"method": 6}), ("avif", "AVIF", {"speed": 4})]:
            try:
                b = io.BytesIO(); Image.fromarray(img).save(b, fmt, quality=q, **kw); n = len(b.getvalue()); b.seek(0)
                out[key].append((n, psnr(np.array(Image.open(b).convert("RGB")), img)))
            except Exception:
                pass
    return out


p = argparse.ArgumentParser()
p.add_argument("--images", required=True, help="folder of PNG/JPG images")
p.add_argument("--out", default="results")
p.add_argument("--lams", type=float, nargs="+", default=[1e-2, 4e-3, 2e-3, 1e-3])
p.add_argument("--configs", nargs="+", default=["large:lb", "small:q8"], help="preset:weights (weights = lb or q8)")
p.add_argument("--iters", type=int, nargs=3, default=[10000, 15000, 5000])
p.add_argument("--bpw", type=float, default=0.5)
p.add_argument("--lb-min-size", type=int, default=2048)
p.add_argument("--lb-rank", type=int, default=16)
p.add_argument("--max-images", type=int, default=0, help="0 = all")
a = p.parse_args()

os.makedirs(a.out, exist_ok=True)
rpath = os.path.join(a.out, "results.json")
res = json.load(open(rpath)) if os.path.exists(rpath) else {}
files = sorted(f for f in glob.glob(os.path.join(a.images, "*")) if f.lower().endswith((".png", ".jpg", ".jpeg")))
if a.max_images: files = files[:a.max_images]
print(f"{len(files)} images, {len(a.configs)} configs, {len(a.lams)} lambdas", flush=True)

for f in files:
    name = os.path.basename(f); img = load_image(f)
    r = res.setdefault(name, {})
    if "ref" not in r:
        r["ref"] = reference_codecs(img); json.dump(res, open(rpath, "w"))
    for cfg in a.configs:
        preset, weights = cfg.split(":")
        pts = r.setdefault(cfg, {})
        for lam in a.lams:
            if str(lam) in pts: continue
            t = time.time()
            data, dec, info = encode_image(img, lam, preset, weights, a.bpw, tuple(a.iters), log=None,
                                           lb_min_size=a.lb_min_size, lb_rank=a.lb_rank)
            pts[str(lam)] = {"bytes": info["bytes"], "psnr": info["psnr"], "net_bytes": info["net_bytes"], "exact": info["exact"]}
            json.dump(res, open(rpath, "w"), indent=1)
            print(f"{name} {cfg} lam={lam}: {info['bytes']/1024:.2f} KB (network {info['net_bytes']/1024:.2f} KB) "
                  f"{info['psnr']:.2f} dB  exact={info['exact']}  {time.time()-t:.0f}s", flush=True)

# ---- summary: BD-rate vs AVIF (negative = smaller than AVIF at the same quality)
lines, agg = [], {c: [] for c in a.configs + ["webp", "jpeg"]}
for name, r in res.items():
    avif = r["ref"].get("avif", [])
    row = [name]
    for c in a.configs:
        pts = [(v["bytes"], v["psnr"]) for v in r.get(c, {}).values()]
        bd = bd_rate(avif, pts); row.append(f"{c}: {bd:+.1f}%" if bd is not None else f"{c}: n/a")
        if bd is not None: agg[c].append(bd)
    for c in ["webp", "jpeg"]:
        bd = bd_rate(avif, r["ref"].get(c, [])); row.append(f"{c}: {bd:+.1f}%" if bd is not None else f"{c}: n/a")
        if bd is not None: agg[c].append(bd)
    lines.append("  ".join(row))
lines.append("AVERAGE BD-rate vs AVIF: " + "  ".join(f"{c}: {np.mean(v):+.1f}%" for c, v in agg.items() if v))
open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
for name, r in res.items():
    fig, ax = plt.subplots(figsize=(7, 4.5))
    series = list(r["ref"].items()) + [(c, [(v["bytes"], v["psnr"]) for v in r.get(c, {}).values()]) for c in a.configs]
    for k, pts in series:
        if not pts: continue
        x, y = zip(*sorted((b / 1024, q) for b, q in pts)); ax.plot(x, y, "o-", ms=4, label=k)
    ax.set_xlabel("File size (KB)"); ax.set_ylabel("PSNR (dB)"); ax.grid(alpha=0.3); ax.legend(frameon=False); ax.set_title(name)
    plt.savefig(os.path.join(a.out, os.path.splitext(name)[0] + "_chart.png"), dpi=110, bbox_inches="tight"); plt.close()
