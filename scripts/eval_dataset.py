"""Evaluate dataset-trained models (one run folder per λ) on test images vs JPEG / WebP / AVIF.

  python scripts/eval_dataset.py --runs runs/lam_* --images kodak --refine 300 --out eval

For every image and run: encoder -> latents -> (optional) per-image latent refinement ->
real .lbc file (latents only) -> decode with the shared decoder -> PSNR, exact-decode check.
Writes eval/results.json, eval/summary.txt (BD-rate vs AVIF), and eval/average_chart.png.
"""
import argparse, glob, json, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from lbcodec.ae import SharedCodec
from lbcodec.data import get_kodak, list_images
from lbcodec.littlebit import rank_for_bits, LBMatrix
from lbcodec.train import load_image
from lbcodec import bitstream
from lbcodec.evaluate import psnr, reference_codecs, bd_rate

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", required=True, help="run folders made by train_dataset.py")
p.add_argument("--images", default="kodak", help="'kodak' (auto-download) or a folder")
p.add_argument("--refine", type=int, default=300, help="per-image latent refinement steps (0 = encoder only)")
p.add_argument("--out", default="eval")
p.add_argument("--max-images", type=int, default=0)
p.add_argument("--data-root", default="data")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
files = list_images(get_kodak(a.data_root) if a.images == "kodak" else a.images)
if a.max_images: files = files[:a.max_images]


def load_run(run):
    cfg = json.load(open(os.path.join(run, "config.json")))
    m = SharedCodec(preset=cfg["preset"]).to(dev)
    for l in m.layers():
        mm, nn_ = l.cout, l.cin * l.k * l.k
        if cfg["weights"] == "lb" and mm * nn_ >= cfg["lb_min_size"]:
            l.to_littlebit(rank=max(cfg["lb_rank"], rank_for_bits(mm, nn_, cfg["bpw"])))
        else:
            l.to_q8()
    m.to(dev)
    m.load_state_dict(torch.load(os.path.join(run, "checkpoint.pt"), map_location=dev)["model"])
    for l in m.layers():
        if isinstance(l.mat, LBMatrix): l.mat.soft_k = None
    m.eval()
    return m, open(os.path.join(run, "decoder.lbd"), "rb").read(), cfg


def refine(codec, x, steps, lam):
    for p_ in codec.arm.parameters(): p_.requires_grad_(False)
    for p_ in codec.syn.parameters(): p_.requires_grad_(False)
    opt = torch.optim.Adam(codec.latents.parameters(), lr=5e-3)
    npix = x.shape[2] * x.shape[3]
    for s in range(steps):
        frac = s / max(1, steps - 1)
        mode, T = ("soft", 0.3 * (1 / 3) ** (frac / 0.8)) if frac < 0.8 else ("ste", 0.1)
        xh, bits = codec(mode, T) if mode == "ste" else codec(mode, T)
        loss = torch.mean((xh - x) ** 2) + lam * bits / npix
        opt.zero_grad(); loss.backward(); opt.step()


res = {}
rpath = os.path.join(a.out, "results.json")
if os.path.exists(rpath): res = json.load(open(rpath))
for run in a.runs:
    model, dec_bytes, cfg = load_run(run)
    print(f"== {run}: λ={cfg['lam']}, shared decoder {len(dec_bytes)/1024:.1f} KB", flush=True)
    for f in files:
        name = os.path.basename(f); r = res.setdefault(name, {})
        img = load_image(f)
        if "ref" not in r: r["ref"] = reference_codecs(img)
        key = f"{cfg['preset']}:{cfg['weights']}"
        if str(cfg["lam"]) in r.get(key, {}): continue
        t = time.time()
        x = torch.from_numpy(img).float().permute(2, 0, 1)[None].div(255).to(dev)
        codec = model.to_codec(x)
        if a.refine: refine(codec, x, a.refine, cfg["lam"])
        data = bitstream.encode(codec, shared_decoder=dec_bytes)
        out = bitstream.decode(data, shared_decoder=dec_bytes)
        with torch.no_grad():
            own = np.round(codec.synth([torch.round(y) for y in codec.latents]).clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        exact = int(np.abs(own.astype(int) - out.astype(int)).max()) <= 1
        r.setdefault(key, {})[str(cfg["lam"])] = {"bytes": len(data), "psnr": psnr(out, img), "exact": exact}
        json.dump(res, open(rpath, "w"), indent=1)
        print(f"  {name}: {len(data)/1024:.2f} KB ({8*len(data)/img.shape[0]/img.shape[1]:.3f} bpp)  "
              f"{psnr(out, img):.2f} dB  exact={exact}  {time.time()-t:.0f}s", flush=True)

# summary: BD-rate vs AVIF per image and on average
keys = sorted({k for r in res.values() for k in r if k != "ref"})
agg = {k: [] for k in keys + ["webp", "jpeg"]}; lines = []
for name, r in sorted(res.items()):
    avif = r["ref"].get("avif", []); row = [name]
    for k in keys:
        bd = bd_rate(avif, [(v["bytes"], v["psnr"]) for v in r.get(k, {}).values()])
        row.append(f"{k}: " + (f"{bd:+.1f}%" if bd is not None else "n/a"))
        if bd is not None: agg[k].append(bd)
    for k in ["webp", "jpeg"]:
        bd = bd_rate(avif, r["ref"].get(k, []))
        if bd is not None: agg[k].append(bd)
    lines.append("  ".join(row))
lines.append("AVERAGE BD-rate vs AVIF (negative = smaller than AVIF): " +
             "  ".join(f"{k}: {np.mean(v):+.1f}%" for k, v in agg.items() if v))
open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

# average rate-quality chart over all images (mean bpp vs mean PSNR per setting)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 4.5))
first = next(iter(res.values()))
for k in ["jpeg", "webp", "avif"]:
    n = min(len(r["ref"].get(k, [])) for r in res.values())
    if n: ax.plot([np.mean([8 * r["ref"][k][i][0] / (512 * 768) for r in res.values()]) for i in range(n)],
                  [np.mean([r["ref"][k][i][1] for r in res.values()]) for i in range(n)], "o-", ms=4, label=k)
for k in keys:
    lams = sorted(first.get(k, {}).keys(), key=float)
    pts = [(np.mean([8 * r[k][l]["bytes"] / (512 * 768) for r in res.values() if l in r.get(k, {})]),
            np.mean([r[k][l]["psnr"] for r in res.values() if l in r.get(k, {})])) for l in lams]
    if pts: ax.plot(*zip(*sorted(pts)), "o-", lw=2.5, label=k)
ax.set_xlabel("bits per pixel (approx., Kodak size)"); ax.set_ylabel("PSNR (dB)"); ax.grid(alpha=0.3); ax.legend(frameon=False)
plt.savefig(os.path.join(a.out, "average_chart.png"), dpi=120, bbox_inches="tight")
