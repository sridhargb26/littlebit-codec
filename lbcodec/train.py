"""Overfit one image: float warm-up -> convert layers (LittleBit or 8-bit) -> noisy-latent
training -> straight-through (exact rounding) fine-tuning. Then write the real file."""
import math, time
import numpy as np
import torch
from PIL import Image
from .model import Codec
from . import bitstream


def pick_device():
    if torch.backends.mps.is_available(): return "mps"
    if torch.cuda.is_available(): return "cuda"
    return "cpu"


def load_image(path):
    return np.array(Image.open(path).convert("RGB"))


def psnr(a, b):
    return 10 * np.log10(255 ** 2 / np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def _lb_mats(model):
    from .littlebit import LBMatrix
    return [l.mat for l in model.layers() if isinstance(l.mat, LBMatrix)]


def _run(model, x, opt, iters, mode, lam, npix, lr0, log, tag, every=500, anneal=None, temp=None):
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / max(1, iters))))
    for s in range(iters):
        if anneal is not None:                     # soft signs sharpen from k0 to k1 (log scale)
            k0, k1 = anneal
            k = k0 * (k1 / k0) ** (s / max(1, iters - 1))
            for m in _lb_mats(model): m.soft_k = k
        T = temp[0] * (temp[1] / temp[0]) ** (s / max(1, iters - 1)) if temp else 0.3
        xh, bits = model(mode, T)
        mse = torch.mean((xh - x) ** 2)
        loss = mse + lam * bits / npix
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            for y in model.latents: y.clamp_(-bitstream.LMAX, bitstream.LMAX)
        if log and (s % every == 0 or s == iters - 1):
            log(f"[{tag}] {s:5d}/{iters}  psnr {-10*math.log10(max(mse.item(),1e-10)):5.2f} dB  latent bpp {bits.item()/npix:.3f}")


def encode_image(img, lam=2e-3, preset="large", weights="lb", bpw=0.5, iters=(4000, 4000, 2000),
                 lr=1e-2, device=None, log=print, seed=0, lb_min_size=4096, lb_rank=16, sign_lr=3e-3):
    """Returns (bytes, decoded_image, info dict)."""
    torch.manual_seed(seed)
    device = device or pick_device()
    H, W = img.shape[:2]; npix = H * W
    x = torch.from_numpy(img).float().permute(2, 0, 1)[None].div(255).to(device)
    model = Codec(H, W, preset=preset).to(device)
    t0 = time.time()
    # A) everything in float
    def groups(scale):
        lat = [p for p in model.latents.parameters() if p.requires_grad]
        net = [p for n, p in model.named_parameters() if not n.startswith("latents") and p.requires_grad]
        return [{"params": lat, "lr": lr * scale}, {"params": net, "lr": net_lr * scale}]
    net_lr = lr / 10 if model.preset == "large" else lr
    opt = torch.optim.Adam(groups(1.0))
    _run(model, x, opt, iters[0], "noise", lam, npix, lr, log, "float")
    # B) convert the network layers, keep training with noisy latents
    from .littlebit import rank_for_bits
    for l in model.layers():
        m_, n_ = l.cout, l.cin * l.k * l.k
        if weights in ("lb", "float") and m_ * n_ >= lb_min_size:
            # LittleBit only where it pays: big matrices, rank never below lb_rank
            if weights == "lb":
                l.to_littlebit(rank=max(lb_rank, rank_for_bits(m_, n_, bpw)))
            else:
                continue                                       # 'float' = keep dense (upper bound, not storable)
        else:
            l.to_q8()                                          # small layers: 8-bit is cheap
    def groups_b(scale):
        g = groups(scale)
        if weights == "lb":
            uv = [p for m in _lb_mats(model) for p in (m.U, m.V)]
            ids = {id(p) for p in uv}
            g[1]["params"] = [p for p in g[1]["params"] if id(p) not in ids]
            g.append({"params": uv, "lr": sign_lr * scale * 4})
        return g
    opt = torch.optim.Adam(groups_b(0.25))
    _run(model, x, opt, iters[1], "soft", lam, npix, lr, log, weights, anneal=(1.0, 30.0) if weights == "lb" else None,
         temp=(0.3, 0.1))
    for m in _lb_mats(model): m.soft_k = None                   # from here on: true +/-1 signs
    # C) exact rounding of latents (straight-through), small learning rate
    opt = torch.optim.Adam(groups_b(0.025))
    _run(model, x, opt, iters[2], "ste", lam, npix, lr, log, weights + "+ste")
    net_bits = model.network_bits()
    if weights == "float":
        with torch.no_grad():
            xh = model.synth([torch.round(y) for y in model.latents]).clamp(0, 1)
        return None, None, dict(psnr=-10 * math.log10(torch.mean((xh - x) ** 2).item()), net_bytes=net_bits / 8)
    data = bitstream.encode(model, weights)
    dec = bitstream.decode(data)
    # the encoder's own view (on-disk weights, rounded latents) must equal what the decoder produced
    with torch.no_grad():
        own = model.synth([torch.round(y) for y in model.latents]).clamp(0, 1)[0].permute(1, 2, 0).numpy()
    own = np.round(own * 255).astype(np.uint8)
    exact = int(np.abs(own.astype(int) - dec.astype(int)).max()) <= 1
    info = dict(bytes=len(data), bpp=8 * len(data) / npix, psnr=psnr(dec, img), net_bytes=net_bits / 8,
                seconds=time.time() - t0, exact=exact, preset=preset, weights=weights, bpw=bpw, lam=lam)
    if log:
        log(f"file {len(data)/1024:.2f} KB ({info['bpp']:.3f} bpp), network {net_bits/8/1024:.2f} KB, "
            f"decoded PSNR {info['psnr']:.2f} dB, {info['seconds']:.0f}s")
    return data, dec, info
