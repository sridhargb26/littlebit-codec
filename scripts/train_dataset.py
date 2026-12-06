"""Train ONE encoder + shared LittleBit decoder on many images (one run per quality level λ).

  python scripts/train_dataset.py --data div2k --out runs/lam_2e-3 --lam 2e-3

Stages: A) float training (noisy latents)  B) LittleBit conversion + gradual binarisation +
soft rounding  C) exact rounding (straight-through). Checkpoints every --save-every steps and
resumes automatically if the run folder already has one (Kaggle sessions stop after ~12 h).
Outputs in --out:  decoder.lbd (the shared decoder file), checkpoint.pt, config.json, log.txt
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from lbcodec.ae import SharedCodec
from lbcodec.data import RandomCrops, get_div2k
from lbcodec.littlebit import LBMatrix, rank_for_bits
from lbcodec.bitstream import pack_layers

p = argparse.ArgumentParser()
p.add_argument("--data", default="div2k", help="'div2k', 'div2k-valid' (small, quick) or a folder of images")
p.add_argument("--out", required=True)
p.add_argument("--lam", type=float, default=2e-3)
p.add_argument("--preset", default="large", choices=["small", "large"])
p.add_argument("--weights", default="lb", choices=["lb", "q8"])
p.add_argument("--steps", type=int, nargs=3, default=[150000, 50000, 10000], help="stage A, B, C")
p.add_argument("--batch", type=int, default=8)
p.add_argument("--crop", type=int, default=256)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--bpw", type=float, default=0.5)
p.add_argument("--lb-min-size", type=int, default=2048)
p.add_argument("--lb-rank", type=int, default=16)
p.add_argument("--workers", type=int, default=2)
p.add_argument("--save-every", type=int, default=2000)
p.add_argument("--data-root", default="data")
a = p.parse_args()

os.makedirs(a.out, exist_ok=True)
# refuse to run twice on the same folder (two copies would overwrite each other's checkpoints)
lock = os.path.join(a.out, "running.pid")
if os.path.exists(lock):
    try:
        old = int(open(lock).read()); os.kill(old, 0)
        sys.exit(f"another training process (pid {old}) is already using {a.out}; stop it first")
    except (ValueError, ProcessLookupError, PermissionError):
        pass
open(lock, "w").write(str(os.getpid()))
import atexit; atexit.register(lambda: os.path.exists(lock) and os.remove(lock))
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
folder = {"div2k": lambda: get_div2k(a.data_root, "train"), "div2k-valid": lambda: get_div2k(a.data_root, "valid")}.get(a.data, lambda: a.data)()
loader = iter(torch.utils.data.DataLoader(RandomCrops(folder, a.crop), batch_size=a.batch, num_workers=a.workers))
logf = open(os.path.join(a.out, "log.txt"), "a")
def log(m):
    print(m, flush=True); logf.write(m + "\n"); logf.flush()

model = SharedCodec(preset=a.preset).to(dev)
ckpt_path = os.path.join(a.out, "checkpoint.pt")
total = sum(a.steps)


def convert(model):
    """LittleBit on big layers, 8-bit on small ones (or 8-bit everywhere for the baseline)."""
    ranks = {}
    for i, l in enumerate(model.layers()):
        m, n = l.cout, l.cin * l.k * l.k
        if a.weights == "lb" and m * n >= a.lb_min_size:
            l.to_littlebit(rank=max(a.lb_rank, rank_for_bits(m, n, a.bpw))); ranks[i] = l.mat.r
        else:
            l.to_q8()
    return ranks


def lb_mats():
    return [l.mat for l in model.layers() if isinstance(l.mat, LBMatrix)]


def make_opt(stage):
    lr = {0: a.lr, 1: a.lr / 2, 2: a.lr / 10}[stage]
    enc = list(model.encoder.parameters())
    uv = [p for m in lb_mats() for p in (m.U, m.V)]
    ids = {id(p) for p in enc + uv}
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in ids]
    groups = [{"params": enc, "lr": lr}, {"params": rest, "lr": lr}]
    if uv: groups.append({"params": uv, "lr": lr * 10})        # let signs flip
    return torch.optim.Adam(groups)


step, stage = 0, 0
if os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path, map_location=dev)
    step = ck["step"]; stage = 0 if step < a.steps[0] else (1 if step < a.steps[0] + a.steps[1] else 2)
    if stage > 0: convert(model); model.to(dev)
    model.load_state_dict(ck["model"])
    opt = make_opt(stage)
    try: opt.load_state_dict(ck["opt"])
    except Exception: pass
    log(f"resumed at step {step} (stage {'ABC'[stage]})")
else:
    opt = make_opt(0)
json.dump(vars(a), open(os.path.join(a.out, "config.json"), "w"), indent=1)

t0, run_mse, run_bpp = time.time(), 0.0, 0.0
while step < total:
    new_stage = 0 if step < a.steps[0] else (1 if step < a.steps[0] + a.steps[1] else 2)
    if new_stage != stage:
        if stage == 0:
            convert(model); model.to(dev)
            log(f"converted layers: " + ", ".join(f"{l.cout}x{l.cin*l.k*l.k}:{'LB r=' + str(l.mat.r) if isinstance(l.mat, LBMatrix) else '8-bit'}" for l in model.layers()))
        if new_stage == 2:
            for m in lb_mats(): m.soft_k = None
        stage = new_stage; opt = make_opt(stage)
    # schedules
    s0 = step - (a.steps[0] if stage >= 1 else 0) - (a.steps[1] if stage == 2 else 0)
    n_stage = a.steps[stage]; frac = s0 / max(1, n_stage - 1)
    for g in opt.param_groups:
        g.setdefault("base_lr", g["lr"]); g["lr"] = g["base_lr"] * (0.5 * (1 + math.cos(math.pi * frac)) if stage > 0 else 1.0)
    if stage == 1:
        for m in lb_mats(): m.soft_k = 1.0 * 30.0 ** frac
        mode, T = "soft", 0.3 * (1 / 3) ** frac
    elif stage == 2:
        mode, T = "ste", 0.1
    else:
        mode, T = "noise", 0.3

    x = next(loader).to(dev)
    xh, bits = model(x, mode, T)
    mse = torch.mean((xh - x) ** 2); bpp = bits / (x.shape[0] * x.shape[2] * x.shape[3])
    loss = mse + a.lam * bpp
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); step += 1
    run_mse += mse.item(); run_bpp += bpp.item()
    if step % 200 == 0 or step == total:
        k = 200 if step % 200 == 0 else (step % 200)
        log(f"step {step}/{total} stage {'ABC'[stage]}  PSNR {-10*math.log10(run_mse/k):.2f} dB  bpp {run_bpp/k:.3f}  "
            f"{(time.time()-t0)/k:.2f}s/step")
        run_mse = run_bpp = 0.0; t0 = time.time()
    if step % a.save_every == 0 or step == total:
        torch.save({"step": step, "model": model.state_dict(), "opt": opt.state_dict()}, ckpt_path)

dec = pack_layers(model)
open(os.path.join(a.out, "decoder.lbd"), "wb").write(dec)
n_w = sum(l.cout * l.cin * l.k * l.k + l.cout for l in model.layers())
log(f"done. shared decoder: {len(dec)/1024:.1f} KB (float32 would be {4*n_w/1024:.1f} KB)")
