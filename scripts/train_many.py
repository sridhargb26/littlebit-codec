"""Train one model per λ, spread over all available GPUs (e.g. Kaggle 'T4 x2' runs 2 at once).

  python scripts/train_many.py --lams 8e-3 4e-3 2e-3 1e-3 --runs runs -- --data div2k --steps 20000 8000 2000

Everything after `--` is passed to train_dataset.py. Each run is resumable; logs go to runs/lam_X/log.txt.
"""
import argparse, os, subprocess, sys, time
import torch

p = argparse.ArgumentParser()
p.add_argument("--lams", type=float, nargs="+", required=True)
p.add_argument("--runs", default="runs")
a, extra = p.parse_known_args()
extra = [x for x in extra if x != "--"]
n_gpu = max(1, torch.cuda.device_count())
here = os.path.dirname(os.path.abspath(__file__))
print(f"{len(a.lams)} models on {n_gpu} GPU(s)", flush=True)

queue, running = list(a.lams), {}


def stop_all(*_):
    for g, (lam, proc, out) in running.items():
        proc.terminate()
    for g, (lam, proc, out) in running.items():
        try: proc.wait(30)
        except Exception: proc.kill()
    print("stopped all training processes (progress is kept in the checkpoints)", flush=True)
    sys.exit(1)


import signal
signal.signal(signal.SIGTERM, stop_all)
try:
  while queue or running:
      for g in range(n_gpu):
          if g not in running and queue:
              lam = queue.pop(0); out = os.path.join(a.runs, f"lam_{lam}"); os.makedirs(out, exist_ok=True)
              env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
              f = open(os.path.join(out, "stdout.txt"), "a")
              running[g] = (lam, subprocess.Popen([sys.executable, "-u", os.path.join(here, "train_dataset.py"),
                                                   "--out", out, "--lam", str(lam), *extra], env=env, stdout=f, stderr=subprocess.STDOUT), out)
              print(f"GPU {g}: started λ={lam}", flush=True)
      time.sleep(60)
      for g, (lam, proc, out) in list(running.items()):
          last = open(os.path.join(out, "log.txt")).read().strip().splitlines()[-1:] if os.path.exists(os.path.join(out, "log.txt")) else ["starting"]
          if proc.poll() is not None:
              print(f"GPU {g}: λ={lam} finished (exit {proc.returncode}) | {last[0] if last else ''}", flush=True)
              if proc.returncode != 0:
                  print(open(os.path.join(out, "stdout.txt")).read()[-2000:], flush=True)
              del running[g]
          else:
              print(f"GPU {g}: λ={lam} | {last[0] if last else ''}", flush=True)

except KeyboardInterrupt:
    stop_all()
