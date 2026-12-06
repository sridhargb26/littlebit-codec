# LittleBit Codec

An overfitted neural image codec (Cool-chic style) whose networks are stored with
**LittleBit** sub-1-bit weights. Written from scratch for this project; it does not reuse
Samsung's LittleBit code (that code is licensed non-commercial only).

## The idea

A normal codec (JPEG, WebP, AVIF) uses fixed transforms. Here each image is turned into
a tiny neural network that is trained to reproduce *that one image*:

```
latent grids (7 sizes, integers)  ──upsample──▶  synthesis network  ──▶  RGB image
          │
          └── probability model (ARM) predicts each latent from its neighbours ──▶ range coder
```

The file contains the latents **and the network weights**. Weight bits count against the
file size, so normal overfitted codecs must keep their network tiny (a few thousand weights
at ~8 bits each).

LittleBit stores each weight matrix as `diag(h) · sign(U) · diag(l) · sign(V) · diag(g)`
(±1 factors + three short float16 scale vectors). At ~0.5 bits per weight, a network about
**15× larger** costs the same bytes, and a larger network can model the image better. That
is the bet this project tests: `--preset large --weights lb` against the classic
`--preset small --weights q8`.

## Two ways to use LittleBit

| | Per-image (overfitted) | **Dataset-trained** |
|---|---|---|
| Training | for each photo, minutes on a GPU | once, on thousands of photos (DIV2K) |
| File contains | network + latents | **latents only** (+ 4-byte decoder ID) |
| LittleBit shrinks | each file | the shared decoder program (`decoder.lbd`) |
| Scripts | `encode.py`, `decode.py`, `batch.py` | `train_dataset.py`, `eval_dataset.py` |
| Kaggle notebook | `notebooks/kaggle_per_image.ipynb` | `notebooks/kaggle_dataset.ipynb` |

### Kaggle: no uploads needed
Open a new Kaggle notebook, choose **File → Import Notebook → GitHub**, and enter
`sridhargb26/littlebit-codec` (or upload the `.ipynb` from `notebooks/`). Set Accelerator = GPU
and Internet = On, then run all cells. The notebook clones this repo and downloads DIV2K
(training) and Kodak (testing) by itself.

### Dataset mode from the command line
```bash
python scripts/train_dataset.py --data div2k --out runs/lam_2e-3 --lam 2e-3     # repeat for 4 values of --lam
python scripts/eval_dataset.py --runs runs/lam_* --images kodak --refine 300 --out eval
```
`eval/summary.txt` gives the BD-rate against AVIF. Every evaluated file is decoded with the
shared decoder and checked for exact reconstruction.

## Install (Mac with Apple Silicon)

```bash
cd littlebit-codec
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Training runs on the Apple GPU (MPS) automatically, or CUDA / CPU elsewhere.

## Use

```bash
# compress
python scripts/encode.py photo.png photo.lbc --lam 2e-3 --preset large --weights lb --bpw 0.5 --save-decoded photo_lbc.png
# decompress
python scripts/decode.py photo.lbc photo_decoded.png
# full comparison: LittleBit-large vs 8-bit-small vs JPEG/WebP/AVIF, several file sizes
python scripts/compare.py photo.png --lams 8e-3 4e-3 2e-3 1e-3 --out results
```

Knobs:
- `--lam`: rate/quality trade-off. Bigger means a smaller file and lower quality.
- `--preset small|large`: network size (about 3k vs 48k weights).
- `--weights lb|q8`: LittleBit or 8-bit weights.
- `--bpw`: LittleBit bits per weight (sets each layer's rank).
- `--iters A B C`: training steps. A = float warm-up, B = after converting to LittleBit
  (noisy latents), C = exact rounding. Quality keeps improving up to ~10–30k total steps.

## How a file is made

1. **Float warm-up.** Latents + networks are trained together to minimise
   `MSE + λ · bits`, with latents rounded by adding uniform noise.
2. **LittleBit conversion.** Every layer's trained weight is factorised with SVD,
   rotated with ITQ (so the signs lose less), then binarised. Training continues with
   **SmoothSign** (true sign forward, smooth slope backward). This is LittleBit's
   quantisation-aware training.
3. **Exact rounding.** A short fine-tune with straight-through rounding of the latents.
4. **Writing the file.** Weights are packed (sign bits + float16 scales). Latents are
   range-coded with the learned Laplace model, in "wavefront" order (`t = 3·row + col`) so
   the decoder always has the neighbours it needs. Encoder and decoder compute
   probabilities identically. `encode.py` re-decodes every file and reports `exact decode`.

## File layout (`.lbc`)

```
"LBC1" | H W levels preset arm_width weight_kind
per layer: [rank:u16] sign(U) bits | sign(V) bits | h,l,g float16 | bias float16    (LittleBit)
           or  per-row float16 scale | int8 weights | bias float16                   (8-bit)
latents: u32 word count | range-coder words
```

## Limitations

- Encoding means training: minutes per image even on a GPU. Decoding is fast.
- PSNR-only training; no perceptual loss.
- Bit-exact decoding is guaranteed on the same machine and library versions. Across
  different CPUs, float differences could in principle break decoding. Production codecs
  (Cool-chic) solve this with integer-only probability models.
- RGB at full resolution; no YUV 4:2:0 mode yet.

## Status: test results (CPU, 128×192 crop of the gala image, λ = 2e-3)

Same large network (≈48k weights), 1500 + 1500 + 800 training steps:

| Network weights | File | Network part | PSNR |
|---|---|---|---|
| float32 (not storable, upper bound) | – | 173 KB | 29.72 dB |
| 8-bit everywhere | 49.5 KB | 47.5 KB | 29.71 dB |
| **LittleBit (big layers) + 8-bit (small layers)** | **12.7 KB** | **10.6 KB** | **29.25 dB** |
| small network, 8-bit (classic overfitted codec) | 5.5 KB | 3.5 KB | 29.38 dB |
| AVIF (reference) | 1.8 KB | – | 29.2 dB |

**LittleBit works:** the big layers shrink about 40× versus float, and the whole network 4.5×
versus 8-bit, while quality drops only 0.46 dB. Two fixes made this work: (1) LittleBit is
used only on large layers with a minimum rank of 16 (`--lb-min-size`, `--lb-rank`), because
at very low ranks the scale vectors eat the budget and the layer collapses; (2) signs are
binarised gradually (`tanh(k·x)` with `k` rising from 1 to 30) and the sign factors get a
higher learning rate.

**But the codec does not beat AVIF yet.** On a 24,576-pixel crop, any network costs more
than AVIF's whole file. The network cost is fixed per image, so it matters much less on
large photos. Next steps:

1. Run on full-size images (`scripts/compare.py`) with long training on the Mac.
2. Lower `--lb-min-size` to 2048 so the 48×48 layers also use LittleBit (≈4 KB less).
3. Reduce the network: fewer channels in the big layers, or rank 8 with residual LittleBit.
4. Train longer: quality was still rising when training stopped.
