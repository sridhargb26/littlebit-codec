"""Dataset-trained codec: one encoder + one shared decoder for all images.

  image -> Encoder -> latent pyramid (same layout as the per-image codec)
        -> ARM probability model -> range coder           (file = latents only)
        -> Synthesis network -> image                     (decoder shipped once, LittleBit-compressed)

The ARM and Synthesis are the same classes as the per-image codec, so the bitstream code is
shared. LittleBit here shrinks the decoder program (download size, speed), not the file.
"""
import copy, math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .model import ARM, Synthesis, PRESETS, Codec, CONTEXT, laplace_bits, soft_round


class Encoder(nn.Module):
    def __init__(self, n_levels=7, ch=64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, ch, 3, padding=1), nn.ReLU(), nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU())
        self.down = nn.ModuleList([nn.Sequential(nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.ReLU(),
                                                 nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU()) for _ in range(n_levels - 1)])
        self.heads = nn.ModuleList([nn.Sequential(nn.Conv2d(ch, ch // 2, 3, padding=1), nn.ReLU(), nn.Conv2d(ch // 2, 1, 1))
                                    for _ in range(n_levels)])

    def forward(self, x):
        f = self.stem(x * 2 - 1); out = [self.heads[0](f)]
        for d, h in zip(self.down, self.heads[1:]):
            f = d(f); out.append(h(f))
        return [o * 4 for o in out]          # latents live on an integer grid, so give them some range


def gather_context_batch(y):
    """y: (B,1,h,w) -> (B*h*w, len(CONTEXT))"""
    B, _, h, w = y.shape
    yp = F.pad(y, (3, 3, 3, 3))
    cols = [yp[:, 0, 3 + dy:3 + dy + h, 3 + dx:3 + dx + w].reshape(-1) for dy, dx in CONTEXT]
    return torch.stack(cols, 1)


class SharedCodec(nn.Module):
    def __init__(self, n_levels=7, preset="large", arm_width=24, enc_ch=64):
        super().__init__()
        self.L, self.preset = n_levels, preset
        self.encoder = Encoder(n_levels, enc_ch)
        self.arm = ARM(arm_width)
        self.syn = Synthesis(n_levels, **PRESETS[preset])

    def layers(self):
        return self.arm.layers() + self.syn.layers()

    @staticmethod
    def quantise(y, mode, T):
        if mode == "noise": return y + (torch.rand_like(y) - 0.5)
        if mode == "soft": return soft_round(soft_round(y, T) + (torch.rand_like(y) - 0.5), T)
        if mode == "ste": return y + (torch.round(y) - y).detach()
        return torch.round(y)

    def synth(self, yq, H, W):
        ups = [F.interpolate(y, size=(H, W), mode="bicubic", align_corners=False) if y.shape[-1] != W else y for y in yq]
        return self.syn(torch.cat(ups, 1))

    def forward(self, x, mode="noise", T=0.3):
        B, _, H, W = x.shape
        ys = [self.quantise(y.clamp(-1023, 1023), mode, T) for y in self.encoder(x)]
        bits = 0.0
        for y in ys:
            mu, sc = self.arm(gather_context_batch(y))
            bits = bits + laplace_bits(y.reshape(-1), mu, sc).sum()
        return self.synth(ys, H, W).clamp(0, 1), bits

    def to_codec(self, x):
        """A per-image Codec that shares this decoder, latents initialised by the encoder."""
        H, W = x.shape[-2:]
        c = Codec(H, W, self.L, self.preset, self.arm.l1.cout).to(x.device)
        c.arm, c.syn = copy.deepcopy(self.arm), copy.deepcopy(self.syn)
        with torch.no_grad():
            for p, y in zip(c.latents, self.encoder(x)):
                p.copy_(y.clamp(-1023, 1023))
        return c
