"""Overfitted image codec (Cool-chic style) whose networks use LittleBit layers.

The image is represented by
  * a pyramid of L latent grids (H, H/2, H/4, ...), one channel each, integers in the file;
  * an auto-regressive probability model (ARM): for every latent it predicts a Laplace
    distribution (mean, scale) from already-decoded neighbours -> range coding;
  * a synthesis network: upsampled latents -> RGB.
ARM and synthesis weights are part of the file, so their size counts. That is where LittleBit
pays: it lets a bigger, sharper synthesis network fit in the same bit budget.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .littlebit import Layer

# causal neighbourhood. Each offset (dy, dx) satisfies 3*dy + dx < 0, so a decoder can
# process the grid in "wavefronts" t = 3*i + j and every needed neighbour is already known.
CONTEXT = [(0, -1), (0, -2), (0, -3), (-1, -2), (-1, -1), (-1, 0), (-1, 1), (-1, 2),
           (-2, -1), (-2, 0), (-2, 1), (-3, 0)]


def gather_context(y):
    """y: (1,1,h,w) -> (h*w, len(CONTEXT)) neighbour values (zeros outside the grid)."""
    h, w = y.shape[-2:]
    p = 3
    yp = F.pad(y, (p, p, p, p))
    cols = [yp[..., p + dy:p + dy + h, p + dx:p + dx + w].reshape(-1) for dy, dx in CONTEXT]
    return torch.stack(cols, 1)


def laplace_bits(x, mu, scale):
    """-log2 P(x) for integer-valued x under a Laplace(mu, scale) quantised to unit bins."""
    def cdf(v):
        z = (v - mu) / scale
        return 0.5 - 0.5 * torch.sign(z) * torch.expm1(-z.abs())
    p = (cdf(x + 0.5) - cdf(x - 0.5)).clamp_min(1e-9)
    return -torch.log2(p)


def soft_round(x, T):
    """Differentiable rounding; T -> 0 approaches round(x)."""
    f = torch.floor(x)
    r = x - f - 0.5
    return f + 0.5 + 0.5 * torch.tanh(r / T) / math.tanh(1 / (2 * T))


class ARM(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        c = len(CONTEXT)
        self.l1, self.l2, self.l3 = Layer(c, width), Layer(width, width), Layer(width, 2)

    def layers(self):
        return [self.l1, self.l2, self.l3]

    def forward(self, ctx):                     # ctx: (N, C) -> mu, scale  (as 1x1 convs on N "pixels")
        x = ctx.t()[None, :, :, None]
        x = F.relu(self.l1(x)); x = F.relu(self.l2(x)) + x; x = self.l3(x)
        mu, ls = x[0, 0, :, 0], x[0, 1, :, 0]
        return mu, quant_scale(torch.exp(ls.clamp(-4.6, 5.0)))


def quant_mu(mu):          # coarse grids make encoder and decoder agree bit-exactly
    return torch.round(mu * 32) / 32


def quant_scale(s):
    s = s.clamp(0.02, 150.0)
    return s


class Synthesis(nn.Module):
    """1x1 mixing -> k x k convolutions (residual) -> RGB. 'size' picks the network width."""

    def __init__(self, n_lat, width=40, n_conv=2, conv_width=None):
        super().__init__()
        cw = conv_width or 3
        self.inp = Layer(n_lat, width)
        self.mid = Layer(width, width)
        self.to_c = Layer(width, cw)
        self.convs = nn.ModuleList([Layer(cw, cw, 3) for _ in range(n_conv)])
        self.out = Layer(cw, 3) if cw != 3 else None

    def layers(self):
        return [self.inp, self.mid, self.to_c] + list(self.convs) + ([self.out] if self.out else [])

    def forward(self, z):
        x = F.relu(self.inp(z)); x = F.relu(self.mid(x)) + x; x = self.to_c(x)
        for c in self.convs:
            x = x + c(F.relu(x))
        if self.out is not None:
            x = self.out(x)
        return x


PRESETS = {
    # small = classic overfitted-codec size (a few thousand weights)
    "small": dict(width=40, n_conv=2, conv_width=None),
    # large = LittleBit territory: wide 3x3 convolutions (~45k weights) that only fit in the
    # file because LittleBit stores them at <1 bit per weight
    "large": dict(width=48, n_conv=2, conv_width=48),
}


class Codec(nn.Module):
    def __init__(self, H, W, n_levels=7, preset="small", arm_width=24):
        super().__init__()
        self.H, self.W, self.L, self.preset = H, W, n_levels, preset
        self.latents = nn.ParameterList([
            nn.Parameter(torch.zeros(1, 1, math.ceil(H / 2 ** l), math.ceil(W / 2 ** l))) for l in range(n_levels)])
        self.arm = ARM(arm_width)
        self.syn = Synthesis(n_levels, **PRESETS[preset])

    def layers(self):
        return self.arm.layers() + self.syn.layers()

    def quantised_latents(self, mode, T=0.3):
        out = []
        for y in self.latents:
            if mode == "soft":
                # Cool-chic style: soft rounding + noise, temperature T annealed towards hard rounding
                out.append(soft_round(soft_round(y, T) + (torch.rand_like(y) - 0.5), T))
            elif mode == "noise":
                out.append(y + (torch.rand_like(y) - 0.5))
            elif mode == "ste":
                out.append(y + (torch.round(y) - y).detach())
            else:
                out.append(torch.round(y))
        return out

    def synth(self, yq):
        ups = [F.interpolate(y, size=(self.H, self.W), mode="bicubic", align_corners=False) if y.shape[-1] != self.W
               else y for y in yq]
        return self.syn(torch.cat(ups, 1))

    def rate_bits(self, yq):
        total = 0.0
        for y in yq:
            mu, sc = self.arm(gather_context(y))
            total = total + laplace_bits(y.reshape(-1), mu, sc).sum()
        return total

    def network_bits(self):
        return sum(l.bits() for l in self.layers())

    def forward(self, mode, T=0.3):
        yq = self.quantised_latents(mode, T)
        return self.synth(yq).clamp(0, 1), self.rate_bits(yq)
