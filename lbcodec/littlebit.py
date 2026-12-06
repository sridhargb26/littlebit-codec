"""LittleBit layers, written from scratch for image coding.

A weight matrix W (out x in) is stored as

    W ~= diag(h) . sign(U) . diag(l) . sign(V) . diag(g)

  sign(U): out x r  (+1/-1)    sign(V): r x in  (+1/-1)
  h: out, l: r, g: in          (scales, stored as float16)

Bits on disk = r*(out + in) + 16*(out + r + in) [+ 16*out for a bias].
Convolutions use the same matrix with in = in_channels * k * k.

Training follows the LittleBit recipe: start from a trained dense weight, initialise the
factors with SVD (+ optional ITQ rotation so the signs lose less), then keep training with
SmoothSign: the forward pass uses the true sign, the backward pass a smooth tanh slope.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SmoothSign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, k):
        ctx.save_for_backward(x)
        ctx.k = k
        return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        t = torch.tanh(ctx.k * x)
        return g * ctx.k * (1 - t * t), None


def smooth_sign(x, k=10.0):
    return SmoothSign.apply(x, k)


def lb_bits(m, n, r, bias=True, scale_bits=16):
    return r * (m + n) + scale_bits * (m + n + r) + (16 * m if bias else 0)


def rank_for_bits(m, n, bits_per_weight, bias=True):
    """Largest rank r whose storage is <= bits_per_weight * m * n."""
    budget = bits_per_weight * m * n - 16 * (m + n) - (16 * m if bias else 0)
    return max(1, int(budget // (m + n + 16)))


def _itq(X, iters=50):
    """Rotation R that makes sign(X @ R) lose as little as possible (LittleBit-2's Joint-ITQ idea)."""
    d = X.shape[1]
    R = torch.linalg.qr(torch.randn(d, d, dtype=X.dtype))[0]
    for _ in range(iters):
        B = torch.sign(X @ R)
        Uu, _, Vt = torch.linalg.svd(B.T @ X)
        R = (Uu @ Vt).T
    return R


def _rank1_abs(X):
    u, s, vt = torch.linalg.svd(X.abs(), full_matrices=False)
    return (u[:, 0].abs() * s[0].sqrt()), (vt[0].abs() * s[0].sqrt())


class LBMatrix(nn.Module):
    """The factorised matrix itself (shared by the linear and conv wrappers)."""

    def __init__(self, W, r, use_itq=True, sign_k=10.0):
        super().__init__()
        m, n = W.shape
        r = int(r)                                         # r may exceed min(m, n)
        W = W.detach().double()
        Us, S, Vh = torch.linalg.svd(W, full_matrices=False)
        k = min(r, len(S))
        U = Us[:, :k] * S[:k].sqrt()
        V = (S[:k].sqrt()[:, None] * Vh[:k])
        if r > k:                                          # extra columns start from small noise
            U = torch.cat([U, 1e-3 * torch.randn(m, r - k, dtype=U.dtype)], 1)
            V = torch.cat([V, 1e-3 * torch.randn(r - k, n, dtype=V.dtype)], 0)
        if use_itq and r > 1:
            R = _itq(torch.cat([U, V.T], 0))
            U, V = U @ R, R.T @ V
        h, l1 = _rank1_abs(U)
        l2, g = _rank1_abs(V)
        self.U = nn.Parameter(U.float())
        self.V = nn.Parameter(V.float())
        self.h = nn.Parameter(h.float())
        self.l = nn.Parameter((l1 * l2).float())
        self.g = nn.Parameter(g.float())
        self.m, self.n, self.r = m, n, r
        # SmoothSign slope, scaled to each factor's typical size so sign flips stay learnable
        self.ku = float(sign_k / 4 / (U.abs().mean() + 1e-8)); self.kv = float(sign_k / 4 / (V.abs().mean() + 1e-8))
        self.frozen = None                                 # set by freeze(): exact on-disk weight
        self.soft_k = None                                 # if set: forward uses tanh(soft_k * x/|x|mean) (annealed binarisation)

    def weight(self):
        if self.frozen is not None:
            return self.frozen
        if self.soft_k is not None:
            Us = torch.tanh(self.soft_k * self.U / (self.U.detach().abs().mean() + 1e-8))
            Vs = torch.tanh(self.soft_k * self.V / (self.V.detach().abs().mean() + 1e-8))
        else:
            Us, Vs = smooth_sign(self.U, self.ku), smooth_sign(self.V, self.kv)
        return (self.h[:, None] * (Us * self.l[None, :])) @ (Vs * self.g[None, :])

    def bits(self, bias=True):
        return lb_bits(self.m, self.n, self.r, bias)

    # ---- serialisation: exactly what goes into the file
    def pack(self):
        su = (self.U.detach() >= 0).cpu().numpy().astype(np.uint8)
        sv = (self.V.detach() >= 0).cpu().numpy().astype(np.uint8)
        scales = torch.cat([self.h, self.l, self.g]).detach().cpu().numpy().astype(np.float16)
        return np.packbits(su).tobytes() + np.packbits(sv).tobytes() + scales.tobytes()

    @staticmethod
    def unpack(buf, m, n, r):
        nu, nv = (m * r + 7) // 8, (r * n + 7) // 8
        su = np.unpackbits(np.frombuffer(buf[:nu], np.uint8))[: m * r].reshape(m, r).astype(np.float32) * 2 - 1
        sv = np.unpackbits(np.frombuffer(buf[nu:nu + nv], np.uint8))[: r * n].reshape(r, n).astype(np.float32) * 2 - 1
        sc = np.frombuffer(buf[nu + nv:nu + nv + 2 * (m + r + n)], np.float16).astype(np.float32)
        h, l, g = sc[:m], sc[m:m + r], sc[m + r:]
        W = (h[:, None] * (su * l[None, :])) @ (sv * g[None, :])
        return torch.from_numpy(W.astype(np.float32)), nu + nv + 2 * (m + r + n)

    def freeze_from_disk(self):
        """Make the layer compute exactly what the decoder will (signs + float16 scales)."""
        W, _ = LBMatrix.unpack(self.pack(), self.m, self.n, self.r)
        self.frozen = W.to(self.U.device)


class Q8Matrix(nn.Module):
    """Baseline: dense weights stored at 8 bits (per-row scale), i.e. what a normal overfitted codec does."""

    def __init__(self, W):
        super().__init__()
        self.W = nn.Parameter(W.detach().clone().float())
        self.m, self.n = W.shape
        self.frozen = None

    def _q(self, W):
        s = W.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
        return (W / s).round().clamp(-127, 127) * s, s

    def weight(self):
        if self.frozen is not None:
            return self.frozen
        Wq, _ = self._q(self.W)
        return self.W + (Wq - self.W).detach()               # straight-through 8-bit rounding

    def bits(self, bias=True):
        return 8 * self.m * self.n + 16 * self.m + (16 * self.m if bias else 0)

    def pack(self):
        Wq, s = self._q(self.W.detach())
        q = (Wq / s).round().cpu().numpy().astype(np.int8)
        return s.squeeze(1).cpu().numpy().astype(np.float16).tobytes() + q.tobytes()

    @staticmethod
    def unpack(buf, m, n):
        s = np.frombuffer(buf[:2 * m], np.float16).astype(np.float32)
        q = np.frombuffer(buf[2 * m:2 * m + m * n], np.int8).reshape(m, n).astype(np.float32)
        return torch.from_numpy(q * s[:, None]), 2 * m + m * n

    def freeze_from_disk(self):
        W, _ = Q8Matrix.unpack(self.pack(), self.m, self.n)
        self.frozen = W.to(self.W.device)


class Layer(nn.Module):
    """A 1x1 / kxk convolution whose weight is dense (float), LittleBit, or 8-bit."""

    def __init__(self, cin, cout, k=1):
        super().__init__()
        self.cin, self.cout, self.k = cin, cout, k
        w = torch.empty(cout, cin * k * k)
        nn.init.kaiming_uniform_(w, a=math.sqrt(5))
        self.dense = nn.Parameter(w)
        self.bias = nn.Parameter(torch.zeros(cout))
        self.mat = None            # LBMatrix or Q8Matrix after conversion
        self.bias_frozen = None

    def to_littlebit(self, bits_per_weight=None, rank=None, use_itq=True):
        m, n = self.cout, self.cin * self.k * self.k
        r = rank or rank_for_bits(m, n, bits_per_weight)
        self.mat = LBMatrix(self.dense.data.cpu(), r, use_itq).to(self.dense.device)
        self.dense.requires_grad_(False)

    def to_q8(self):
        self.mat = Q8Matrix(self.dense.data).to(self.dense.device)
        self.dense.requires_grad_(False)

    def weight(self):
        W = self.dense if self.mat is None else self.mat.weight()
        return W.view(self.cout, self.cin, self.k, self.k)

    def forward(self, x):
        b = self.bias if self.bias_frozen is None else self.bias_frozen
        return F.conv2d(x, self.weight(), b, padding=self.k // 2)

    def bits(self):
        if self.mat is None:
            return 32 * (self.cout * self.cin * self.k * self.k + self.cout)
        return self.mat.bits(bias=True)

    def pack(self):
        return self.mat.pack() + self.bias.detach().cpu().numpy().astype(np.float16).tobytes()

    def freeze_from_disk(self):
        self.mat.freeze_from_disk()
        self.bias_frozen = torch.from_numpy(self.bias.detach().cpu().numpy().astype(np.float16).astype(np.float32)).to(self.bias.device)
