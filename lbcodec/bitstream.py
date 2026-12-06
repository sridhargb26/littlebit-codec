"""The .lbc file: header + network weights (LittleBit or 8-bit) + range-coded latents.

Encoder and decoder compute the probability model in exactly the same way (CPU, float64,
same batches = one 'wavefront' of the latent grid at a time), so decoding is bit-exact.
"""
import struct, zlib
import numpy as np
import torch
import torch.nn as nn
import constriction
from .model import Codec, CONTEXT, quant_mu
from .littlebit import LBMatrix, Q8Matrix

MAGIC = b"LBC1"
LMAX = 1023
PRESET_ID = {"small": 0, "large": 1}
ID_PRESET = {v: k for k, v in PRESET_ID.items()}
_FAMILY = constriction.stream.model.QuantizedLaplace(-LMAX, LMAX)


class _Frozen(nn.Module):
    def __init__(self, W):
        super().__init__(); self.frozen = W

    def weight(self):
        return self.frozen


def _waves(h, w):
    I, J = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    T = (3 * I + J).ravel()
    order = np.argsort(T, kind="stable")
    bounds = np.searchsorted(T[order], np.arange(T.max() + 2))
    return I.ravel()[order], J.ravel()[order], bounds


def _arm_params(model, yp, I, J):
    """Laplace (mu, scale) for positions (I, J) of a padded grid yp (pad = 3)."""
    ctx = torch.stack([yp[I + 3 + dy, J + 3 + dx] for dy, dx in CONTEXT], 1)
    with torch.no_grad():
        mu, sc = model.arm(ctx)
    mu = quant_mu(mu.double())
    sc = torch.exp2(torch.round(torch.log2(sc.double()) * 16) / 16)
    return mu.numpy(), sc.numpy()


def _cpu64(model):
    model = model.cpu().double()
    for l in model.layers():
        # frozen weights are plain tensors (not registered buffers), so .cpu() above does not move them
        l.mat.frozen = l.mat.frozen.detach().cpu().double(); l.bias_frozen = l.bias_frozen.detach().cpu().double()
    return model


def pack_layers(model) -> bytes:
    """The network part: per layer [kind][rank] weights + bias. Also used as the shared decoder file (.lbd)."""
    out = bytearray()
    for l in model.layers():
        if isinstance(l.mat, LBMatrix):
            out += struct.pack("<BH", 0, l.mat.r)
        else:
            out += struct.pack("<B", 1)
        out += l.pack()
    return bytes(out)


def load_layers(model, buf, pos=0):
    for l in model.layers():
        mdim, ndim = l.cout, l.cin * l.k * l.k
        lk = buf[pos]; pos += 1
        if lk == 0:
            r = struct.unpack("<H", buf[pos:pos + 2])[0]; pos += 2
            Wm, nb = LBMatrix.unpack(buf[pos:], mdim, ndim, r)
        else:
            Wm, nb = Q8Matrix.unpack(buf[pos:], mdim, ndim)
        pos += nb
        l.mat = _Frozen(Wm)
        l.bias_frozen = torch.from_numpy(np.frombuffer(buf[pos:pos + 2 * mdim], np.float16).astype(np.float32)); pos += 2 * mdim
    return pos


def decoder_id(dec_bytes):
    return zlib.crc32(dec_bytes) & 0xFFFFFFFF


def encode(model: Codec, kind: str = "lb", shared_decoder: bytes = None) -> bytes:
    """model: Codec whose layers were converted (LittleBit or 8-bit).
    shared_decoder: if given, the network is NOT stored in the file, only its ID (dataset-trained mode)."""
    for l in model.layers():
        l.freeze_from_disk()
    out = bytearray(MAGIC)
    mode = 3 if shared_decoder is not None else 2
    out += struct.pack("<HHBBBB", model.H, model.W, model.L, PRESET_ID[model.preset], model.arm.l1.cout, mode)
    if shared_decoder is not None:
        assert pack_layers(model) == shared_decoder, "model weights differ from the shared decoder"
        out += struct.pack("<I", decoder_id(shared_decoder))
    else:
        out += pack_layers(model)
    m = _cpu64(model)
    enc = constriction.stream.queue.RangeEncoder()
    for y in m.latents:
        yq = torch.round(y.detach()).clamp(-LMAX, LMAX)[0, 0]
        h, w = yq.shape
        yp = torch.nn.functional.pad(yq, (3, 3, 3, 3))
        I, J, b = _waves(h, w)
        for t in range(len(b) - 1):
            i, j = I[b[t]:b[t + 1]], J[b[t]:b[t + 1]]
            if len(i) == 0: continue
            mu, sc = _arm_params(m, yp, torch.from_numpy(i), torch.from_numpy(j))
            enc.encode(yq[i, j].numpy().astype(np.int32), _FAMILY, mu, sc)
    data = enc.get_compressed()
    out += struct.pack("<I", len(data)) + data.tobytes()
    return bytes(out)


def decode(buf: bytes, shared_decoder: bytes = None) -> np.ndarray:
    assert buf[:4] == MAGIC
    H, W, L, pid, armw, k = struct.unpack("<HHBBBB", buf[4:12]); pos = 12
    model = Codec(H, W, L, ID_PRESET[pid], armw)
    if k == 3:
        did = struct.unpack("<I", buf[pos:pos + 4])[0]; pos += 4
        assert shared_decoder is not None and decoder_id(shared_decoder) == did, "this file needs its shared decoder (.lbd)"
        load_layers(model, shared_decoder, 0)
    else:
        pos = load_layers(model, buf, pos)
    n = struct.unpack("<I", buf[pos:pos + 4])[0]; pos += 4
    dec = constriction.stream.queue.RangeDecoder(np.frombuffer(buf[pos:pos + 4 * n], np.uint32))
    m = _cpu64(model)
    lat = []
    for y in m.latents:
        h, w = y.shape[-2:]
        yp = torch.zeros(h + 6, w + 6, dtype=torch.float64)
        I, J, b = _waves(h, w)
        for t in range(len(b) - 1):
            i, j = I[b[t]:b[t + 1]], J[b[t]:b[t + 1]]
            if len(i) == 0: continue
            ti, tj = torch.from_numpy(i), torch.from_numpy(j)
            mu, sc = _arm_params(m, yp, ti, tj)
            yp[ti + 3, tj + 3] = torch.from_numpy(dec.decode(_FAMILY, mu, sc).astype(np.float64))
        lat.append(yp[3:-3, 3:-3][None, None])
    with torch.no_grad():
        img = m.synth(lat).clamp(0, 1)[0].permute(1, 2, 0).numpy()
    return np.round(img * 255).astype(np.uint8)
