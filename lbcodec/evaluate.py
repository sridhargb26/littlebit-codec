"""Shared evaluation helpers: reference codecs and Bjontegaard delta-rate."""
import io
import numpy as np
from PIL import Image


def psnr(a, b):
    return 10 * np.log10(255 ** 2 / np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def reference_codecs(img, qualities=(5, 10, 15, 20, 30, 40, 50, 60, 75, 85)):
    out = {"jpeg": [], "webp": [], "avif": []}
    for q in qualities:
        for key, fmt, kw in [("jpeg", "JPEG", {"optimize": True}), ("webp", "WEBP", {"method": 6}), ("avif", "AVIF", {"speed": 4})]:
            try:
                b = io.BytesIO(); Image.fromarray(img).save(b, fmt, quality=q, **kw); n = len(b.getvalue()); b.seek(0)
                out[key].append((n, psnr(np.array(Image.open(b).convert("RGB")), img)))
            except Exception:
                pass
    return out


def bd_rate(ref, test):
    """Average file-size change (%) of `test` vs `ref` at equal PSNR. Negative = test is smaller.
    Points: list of (bytes, psnr). Needs >= 4 points each with overlapping quality."""
    if len(ref) < 4 or len(test) < 4:
        return None
    r1, p1 = np.log([b for b, _ in ref]), np.array([p for _, p in ref])
    r2, p2 = np.log([b for b, _ in test]), np.array([p for _, p in test])
    lo, hi = max(p1.min(), p2.min()), min(p1.max(), p2.max())
    if hi <= lo:
        return None
    i1, i2 = np.polyint(np.polyfit(p1, r1, 3)), np.polyint(np.polyfit(p2, r2, 3))
    a1 = (np.polyval(i1, hi) - np.polyval(i1, lo)) / (hi - lo)
    a2 = (np.polyval(i2, hi) - np.polyval(i2, lo)) / (hi - lo)
    return (np.exp(a2 - a1) - 1) * 100
