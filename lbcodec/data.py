"""Training / test images: automatic download (no manual upload needed) + random-crop loader."""
import glob, os, random, urllib.request, zipfile
import numpy as np
import torch
from PIL import Image

DIV2K = {
    "train": "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",   # 800 images, ~3.5 GB
    "valid": "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",   # 100 images, ~0.45 GB
}
KODAK = "http://r0k.us/graphics/kodak/kodak/kodim{:02d}.png"


def _download(url, path):
    if not os.path.exists(path):
        print("downloading", url, flush=True)
        urllib.request.urlretrieve(url, path)


def get_div2k(root="data", split="train"):
    """Returns the folder of DIV2K PNGs, downloading and unzipping once."""
    os.makedirs(root, exist_ok=True)
    folder = os.path.join(root, f"DIV2K_{split}_HR")
    if not glob.glob(os.path.join(folder, "*.png")):
        z = os.path.join(root, f"DIV2K_{split}_HR.zip")
        _download(DIV2K[split], z)
        zipfile.ZipFile(z).extractall(root)
        os.remove(z)
    return folder


def get_kodak(root="data"):
    folder = os.path.join(root, "kodak"); os.makedirs(folder, exist_ok=True)
    for i in range(1, 25):
        _download(KODAK.format(i), os.path.join(folder, f"kodim{i:02d}.png"))
    return folder


def list_images(folder):
    return sorted(f for f in glob.glob(os.path.join(folder, "**", "*"), recursive=True)
                  if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))


class RandomCrops(torch.utils.data.IterableDataset):
    """Endless random crops (with flips) from a folder of images."""

    def __init__(self, folder, crop=256):
        self.files, self.crop = list_images(folder), crop
        assert self.files, f"no images found in {folder}"

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(None if info is None else info.id * 1000 + random.randint(0, 10 ** 6))
        while True:
            im = Image.open(rng.choice(self.files)).convert("RGB")
            w, h = im.size
            if min(w, h) < self.crop:
                s = self.crop / min(w, h); im = im.resize((max(self.crop, int(w * s + 1)), max(self.crop, int(h * s + 1))), Image.BICUBIC)
                w, h = im.size
            x0, y0 = rng.randint(0, w - self.crop), rng.randint(0, h - self.crop)
            a = np.asarray(im.crop((x0, y0, x0 + self.crop, y0 + self.crop)), dtype=np.uint8)
            if rng.random() < 0.5: a = a[:, ::-1]
            yield torch.from_numpy(a.copy()).permute(2, 0, 1).float() / 255
