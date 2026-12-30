"""Remove chroma from the verified fusion cache, keeping geometry unchanged."""
from pathlib import Path
import json
import os
import numpy as np
from restored_inputs import BASE, digest, record


def convert(rgb):
    if rgb.dtype != np.uint8 or rgb.shape[-1] != 3:
        raise ValueError("Expected uint8 RGB")
    # Integer coefficients and rounding for 8-bit OpenCV RGB2GRAY.
    y = rgb.astype(np.int32) @ np.array([9798, 19235, 3735], np.int32)
    return ((y + 16384) >> 15).astype(np.uint8)


def grey_cache(rgb):
    import fcntl
    root = BASE / "grey-fusion"
    root.mkdir(exist_ok=True)
    cache = root / "luminance.npy"
    meta = root / "manifest.json"
    spec = dict(source=json.loads((BASE / "cache.json").read_text())["sha256"],
                conversion=digest(Path(__file__)))
    with (root / "generate.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not meta.exists():
            tmp = root / "luminance.tmp.npy"
            arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=rgb.shape[:3])
            for i in range(0, len(rgb), 16):
                arr[i:i+16] = convert(rgb[i:i+16])
            arr.flush()
            del arr
            os.replace(tmp, cache)
            record(meta, dict(**spec, sha256=digest(cache)))
        actual = json.loads(meta.read_text())
    if actual != dict(**spec, sha256=digest(cache)):
        raise ValueError("Unexpected greyscale cache")
    a = np.load(cache, mmap_mode="c")
    if a.shape != rgb.shape[:3] or a.dtype != np.uint8:
        raise ValueError("Invalid cache")
    return GreyImages(a), actual


class GreyImages:
    def __init__(self, luminance):
        self.data = luminance

    def __getitem__(self, position):
        return np.repeat(self.data[position, :, :, None], 3, axis=2)

