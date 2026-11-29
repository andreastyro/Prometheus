"""Datasets and image output for the examples.

    import prometheus as p
    x_train, y_train, x_test, y_test = p.datasets.mnist()     # uint8 [N, 28, 28], labels [N]
    p.datasets.save_image_grid(images, "digits.png")           # floats in [0, 1], [N, H, W] or [N, 1, H, W]

MNIST is downloaded once (about 11 MB) into `root` and read from there after.
No dependency beyond numpy: the files are parsed directly (the IDX format is a
short header and raw bytes) and the PNG is written with zlib.
"""
import gzip
import os
import struct
import urllib.request
import zlib

import numpy as np

# the mirror torchvision uses; the original yann.lecun.com host is often down
MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = {
    "x_train": "train-images-idx3-ubyte.gz",
    "y_train": "train-labels-idx1-ubyte.gz",
    "x_test": "t10k-images-idx3-ubyte.gz",
    "y_test": "t10k-labels-idx1-ubyte.gz",
}


def _read_idx(path):
    """An IDX file: magic (2 zero bytes, a type byte, the number of dims), then
    each dim as a big-endian uint32, then the data as raw bytes."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    zero, dtype, nd = struct.unpack(">HBB", raw[:4])
    if zero != 0 or dtype != 0x08:
        raise ValueError("%s: not an unsigned-byte IDX file" % path)
    shape = struct.unpack(">" + "I" * nd, raw[4:4 + 4 * nd])
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * nd).reshape(shape)


def mnist(root="data/mnist"):
    """(x_train, y_train, x_test, y_test): 60,000 + 10,000 handwritten digits,
    images as uint8 [N, 28, 28] (0 = background), labels as uint8 [N]."""
    os.makedirs(root, exist_ok=True)
    out = []
    for key in ("x_train", "y_train", "x_test", "y_test"):
        path = os.path.join(root, MNIST_FILES[key])
        if not os.path.exists(path):
            print("downloading", MNIST_FILES[key])
            tmp = path + ".part"
            urllib.request.urlretrieve(MNIST_URL + MNIST_FILES[key], tmp)
            os.replace(tmp, path)
        out.append(_read_idx(path))
    return tuple(out)


def save_image_grid(images, path, nrow=None, pad=2):
    """Write images as one grayscale PNG grid.

    images  floats in [0, 1] (clipped), shaped [N, H, W] or [N, 1, H, W];
            a Prometheus tensor works too
    nrow    images per row (default: about square)
    """
    if hasattr(images, "numpy") and not isinstance(images, np.ndarray):
        images = np.array(images.numpy())
    a = np.asarray(images, dtype=np.float32)
    if a.ndim == 4:
        a = a[:, 0]
    n, h, w = a.shape
    nrow = nrow or int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / nrow))
    grid = np.zeros((rows * (h + pad) + pad, nrow * (w + pad) + pad), np.uint8)
    pix = (np.clip(a, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)
    for i in range(n):
        r, c = divmod(i, nrow)
        y, x = pad + r * (h + pad), pad + c * (w + pad)
        grid[y:y + h, x:x + w] = pix[i]
    _write_png(path, grid)
    return path


def _write_png(path, gray):
    """An 8-bit grayscale PNG: the signature, IHDR, one zlib IDAT, IEND."""
    height, width = gray.shape

    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    # each scanline starts with its filter type (0: none)
    raw = b"".join(b"\x00" + gray[y].tobytes() for y in range(height))
    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(raw, 9)) +
           chunk(b"IEND", b""))
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "wb") as f:
        f.write(png)
