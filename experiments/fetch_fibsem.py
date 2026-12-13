"""Fetch real FIB-SEM crops from OpenOrganelle (Janelia CellMap/COSEM) for test_fibsem.py.

Reads single x-y slices out of the public N5 volumes on S3 with plain numpy (gzip-compressed
64^3 uint16 blocks), so no zarr/n5 library is needed. Downloads go through `curl` (the
python.org macOS build has no CA bundle by default; curl uses the system one).

The x-y plane is the milled block face, so FIB curtains (if any) run along y = vertical,
the same orientation the curtaining scorer looks for.

    .venv/bin/python fetch_fibsem.py            # writes outputs/fibsem/*.tif + crops.json

Source dataset: jrc_hela-2 (HeLa cell, Janelia eFIB-SEM), https://openorganelle.janelia.org
Heinrich et al. 2021, Nature 599:141-146, https://doi.org/10.1038/s41586-021-03977-3
"""

import argparse
import gzip
import json
import os
import struct
import subprocess
import tempfile

import numpy as np
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
BUCKET = "https://janelia-cosem-datasets.s3.amazonaws.com"
DATASET = "jrc_hela-2"
VOLUME = f"{BUCKET}/{DATASET}/{DATASET}.n5/em/fibsem-uint16"

# The two crops used in test_fibsem.py. Level s1 = 8 nm/px in x and y; z=1592 at s1 is the
# middle of the volume. Crop A: cytoplasm with resin below; crop B: across the nucleus.
CROPS = {
    "hela_A_cyto":    dict(level="s1", z=1592, x0=400,  x1=1168, y0=0, y1=768),
    "hela_B_nucleus": dict(level="s1", z=1592, x0=2240, x1=3008, y0=0, y1=768),
}


def _curl(url, out=None):
    cmd = ["curl", "-sSf", "-m", "120", url] + (["-o", out] if out else [])
    return subprocess.run(cmd, check=True, capture_output=True).stdout


def read_n5_block(raw):
    """Decode one N5 block (default mode, gzip) into a (z, y, x) uint16 array."""
    mode, ndim = struct.unpack(">HH", raw[:4])
    if mode != 0:
        raise ValueError(f"unsupported N5 block mode {mode}")
    dims = struct.unpack(f">{ndim}I", raw[4:4 + 4 * ndim])          # stored x, y, z
    data = gzip.decompress(raw[4 + 4 * ndim:])
    return np.frombuffer(data, ">u2").reshape(dims[::-1]).astype(np.uint16)


def fetch_xy_slice(level, z, x0, x1, y0, y1, cache_dir, volume=VOLUME):
    """Crop [y0:y1, x0:x1] of x-y slice `z` at scale `level`, fetching only needed blocks."""
    attrs = json.loads(_curl(f"{volume}/{level}/attributes.json"))
    if attrs["dataType"] != "uint16" or attrs["compression"]["type"] != "gzip":
        raise ValueError(f"unexpected N5 attributes: {attrs}")
    bx, by, bz = attrs["blockSize"]
    X, Y, Z = attrs["dimensions"]
    x1, y1 = min(x1, X), min(y1, Y)
    if not (0 <= z < Z):
        raise ValueError(f"z={z} outside 0..{Z - 1}")
    img = np.zeros((y1 - y0, x1 - x0), np.uint16)
    zb, zo = divmod(z, bz)
    for gy in range(y0 // by, (y1 - 1) // by + 1):
        for gx in range(x0 // bx, (x1 - 1) // bx + 1):
            path = os.path.join(cache_dir, f"{level}_{gx}_{gy}_{zb}")
            if not os.path.exists(path):
                _curl(f"{volume}/{level}/{gx}/{gy}/{zb}", out=path)
            with open(path, "rb") as fh:
                sl = read_n5_block(fh.read())[zo]
            ys, xs = gy * by, gx * bx
            ya, yb = max(y0, ys), min(y1, ys + sl.shape[0])
            xa, xb = max(x0, xs), min(x1, xs + sl.shape[1])
            img[ya - y0:yb - y0, xa - x0:xb - x0] = sl[ya - ys:yb - ys, xa - xs:xb - xs]
    return img, attrs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(HERE, "outputs", "fibsem"))
    ap.add_argument("--cache", default=None,
                    help="keep downloaded blocks here (default: temp dir, deleted after; ~140 MB)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        cache = args.cache or tmp
        os.makedirs(cache, exist_ok=True)
        meta = {"dataset": DATASET, "volume_url": VOLUME,
                "citation": "Heinrich et al. 2021, Nature 599:141-146, "
                            "doi:10.1038/s41586-021-03977-3",
                "portal": "https://openorganelle.janelia.org", "crops": {}}
        for name, c in CROPS.items():
            img, attrs = fetch_xy_slice(cache_dir=cache, **c)
            tifffile.imwrite(os.path.join(args.out, f"{name}.tif"), img)
            meta["crops"][name] = {**c, "shape_yx": list(img.shape),
                                   "pixel_size_nm_xyz": attrs["pixelResolution"]["dimensions"]}
            print(f"{name}: {img.shape} uint16, range {img.min()}..{img.max()}")
    with open(os.path.join(args.out, "crops.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
