"""Curtaining scorer on real FIB-SEM (OpenOrganelle jrc_hela-2) next to static noise.

Needs the crops from fetch_fibsem.py in outputs/fibsem/ (they are committed; re-fetch with
`.venv/bin/python fetch_fibsem.py`). Tests skip if they are missing.

    .venv/bin/python -m pytest test_fibsem.py -v
    .venv/bin/python test_fibsem.py               # + prints tables, writes plots / CSV

Curtain strength is defined in the scorer's own frequency band, so it means the same thing on
any image:

    band_ratio = (in-band energy of the injected stripes) / (in-band energy of the clean image)

"in-band" = the annulus R0_FRAC..R1_FRAC that the wedge ratio is normalised by. Scaling by the
image mean or std does not transfer across image types: only the part of an image's variance
that falls inside the band competes with the stripes. A smooth image (large blobs, below R0)
would make std-scaled stripes look far stronger than on textured FIB-SEM. White noise is
nearly all in band, so here the two scalings happen to agree roughly: at 0.29 x std (centred
patch) the stripes carry 1.1 % of the noise's band energy vs 1.7-1.9 % of FIB-SEM's.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest
import tifffile
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402
import test_synthetic as T  # noqa: E402  (module import only: avoids re-collecting its tests)

import matplotlib.pyplot as plt  # noqa: E402  (Agg backend + styling set by test_synthetic)
from matplotlib.patches import Rectangle  # noqa: E402

FIB_DIR = os.path.join(HERE, "outputs", "fibsem")
CROP_NAMES = {"hela_A_cyto": "FIB-SEM A: cytoplasm + resin",
              "hela_B_nucleus": "FIB-SEM B: nucleus"}
NOISE_NAME = "static noise (synthetic)"
BAND_RATIOS = [0.0, 0.005, 0.03, 0.15]
COLORS = ["#257de0", "#f47230", "#00b894"]  # reference palette slots 1-3, fixed order


def have_crops():
    return all(os.path.exists(os.path.join(FIB_DIR, f"{n}.tif")) for n in CROP_NAMES)


needs_crops = pytest.mark.skipif(not have_crops(),
                                 reason="run `python fetch_fibsem.py` to download the crops")


def load_images():
    imgs = {NOISE_NAME: T.base_image()}
    for key, label in CROP_NAMES.items():
        imgs[label] = tifffile.imread(os.path.join(FIB_DIR, f"{key}.tif")).astype(np.float64)
    return imgs


def band_energy(img):
    _, power = M.compute_fft(img)
    return float(power[M.annulus_mask(img.shape)].sum())


def add_curtains_band(img, band_ratio, seed):
    """Add T.curtain_field scaled so its in-band energy = band_ratio x the image's."""
    field = T.curtain_field(img.shape, seed)
    if band_ratio == 0:
        return img.copy()
    return img + np.sqrt(band_ratio * band_energy(img) / band_energy(field)) * field


def column_anisotropy(region):
    """Std of column means / std of row means after removing slow trends (63-px box).
    ~1 for isotropic texture; >1 means column-coherent (vertical) structure, as curtains give.
    Also returns the column-mean std expected from the same pixels shuffled (pure noise)."""
    r = np.asarray(region, np.float64)
    r = r - ndimage.uniform_filter(r, 63, mode="nearest")
    shuffled = np.random.default_rng(0).permutation(r.ravel()).reshape(r.shape)
    return r.mean(0).std() / r.mean(1).std(), r.mean(0).std() / shuffled.mean(0).std()


# Hand-picked regions (rows, cols) for the native-curtain check, from the crops' contents.
ANISO_REGIONS = {
    ("hela_A_cyto", "resin"):     (slice(600, 760), slice(8, 760)),
    ("hela_A_cyto", "cytoplasm"): (slice(40, 260), slice(0, 400)),
    ("hela_B_nucleus", "nucleus"): (slice(250, 550), slice(8, 760)),
}


def run_sweep(imgs):
    rows, examples = [], {}
    for name, img in imgs.items():
        y0, y1, x0, x1 = T.patch_bounds(img.shape)
        inside = np.zeros(img.shape, bool)
        inside[y0:y1, x0:x1] = True
        for seed in T.SEEDS:
            for r in BAND_RATIOS:
                res = M.analyze_image(add_curtains_band(img, r, seed))
                m, f = res["_curtain_mask"], res["_curtain_frac"]
                rows.append({"image": name, "seed": seed, "band_ratio": r,
                             **{k: res[k] for k in T.CURTAIN_SCORES},
                             "mask_px_in_patch_pct": 100 * m[inside].sum() / max(m.sum(), 1),
                             "patch_area_pct": 100 * inside.mean(),
                             "mean_frac_in_patch": float(f[inside].mean()),
                             "mean_frac_outside": float(f[~inside].mean())})
                if seed == T.SEEDS[0]:
                    examples[(name, r)] = res
    return pd.DataFrame(rows), examples


def run_anisotropy():
    rows = []
    for (key, region), (ys, xs) in ANISO_REGIONS.items():
        img = tifffile.imread(os.path.join(FIB_DIR, f"{key}.tif"))
        col_row, col_noise = column_anisotropy(img[ys, xs])
        rows.append({"image": CROP_NAMES[key], "region": region,
                     "col_over_row": col_row, "col_over_shuffled": col_noise})
    return pd.DataFrame(rows)


@needs_crops
def test_band_normalisation_hits_target():
    img = load_images()[CROP_NAMES["hela_A_cyto"]]
    field = T.curtain_field(img.shape, 0)
    for r in BAND_RATIOS[1:]:
        c = np.sqrt(r * band_energy(img) / band_energy(field))
        assert band_energy(c * field) / band_energy(img) == pytest.approx(r, rel=1e-9)


@needs_crops
def test_curtaining_increases_on_fibsem():
    df, _ = run_sweep(load_images())
    for (name, seed), g in df.groupby(["image", "seed"]):
        g = g.sort_values("band_ratio")
        for s in T.CURTAIN_SCORES:
            v = g[s].to_numpy()
            assert np.all(np.diff(v) > 0), f"{name} seed {seed}: {s} not increasing {v}"


def plot(df, examples, imgs):
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.7))
    xpos = np.arange(len(BAND_RATIOS))           # levels evenly spaced (they span 0..0.15)
    for ax, s in zip(axs, T.CURTAIN_SCORES):
        for c, name in zip(COLORS, imgs):
            g = df[df.image == name].groupby("band_ratio")[s]
            ax.fill_between(xpos, g.min().to_numpy(), g.max().to_numpy(), color=c,
                            alpha=0.18, lw=0)
            ax.plot(xpos, g.mean().to_numpy(), marker="o", color=c, label=name)
        ax.set_title(s)
        ax.set_xlabel("injected in-band energy ratio (levels, not to scale)")
        ax.set_xticks(xpos, [f"{r:g}" for r in BAND_RATIOS])
    axs[0].legend(fontsize=8)
    fig.suptitle("Curtaining scores vs injected curtain strength (in-band energy) — mean of "
                 f"{len(T.SEEDS)} stripe seeds, band = min–max", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIB_DIR, "fibsem_vs_noise_scores.png"), dpi=120)
    plt.close(fig)

    top = BAND_RATIOS[-1]
    fig, ax = plt.subplots(len(imgs), 4, figsize=(16, 4.2 * len(imgs)))
    for i, (name, img) in enumerate(imgs.items()):
        lo, hi = np.percentile(img, [1, 99])
        y0, y1, x0, x1 = T.patch_bounds(img.shape)
        for j, r in enumerate([0.0, top]):
            res = examples[(name, r)]
            ax[i, j].imshow(T._overlay_rgb(res["_image"], res["_curtain_mask"], lo, hi))
            ax[i, j].set_title(f"{name} · band ratio {r:g}\narea "
                               f"{res['curtain_area_pct']:.1f}% · wedge "
                               f"{res['wedge_energy_ratio']:.2f}%", fontsize=9)
            ax[i, 2 + j].imshow(res["_curtain_frac"], cmap="magma", vmin=0, vmax=0.6)
            ax[i, 2 + j].set_title(f"curtain fraction · band ratio {r:g} · mean "
                                   f"{res['mean_curtain_fraction']:.3f}", fontsize=9)
        for a in ax[i]:
            a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#00b894",
                                  lw=1.3, ls="--"))
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
    fig.suptitle("Curtain mask (red, >0.35) and curtain-fraction map (magma 0–0.6) · dashed = "
                 f"injected patch · seed {T.SEEDS[0]}", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIB_DIR, "fibsem_vs_noise_overlays.png"), dpi=80)
    plt.close(fig)

    # clean crops at a viewable size (the TIFFs are 16-bit)
    for key in CROP_NAMES:
        a = tifffile.imread(os.path.join(FIB_DIR, f"{key}.tif")).astype(float)
        lo, hi = np.percentile(a, [0.5, 99.5])
        plt.imsave(os.path.join(FIB_DIR, f"{key}.png"), np.clip((a - lo) / (hi - lo), 0, 1),
                   cmap="gray", vmin=0, vmax=1)


def write_outputs():
    imgs = load_images()
    df, examples = run_sweep(imgs)
    an = run_anisotropy()
    df.to_csv(os.path.join(FIB_DIR, "fibsem_vs_noise_scores.csv"), index=False)
    an.to_csv(os.path.join(FIB_DIR, "native_anisotropy.csv"), index=False)
    plot(df, examples, imgs)
    return df, an


@needs_crops
def test_write_fibsem_outputs():
    write_outputs()
    for f in ("fibsem_vs_noise_scores.png", "fibsem_vs_noise_overlays.png",
              "fibsem_vs_noise_scores.csv", "native_anisotropy.csv",
              "hela_A_cyto.png", "hela_B_nucleus.png"):
        assert os.path.getsize(os.path.join(FIB_DIR, f)) > 0


if __name__ == "__main__":
    if not have_crops():
        sys.exit("crops missing: run `python fetch_fibsem.py` first")
    pd.set_option("display.width", 200)
    df, an = write_outputs()
    cols = T.CURTAIN_SCORES + ["mask_px_in_patch_pct", "mean_frac_in_patch", "mean_frac_outside"]
    print(df.groupby(["image", "band_ratio"])[cols].mean().round(3).to_string(), "\n")
    print(an.round(2).to_string(index=False), "\n")
    for t in (test_band_normalisation_hits_target, test_curtaining_increases_on_fibsem):
        t()
        print("PASS", t.__name__)
    print(f"\nOutputs in {FIB_DIR}")
