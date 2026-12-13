"""Synthetic sanity tests for experiments/metrics.py.

Each metric is fed a clean image plus a controlled, known defect and must respond in the
expected direction. Run either way:

    .venv/bin/python -m pytest test_synthetic.py -v     # assertions
    .venv/bin/python test_synthetic.py                  # assertions + plots + scores.csv

Plots and scores.csv are written to experiments/outputs/ in both modes.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy import ndimage
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402

REPO = os.path.dirname(HERE)
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)

# Plot styling (reference palette from the dataviz skill: one series -> slot 1 blue).
INK, INK2, BLUE, BLUE_BAND, GRID = "#191919", "#666666", "#257de0", "#b6d5f8", "#e6e6e6"
plt.rcParams.update({
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.titlesize": 10, "axes.titlecolor": INK,
    "font.size": 9, "lines.linewidth": 2, "lines.markersize": 7,
})


# Base image: "static" - i.i.d. Gaussian white noise, same size as the FIB-SEM crops
# (fetch_fibsem.CROPS are 768 x 768). Stored as 8-bit like a camera frame, clipped to 1..255:
# no zero pixels, so the curtaining scorer's valid mask (img > 0) keeps the full frame, and
# intensities stay non-negative for the Michelson / staining contrast definitions.
NOISE_SHAPE = (768, 768)
NOISE_MEAN, NOISE_STD = 128.0, 32.0    # clipping at 1 / 255 is ~4 std out: negligible
NOISE_SEED = 2026                      # separate from the stripe SEEDS below


def noise_uint8():
    rng = np.random.default_rng(NOISE_SEED)
    img = rng.normal(NOISE_MEAN, NOISE_STD, NOISE_SHAPE)
    return np.clip(np.rint(img), 1, 255).astype(np.uint8)


def base_image():
    """The static-noise base image as float64."""
    return noise_uint8().astype(np.float64)


# =========================================================================================
# Curtaining
# =========================================================================================
AMPLITUDES = [0.0, 0.02, 0.05, 0.10]   # stripe std as a fraction of the image mean intensity
SEEDS = [0, 1, 2]
STRIPE_SIGMA_PX = 3.0                  # x-smoothing of the per-column noise -> stripe width
TAPER_PX = 24
CURTAIN_SCORES = ["wedge_energy_ratio", "mean_curtain_fraction", "curtain_area_pct",
                  "curtaining_std"]
AREA_FLOOR_TOL = 0.01                  # % of valid px (~60 px of 768x768) - see the test


def patch_bounds(shape):
    """Curtained patch: centred, middle 60 % of rows x middle 50 % of columns (30 % of the
    frame). Away from the image borders; the taper fades the field to zero at the patch edges."""
    ny, nx = shape
    return int(0.2 * ny), int(0.8 * ny), int(0.25 * nx), int(0.75 * nx)


def _taper(n, ramp):
    w = np.ones(n)
    r = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ramp))
    w[:ramp] = r
    w[-ramp:] = r[::-1]
    return w


def curtain_field(shape, seed):
    """Unit-std vertical-stripe field confined to a softly tapered patch.

    profile(x): white noise per column, Gaussian-smoothed along x (sigma=STRIPE_SIGMA_PX),
    zero-mean, unit-std, constant down each column -> vertical stripes. Stripe periods land
    well inside the wedge's radial band (R0_FRAC excludes periods >~70 px)."""
    ny, nx = shape
    y0, y1, x0, x1 = patch_bounds(shape)
    rng = np.random.default_rng(seed)
    prof = ndimage.gaussian_filter1d(rng.standard_normal(nx), STRIPE_SIGMA_PX, mode="wrap")
    prof = (prof - prof.mean()) / prof.std()
    field = np.zeros(shape)
    field[y0:y1, x0:x1] = prof[x0:x1][None, :] * np.outer(_taper(y1 - y0, TAPER_PX),
                                                          _taper(x1 - x0, TAPER_PX))
    return field


def add_curtains(img, amp, seed):
    return img + amp * img.mean() * curtain_field(img.shape, seed)


def run_curtaining_sweep():
    img = base_image()
    y0, y1, x0, x1 = patch_bounds(img.shape)
    rows, examples = [], {}
    for seed in SEEDS:
        for amp in AMPLITUDES:
            res = M.analyze_image(add_curtains(img, amp, seed))
            mask, frac = res["_curtain_mask"], res["_curtain_frac"]
            inside = np.zeros_like(mask)
            inside[y0:y1, x0:x1] = True
            rows.append({
                "seed": seed, "amplitude": amp,
                **{k: res[k] for k in CURTAIN_SCORES},
                # localisation diagnostics (reported, not asserted)
                "mask_px_in_patch_pct": 100.0 * mask[inside].sum() / max(mask.sum(), 1),
                "mean_frac_in_patch": float(frac[inside].mean()),
                "mean_frac_outside": float(frac[~inside].mean()),
            })
            if seed == SEEDS[0]:
                examples[amp] = res
    return pd.DataFrame(rows), examples


def test_curtaining_increases_with_amplitude():
    df, _ = run_curtaining_sweep()
    for seed, g in df.groupby("seed"):
        g = g.sort_values("amplitude")
        for score in CURTAIN_SCORES:
            vals = g[score].to_numpy()
            if score == "curtain_area_pct":
                # RELAXED (finding, not retuned): on static noise the area sits at ~0.005 %
                # (~30 px) with no curtains, and amp 0.02 (stripe std ~2.6 vs noise std 32)
                # is too faint to push any pixel over the 0.35 threshold, so the first step
                # can wobble by a few pixels either way. Require: no drop larger than
                # AREA_FLOOR_TOL percentage points, strict increase from amp 0.05 on.
                assert np.all(np.diff(vals) > -AREA_FLOOR_TOL), (
                    f"{score} dropped for seed {seed}: {np.round(vals, 4)}")
                assert np.all(np.diff(vals[1:]) > 0), (
                    f"{score} not increasing above the floor for seed {seed}: {np.round(vals, 4)}")
                continue
            assert np.all(np.diff(vals) > 0), (
                f"{score} not strictly increasing for seed {seed}: {np.round(vals, 4)}")


# =========================================================================================
# Sharpness
# =========================================================================================
BLUR_SIGMAS = [0.0, 0.5, 1.0, 2.0, 4.0]


def run_sharpness_sweep():
    img = base_image()
    return pd.DataFrame([
        {"blur_sigma_px": s,
         "tenengrad": M.tenengrad_sharpness(ndimage.gaussian_filter(img, s) if s > 0 else img)}
        for s in BLUR_SIGMAS])


def test_sharpness_drops_with_blur():
    vals = run_sharpness_sweep()["tenengrad"].to_numpy()
    assert np.all(np.diff(vals) < 0), f"Tenengrad not strictly decreasing: {vals}"


# =========================================================================================
# Contrast
# =========================================================================================
# Contrast is scaled about the mean: mean + k*(img - mean). The noise has mean ~128 and min 1,
# so any k > 1 drives pixels negative (k=1.5 -> min ~ -63), which breaks the Michelson and
# staining definitions (both assume non-negative intensities). So we sweep contrast
# *reduction* only - also the realistic failure direction (charging, low dose, poor stain).
CONTRAST_KS = [0.25, 0.5, 0.75, 1.0]
CONTRAST_SCORES = ["rms_contrast", "michelson_contrast", "staining_contrast"]


def scale_contrast(img, k):
    m = img.mean()
    return m + k * (img - m)


def run_contrast_sweep():
    img = base_image()
    rows = []
    for k in CONTRAST_KS:
        scaled = scale_contrast(img, k)
        assert scaled.min() > 0, f"k={k} produced non-positive pixels"
        r = M.measure_contrast(scaled)
        rows.append({"k": k, **{s: r[s] for s in CONTRAST_SCORES}})
    df = pd.DataFrame(rows)
    ref = df.loc[df.k == 1.0].iloc[0]
    for s in CONTRAST_SCORES:
        df[s + "_rel"] = df[s] / ref[s]          # 1:1 with k means perfectly linear tracking
    return df


def test_contrast_tracks_scaling():
    df = run_contrast_sweep()
    # RMS CV = std/mean; mean is unchanged by scaling about the mean -> exactly linear in k.
    np.testing.assert_allclose(df["rms_contrast_rel"], df["k"], rtol=1e-6)
    for s in ("michelson_contrast", "staining_contrast"):
        vals = df[s].to_numpy()
        assert np.all(np.diff(vals) > 0), f"{s} not strictly increasing with k: {vals}"


# =========================================================================================
# Extraction parity: metrics.py vs code exec'd straight from the notebooks
# =========================================================================================
def _nb_cells(name):
    with open(os.path.join(REPO, "notebooks", name)) as fh:
        return ["".join(c["source"]) for c in json.load(fh)["cells"]]


def _exec_notebook_code(name, cell_ids, stop_markers=()):
    """Exec selected code cells into a fresh namespace, truncating each at the first
    stop marker (to skip folder setup / file discovery side effects)."""
    ns = {}
    cells = _nb_cells(name)
    for i in cell_ids:
        src = cells[i]
        for marker in stop_markers:
            if marker in src:
                src = src[:src.index(marker)]
        exec(compile(src, f"{name}[{i}]", "exec"), ns)
    return ns


def test_extraction_matches_notebooks():
    img = add_curtains(base_image(), 0.05, 0)

    nb = _exec_notebook_code("Curtaining_wedge_batch_clean.ipynb", [2, 4],
                             stop_markers=("# ------------------------------------------------------------------ setup ---",
                                           "tif_files = find_tifs("))
    a, b = nb["analyze_image"](img), M.analyze_image(img)
    for k in CURTAIN_SCORES + ["valid_frac"]:
        assert a[k] == b[k], k
    for k in ("_stripes", "_curtain_frac", "_curtain_mask"):
        assert np.array_equal(a[k], b[k]), k

    nb = _exec_notebook_code("Sharpness_measure.ipynb", [1, 3])
    assert nb["tenengrad_sharpness"](img) == M.tenengrad_sharpness(img)

    nb = _exec_notebook_code("contrast_measurement.ipynb", [2, 3, 5, 7, 9, 11, 13])
    a, b = nb["measure_contrast"](img), M.measure_contrast(img)
    for k in ("rms_contrast", "michelson_contrast", "staining_contrast", "staining_method"):
        assert a[k] == b[k], k


# =========================================================================================
# Plots + CSV
# =========================================================================================
def _overlay_rgb(img, mask, lo, hi, alpha=0.55):
    """Same as the notebook's _overlay_rgb (batch_clean cell [6]): gray + red mask."""
    g = np.clip((np.asarray(img, np.float64) - lo) / (hi - lo + 1e-12), 0.0, 1.0)
    rgb = np.repeat(g[..., None], 3, axis=2)
    m = (np.asarray(mask, np.float64) * alpha)[..., None]
    rgb = rgb * (1.0 - m)
    rgb[..., 0] += m[..., 0]
    return np.clip(rgb, 0.0, 1.0)


def plot_curtaining(df, examples):
    labels = {"wedge_energy_ratio": "wedge energy ratio (%)",
              "mean_curtain_fraction": "mean curtain fraction",
              "curtain_area_pct": "curtain area (% of valid px)",
              "curtaining_std": "curtaining std (intensity)"}
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
    for ax, s in zip(axes, CURTAIN_SCORES):
        g = df.groupby("amplitude")[s]
        x = np.array(sorted(df.amplitude.unique()))
        ax.fill_between(x, g.min().to_numpy(), g.max().to_numpy(), color=BLUE_BAND, lw=0)
        ax.plot(x, g.mean().to_numpy(), color=BLUE, marker="o")
        ax.set_title(labels[s])
        ax.set_xlabel("injected curtain amplitude (× image mean)")
        ax.set_xticks(x)
    fig.suptitle(f"Curtaining score vs injected amplitude — line: mean of {len(SEEDS)} "
                 "stripe seeds, band: min–max across seeds", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "curtaining_score_vs_amplitude.png"), dpi=130)
    plt.close(fig)

    img = base_image()
    y0, y1, x0, x1 = patch_bounds(img.shape)
    lo, hi = np.percentile(img, [1, 99])
    fig, ax = plt.subplots(2, len(AMPLITUDES), figsize=(3.3 * len(AMPLITUDES), 7.4))
    for j, amp in enumerate(AMPLITUDES):
        r = examples[amp]
        ax[0, j].imshow(_overlay_rgb(r["_image"], r["_curtain_mask"], lo, hi))
        ax[0, j].set_title(f"amp {amp:.2f} · area {r['curtain_area_pct']:.1f}%\n"
                           f"wedge ratio {r['wedge_energy_ratio']:.2f}%")
        im = ax[1, j].imshow(r["_curtain_frac"], cmap="magma", vmin=0.0, vmax=0.6)
        ax[1, j].set_title(f"curtain fraction · mean {r['mean_curtain_fraction']:.3f}")
        for a in ax[:, j]:
            a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                  ec="#00b894", lw=1.5, ls="--"))
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
    fig.colorbar(im, ax=ax[1, :].tolist(), fraction=0.02, label="curtain fraction")
    fig.suptitle("Curtain mask (red, >0.35) and curtain-fraction map · dashed box = injected "
                 f"patch · seed {SEEDS[0]}", color=INK, fontsize=11)
    fig.savefig(os.path.join(OUT, "curtain_mask_overlays.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_sharpness(df):
    img = base_image()
    ys, xs = slice(320, 448), slice(320, 448)          # 128-px centre crop
    lo, hi = np.percentile(img[ys, xs], [1, 99])
    fig = plt.figure(figsize=(12, 3.6))
    gs = fig.add_gridspec(1, 2 + len(BLUR_SIGMAS), width_ratios=[2.4, 0.15] + [1] * len(BLUR_SIGMAS))
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(df.blur_sigma_px, df.tenengrad, color=BLUE, marker="o")
    ax.set_xlabel("Gaussian blur σ (px)"); ax.set_ylabel("Tenengrad (mean |∇|²)")
    ax.set_title("Tenengrad sharpness vs blur")
    for j, s in enumerate(BLUR_SIGMAS):
        a = fig.add_subplot(gs[0, 2 + j])
        crop = (ndimage.gaussian_filter(img, s) if s > 0 else img)[ys, xs]
        a.imshow(crop, cmap="gray", vmin=lo, vmax=hi)
        a.set_title(f"σ={s:g}"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "sharpness_vs_blur.png"), dpi=130)
    plt.close(fig)


def plot_contrast(df):
    titles = {"rms_contrast": "RMS contrast (std/mean)",
              "michelson_contrast": "Michelson (p1/p99)",
              "staining_contrast": "EM staining (p25/p75, i0=0)"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, s in zip(axes, CONTRAST_SCORES):
        ax.plot([0, 1.05], [0, 1.05], color=INK2, lw=1, ls="--")
        ax.plot(df.k, df[s + "_rel"], color=BLUE, marker="o")
        ax.set_title(titles[s]); ax.set_xlabel("applied contrast scale k")
        ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("metric ÷ metric at k=1")
    axes[0].text(0.55, 0.42, "dashed = perfect\nproportional tracking", color=INK2, fontsize=8)
    fig.suptitle("Contrast metrics vs contrast scaled about the mean", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "contrast_vs_scale.png"), dpi=130)
    plt.close(fig)


def save_original_image():
    """The clean static-noise base image (uint8, before any synthetic defect): a lossless
    8-bit PNG for viewing and a TIFF with the exact pixel values."""
    raw = noise_uint8()
    plt.imsave(os.path.join(OUT, "original_noise.png"), raw, cmap="gray", vmin=0, vmax=255)
    tifffile.imwrite(os.path.join(OUT, "original_noise.tif"), raw)


def write_outputs():
    save_original_image()
    cdf, examples = run_curtaining_sweep()
    sdf, kdf = run_sharpness_sweep(), run_contrast_sweep()
    plot_curtaining(cdf, examples)
    plot_sharpness(sdf)
    plot_contrast(kdf)
    long = pd.concat([
        cdf.melt(id_vars=["seed", "amplitude"], var_name="score").assign(
            metric="curtaining", param="amplitude").rename(columns={"amplitude": "param_value"}),
        sdf.melt(id_vars=["blur_sigma_px"], var_name="score").assign(
            metric="sharpness", param="blur_sigma_px", seed=np.nan).rename(
            columns={"blur_sigma_px": "param_value"}),
        kdf.melt(id_vars=["k"], var_name="score").assign(
            metric="contrast", param="k", seed=np.nan).rename(columns={"k": "param_value"}),
    ], ignore_index=True)[["metric", "param", "param_value", "seed", "score", "value"]]
    long.to_csv(os.path.join(OUT, "scores.csv"), index=False)
    return cdf, sdf, kdf


def test_write_outputs():
    write_outputs()
    for f in ("original_noise.png", "original_noise.tif", "curtaining_score_vs_amplitude.png", "curtain_mask_overlays.png",
              "sharpness_vs_blur.png", "contrast_vs_scale.png", "scores.csv"):
        assert os.path.getsize(os.path.join(OUT, f)) > 0


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    cdf, sdf, kdf = write_outputs()
    print(cdf.round(4).to_string(index=False), "\n")
    print(sdf.to_string(index=False), "\n")
    print(kdf.round(4).to_string(index=False), "\n")
    for t in (test_curtaining_increases_with_amplitude, test_sharpness_drops_with_blur,
              test_contrast_tracks_scaling, test_extraction_matches_notebooks):
        t()
        print("PASS", t.__name__)
    print(f"\nOutputs in {OUT}")
