"""Importable, array-based versions of the cryoinspect-metrics QC scores.

Every function below is copied **verbatim** from the repo notebooks (algorithms and default
parameters unchanged); only file discovery / TIFF loading / CSV writing / plotting were left
out so the scores can be called on in-memory numpy arrays.

Sources
-------
- Curtaining : notebooks/Curtaining_wedge_batch_clean.ipynb   (cells [2] config, [4] functions)
               FOV-corrected wedge + curtain-fraction map. NOTE: this is *not* the variant in
               Curtaining_wedge_method_stepbystep.ipynb (Hann window, no FOV correction,
               Li-threshold mask).
- Sharpness  : notebooks/Sharpness_measure.ipynb              (cell [3]; identical in
               sharpness_measure_with_cellmask.ipynb)
- Contrast   : notebooks/contrast_measurement.ipynb           (cells [2], [3], [5], [7], [9],
               [11], [13])

FRC is intentionally not included.
"""

import numpy as np
from scipy import ndimage

# SciPy is optional in the source notebook: only used for the double-Gaussian ("bimodal")
# staining fit.
try:
    from scipy.optimize import curve_fit
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False


# =========================================================================================
# CURTAINING  -- Curtaining_wedge_batch_clean.ipynb
# =========================================================================================

# --- cell [2]: wedge parameters ---------------------------------------------------------
WEDGE_ANGLE_DEG = 5.0
R0_FRAC         = 0.02
R1_FRAC         = 1.0
FOV_CORRECT     = True     # measure wedge angle in physical (cycles/px) coords -> size-robust
USE_GRADIENT    = False
TILE            = 256      # tile size (px) for the local heatmap panel

# --- cell [2]: valid-pixel mask ---------------------------------------------------------
USE_NONZERO_MASK = True
MASK_THRESHOLD   = 0.0
MIN_VALID_FRAC   = 0.5

# --- cell [2]: curtain-map params -------------------------------------------------------
ENV_WIN             = 15    # px, window for the local RMS envelopes
DETREND_WIN         = 63    # px, high-pass window that defines "total local texture"
CURTAIN_FRAC_THRESH = 0.35  # curtain pixel if curtain RMS > this fraction of texture RMS
BORDER_TRIM         = 8     # erode valid mask by this many px before scoring (drops edge artefacts)


# --- cell [4]: analysis functions (verbatim) --------------------------------------------
def valid_mask(image, use_mask=USE_NONZERO_MASK, threshold=MASK_THRESHOLD):
    img = np.asarray(image)
    if not use_mask:
        return np.ones(img.shape, dtype=bool)
    return img > threshold


def prep_for_fft(image, valid):
    """Fill invalid pixels with the valid-region mean so they add no spurious frequencies."""
    img = np.asarray(image, dtype=np.float64)
    if valid is None or valid.all() or not valid.any():
        return img
    out = img.copy()
    out[~valid] = img[valid].mean()
    return out


def compute_fft(image, use_gradient=False):
    img = np.asarray(image, dtype=np.float64)
    if use_gradient:
        img = ndimage.sobel(img, axis=1, mode="nearest")
    img = img - img.mean()
    F = np.fft.fftshift(np.fft.fft2(img))
    return F, np.abs(F) ** 2


def _radius_angle(shape, fov_correct=FOV_CORRECT):
    """Normalised radius (0-1) and angle-from-horizontal (deg). FOV correction scales the
    frequency axes by image size so the wedge is measured in cycles/px, not pixels."""
    ny, nx = shape
    cy, cx = ny // 2, nx // 2
    yy, xx = np.ogrid[:ny, :nx]
    dy, dx = (yy - cy).astype(float), (xx - cx).astype(float)
    if fov_correct:
        dy = dy / ny
        dx = dx / nx
    radius = np.sqrt(dx ** 2 + dy ** 2)
    rmax = radius.max()
    radius = radius / rmax if rmax > 0 else radius
    angle = np.degrees(np.arctan2(np.abs(dy), np.abs(dx)))
    return radius, angle


def wedge_mask(shape, theta_deg=WEDGE_ANGLE_DEG, r0_frac=R0_FRAC, r1_frac=R1_FRAC,
               fov_correct=FOV_CORRECT):
    radius, angle = _radius_angle(shape, fov_correct)
    in_band = (radius >= r0_frac) & (radius <= r1_frac)
    return in_band & (angle <= theta_deg)


def annulus_mask(shape, r0_frac=R0_FRAC, r1_frac=R1_FRAC, fov_correct=FOV_CORRECT):
    radius, _ = _radius_angle(shape, fov_correct)
    return (radius >= r0_frac) & (radius <= r1_frac)


def recover_stripes(F, mask):
    """Inverse-FFT of just the wedge -> the curtain (stripe-only) component of the image."""
    Fw = np.zeros_like(F)
    Fw[mask] = F[mask]
    return np.real(np.fft.ifft2(np.fft.ifftshift(Fw)))


def curtain_fraction_map(stripes, imgf, env_win=ENV_WIN, detrend_win=DETREND_WIN):
    """Local fraction of texture explained by curtaining, in [0, 1].

    Numerator   : local RMS of the wedge/curtain component.
    Denominator : local RMS of the total high-frequency texture (image minus a smooth trend).
    Both scale with local contrast, so the ratio is dimensionless and scale-invariant."""
    env_curtain = np.sqrt(np.clip(ndimage.uniform_filter(stripes ** 2, env_win, mode="nearest"), 0, None))
    detrended = imgf - ndimage.uniform_filter(imgf, detrend_win, mode="nearest")
    env_total = np.sqrt(np.clip(ndimage.uniform_filter(detrended ** 2, env_win, mode="nearest"), 0, None))
    return env_curtain / (env_total + 1e-9)


def score_valid(valid, border_trim=BORDER_TRIM):
    """Valid mask eroded by `border_trim` px so edge/ringing artefacts are not scored."""
    if border_trim and border_trim > 0:
        return ndimage.binary_erosion(valid, iterations=int(border_trim))
    return valid


def curtain_mask_and_pct(frac, valid, thresh=CURTAIN_FRAC_THRESH):
    v = valid
    if v.sum() == 0:
        return np.zeros_like(frac, dtype=bool), 0.0
    mask = (frac > thresh) & v
    return mask, 100.0 * float(mask.sum()) / float(v.sum())


def analyze_patch_ratio(patch):
    v = valid_mask(patch)
    pf = prep_for_fft(patch, v)
    _, pw = compute_fft(pf, use_gradient=USE_GRADIENT)
    ae = float(pw[annulus_mask(patch.shape)].sum())
    return 100.0 * float(pw[wedge_mask(patch.shape)].sum()) / ae if ae > 0 else np.nan


def local_heatmap(image, tile=TILE, min_valid_frac=MIN_VALID_FRAC):
    img = np.asarray(image, dtype=np.float64)
    ny, nx = img.shape
    rs = list(range(0, ny, tile)); cs = list(range(0, nx, tile))
    hmap = np.full((len(rs), len(cs)), np.nan)
    for i, y0 in enumerate(rs):
        for j, x0 in enumerate(cs):
            patch = img[y0:y0 + tile, x0:x0 + tile]
            if patch.shape[0] < 8 or patch.shape[1] < 8:
                continue
            if USE_NONZERO_MASK and (patch > MASK_THRESHOLD).mean() < min_valid_frac:
                continue
            hmap[i, j] = analyze_patch_ratio(patch)
    return hmap


def analyze_image(image, frac_thresh=CURTAIN_FRAC_THRESH):
    """Full FOV-corrected wedge + curtain-fraction analysis of one image."""
    img = np.asarray(image, dtype=np.float64)
    ny, nx = img.shape
    valid = valid_mask(img)
    imgf = prep_for_fft(img, valid)
    F, power = compute_fft(imgf, use_gradient=USE_GRADIENT)
    wmask = wedge_mask(img.shape); amask = annulus_mask(img.shape)

    stripes = recover_stripes(F, wmask)

    annE = float(power[amask].sum()); wE = float(power[wmask].sum())
    ratio = 100.0 * wE / annE if annE > 0 else np.nan
    std_score = float(np.std(stripes[valid])) if valid.any() else float(np.std(stripes))

    frac = curtain_fraction_map(stripes, imgf)
    vscore = score_valid(valid)
    curtain_mask, pct = curtain_mask_and_pct(frac, vscore, frac_thresh)
    mean_frac = float(frac[vscore].mean()) if vscore.any() else np.nan

    return {
        "height": int(ny), "width": int(nx), "aspect_ratio": float(nx / ny),
        "curtaining_std": std_score,
        "wedge_energy_ratio": float(ratio) if np.isfinite(ratio) else np.nan,
        "curtain_area_pct": float(pct),
        "mean_curtain_fraction": mean_frac,
        "valid_frac": float(valid.mean()),
        # arrays for optional pictures
        "_log_power": np.log1p(power), "_wedge_log_power": np.log1p(power * wmask),
        "_stripes": stripes, "_curtain_frac": frac, "_curtain_mask": curtain_mask,
        "_image": img,
    }


# =========================================================================================
# SHARPNESS  -- Sharpness_measure.ipynb, cell [3] (verbatim)
# =========================================================================================
def tenengrad_sharpness(image, mask=None, threshold=0.0):
    """Tenengrad sharpness score (mean squared Sobel gradient magnitude).

    Uses `scipy.ndimage.sobel` to compute the gradients.  Only gradient
    magnitudes above `threshold` are kept, and the score is the mean of those
    squared magnitudes.  If `mask` is given, the score is computed only over
    the masked pixels.  A higher score means a sharper image.
    """
    img = np.asarray(image, dtype=np.float64)

    gx = ndimage.sobel(img, axis=1, mode="nearest")
    gy = ndimage.sobel(img, axis=0, mode="nearest")
    g_squared = gx ** 2 + gy ** 2

    # Tenengrad keeps only gradients above the threshold
    g_squared[g_squared <= threshold ** 2] = 0.0

    values = g_squared[mask] if mask is not None else g_squared
    if values.size == 0:
        return None

    return float(np.mean(values))


# =========================================================================================
# CONTRAST  -- contrast_measurement.ipynb
# =========================================================================================

# --- cell [2]: EM staining-contrast parameters ------------------------------------------
DARK_COUNT_I0          = 0.0       # detector dark count / zero-signal offset (0.0 if unknown)
GRADIENT_KEEP_FRACTION = 0.25      # keep lowest-gradient fraction before finding I_high/I_low; 1.0 = off
STAIN_METHOD           = "percentile"    # "auto" | "percentile" | "bimodal"
CDF_LOW, CDF_HIGH      = 25.0, 75.0   # CDF levels (%) for percentile I_low / I_high
MICHELSON_CLIP         = (1.0, 99.0)  # robust percentile clip (%) for Michelson

MIN_REGION_PX = 64     # skip images / masked regions smaller than this (pixels)


# --- cell [5] ---------------------------------------------------------------------------
def gather_values(image, mask=None):
    """1-D array of intensities inside `mask` (or the whole image if mask is None)."""
    img = np.asarray(image, dtype=np.float64)
    if mask is None:
        return img.ravel()
    m = np.asarray(mask) > 0
    return img[m]


def low_gradient_mask(image, keep_fraction=1.0, base_mask=None):
    """Boolean mask of the `keep_fraction` of pixels with the lowest gradient magnitude.

    Excludes sharp edges/transitions so intensity-level estimates are not blurred across
    boundaries. `base_mask` (if given) restricts the selection to those pixels. With
    keep_fraction >= 1.0 the (base) mask is returned unchanged.
    """
    img = np.asarray(image, dtype=np.float64)
    valid = np.ones(img.shape, dtype=bool) if base_mask is None else (np.asarray(base_mask) > 0)
    if keep_fraction >= 1.0:
        return valid

    gy, gx = np.gradient(img)
    grad = np.sqrt(gx ** 2 + gy ** 2)
    vals = grad[valid]
    if vals.size == 0:
        return valid
    thresh = np.quantile(vals, keep_fraction)
    return valid & (grad <= thresh)


# --- cell [7] ---------------------------------------------------------------------------
def rms_contrast(values):
    """RMS contrast. Returns (rms_std, rms_cv) where rms_cv = std / mean (coeff. of variation)."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return None, None
    std = float(np.std(v))
    mean = float(np.mean(v))
    cv = std / mean if abs(mean) > 1e-12 else None
    return std, cv


# --- cell [9] ---------------------------------------------------------------------------
def michelson_contrast(values, clip=(1.0, 99.0)):
    """Robust Michelson contrast (I_high - I_low) / (I_high + I_low) on clipped percentiles."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return None
    lo = np.percentile(v, clip[0])
    hi = np.percentile(v, clip[1])
    denom = hi + lo
    if abs(denom) < 1e-12:
        return None
    return float((hi - lo) / denom)


# --- cell [11] --------------------------------------------------------------------------
def _double_gaussian(x, a1, m1, s1, a2, m2, s2):
    return (a1 * np.exp(-0.5 * ((x - m1) / s1) ** 2)
            + a2 * np.exp(-0.5 * ((x - m2) / s2) ** 2))


def bimodal_levels(values, bins=256):
    """I_low, I_high from a double-Gaussian fit of the intensity histogram.

    Returns a dict (i_low, i_high, r2, separated, balanced) or None if SciPy is missing or
    the fit cannot be computed. `separated`/`balanced` flag whether the two Gaussians are a
    genuine two-population split (well apart, and both carrying real weight) rather than two
    components collapsing onto the same peak.
    """
    if not _HAVE_SCIPY:
        return None
    v = np.asarray(values, dtype=np.float64)
    if v.size < 50:
        return None

    counts, edges = np.histogram(v, bins=bins, density=True)
    centres = 0.5 * (edges[:-1] + edges[1:])

    # Push the two component means apart initially so the fit does not collapse to one peak.
    p10, p25, p75, p90 = np.percentile(v, [10, 25, 75, 90])
    spread = max((p75 - p25) / 2.0, 1e-6)
    amp = counts.max() if counts.max() > 0 else 1.0
    p0 = [amp, p10, spread, amp, p90, spread]
    lo_b = [0.0, centres[0], 1e-6, 0.0, centres[0], 1e-6]
    hi_b = [np.inf, centres[-1], centres[-1] - centres[0],
            np.inf, centres[-1], centres[-1] - centres[0]]
    try:
        popt, _ = curve_fit(_double_gaussian, centres, counts, p0=p0,
                            bounds=(lo_b, hi_b), maxfev=10000)
    except Exception:
        return None

    a1, m1, s1, a2, m2, s2 = popt
    (i_low, s_low, a_low), (i_high, s_high, a_high) = sorted(
        ((float(m1), abs(s1), abs(a1)), (float(m2), abs(s2), abs(a2))), key=lambda t: t[0])
    if i_high - i_low < 1e-9:
        return None

    fit = _double_gaussian(centres, *popt)
    ss_res = float(np.sum((counts - fit) ** 2))
    ss_tot = float(np.sum((counts - counts.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # Genuine bimodality: peaks separated by more than their combined half-width, and each
    # component carrying non-trivial weight (guards against both Gaussians on one peak).
    separated = (i_high - i_low) > 0.5 * (s_low + s_high)
    peak_low = a_low / (s_low + 1e-12)
    peak_high = a_high / (s_high + 1e-12)
    balanced = min(peak_low, peak_high) / max(peak_low, peak_high, 1e-12) > 0.1

    return {"i_low": i_low, "i_high": i_high, "r2": r2,
            "separated": bool(separated), "balanced": bool(balanced)}


def staining_contrast(image, base_mask=None, i0=0.0, keep_fraction=1.0,
                      cdf_low=25.0, cdf_high=75.0, method="auto"):
    """EM staining contrast (Shtengel et al. 2026).

    Returns a dict with i_low, i_high, i0, contrast, and the level-estimation method used.
    """
    grad_mask = low_gradient_mask(image, keep_fraction=keep_fraction, base_mask=base_mask)
    values = gather_values(image, grad_mask)
    if values.size == 0:
        return None

    used = "percentile"
    levels = None
    if method in ("auto", "bimodal"):
        fit = bimodal_levels(values)
        # "bimodal": take the fit whenever it is computable.
        # "auto": only trust a genuine, well-resolved two-population fit; otherwise fall
        #         back to percentiles (many EM crops are not cleanly bimodal).
        if fit is not None and (
            method == "bimodal"
            or (fit["r2"] >= 0.8 and fit["separated"] and fit["balanced"])
        ):
            levels = (fit["i_low"], fit["i_high"])
            used = "bimodal"

    if levels is None:
        i_low = float(np.percentile(values, cdf_low))
        i_high = float(np.percentile(values, cdf_high))
        levels = (i_low, i_high)
        used = "percentile"

    i_low, i_high = levels
    denom = 0.5 * (i_high + i_low) - i0
    contrast = float((i_high - i_low) / denom) if abs(denom) > 1e-12 else None
    return {"i_low": i_low, "i_high": i_high, "i0": float(i0),
            "contrast": contrast, "method": used}


# --- cell [13] --------------------------------------------------------------------------
def measure_contrast(image, mask=None, i0=DARK_COUNT_I0,
                     keep_fraction=GRADIENT_KEEP_FRACTION, stain_method=STAIN_METHOD,
                     cdf_low=CDF_LOW, cdf_high=CDF_HIGH, michelson_clip=MICHELSON_CLIP):
    """Compute RMS, Michelson and EM staining contrast for one image (optionally masked)."""
    values = gather_values(image, mask)
    if values.size == 0:
        return None

    rms_std, rms_cv = rms_contrast(values)
    michelson = michelson_contrast(values, clip=michelson_clip)
    stain = staining_contrast(image, base_mask=mask, i0=i0, keep_fraction=keep_fraction,
                              cdf_low=cdf_low, cdf_high=cdf_high, method=stain_method)

    return {
        "n_pixels": int(values.size),
        "mean": float(np.mean(values)),
        "rms_std": rms_std,
        "rms_contrast": rms_cv,
        "michelson_contrast": michelson,
        "staining_contrast": stain["contrast"] if stain else None,
        "staining_i_low": stain["i_low"] if stain else None,
        "staining_i_high": stain["i_high"] if stain else None,
        "staining_method": stain["method"] if stain else None,
        "i0": float(i0),
        "_values": values,
    }


def measure_contrast_in_mask(image, mask, min_size=MIN_REGION_PX, **kwargs):
    """Contrast measured only inside a cell mask; None if the mask is too small."""
    m = np.asarray(mask) > 0
    if m.sum() < min_size:
        return None
    return measure_contrast(image, mask=m, **kwargs)
