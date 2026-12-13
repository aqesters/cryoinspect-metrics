# experiments/: synthetic validation of the QC metrics

This folder checks, before any real FIB-SEM data is involved, that each metric responds to a
synthetic version of the defect it is meant to measure. It is groundwork for a real-time QC
proof-of-concept. **The notebooks are unchanged.** The scoring code is copied out of them,
with the same algorithms and default parameters.

| File | What it is |
|---|---|
| [metrics.py](metrics.py) | Array-in scoring functions, copied verbatim from the notebooks (see below) |
| [test_synthetic.py](test_synthetic.py) | Defect-injection sweeps, assertions, plots, and a notebook-parity test |
| [outputs/](outputs/) | Plots and `scores.csv` (all numbers below come from here) |
| [requirements.txt](requirements.txt) | Exact pins |

## What was extracted

- **Curtaining**: [Curtaining_wedge_batch_clean.ipynb](../notebooks/Curtaining_wedge_batch_clean.ipynb)
  (cells 2 and 4). This is the FOV-corrected wedge plus the curtain-fraction map:
  `analyze_image` returns `wedge_energy_ratio`, `mean_curtain_fraction`, `curtain_area_pct`
  and `curtaining_std`. Defaults: ±5° wedge, R0=0.02, ENV_WIN=15, DETREND_WIN=63,
  threshold 0.35, BORDER_TRIM=8.
  *Not* the variant in `Curtaining_wedge_method_stepbystep.ipynb`, which uses a Hann window,
  no FOV correction, and a Li-threshold mask. The two notebooks give different numbers.
- **Sharpness**: `tenengrad_sharpness` from [Sharpness_measure.ipynb](../notebooks/Sharpness_measure.ipynb).
- **Contrast**: `measure_contrast` from [contrast_measurement.ipynb](../notebooks/contrast_measurement.ipynb)
  (RMS CV, Michelson p1/p99, EM staining p25/p75 with i0=0 and the lowest-gradient 25 % of
  pixels).
- FRC, file I/O and plotting are not included.

`test_extraction_matches_notebooks` runs the notebook cells straight from the `.ipynb` JSON
and checks that their output is bit-identical to `metrics.py` on the same array. That keeps
the copy honest if a notebook changes later.

## Run

```bash
python3.13 -m venv experiments/.venv          # repo asks for Python >= 3.12
experiments/.venv/bin/pip install -r experiments/requirements.txt
cd experiments
.venv/bin/python -m pytest test_synthetic.py -v   # 5 tests
.venv/bin/python test_synthetic.py                # same, plus prints the score tables
```

## Results: did each metric track its injected defect?

The base image is `skimage.data.cell()` (660×550) with +1 added, because a few exact-zero
pixels would otherwise be masked as background.

| Metric | Injected defect | Tracked? | Numbers |
|---|---|---|---|
| **Curtaining**, all 4 scores | Vertical stripes in a tapered patch (top 60 % × middle 50 %). Per-column noise, Gaussian-smoothed σ=3 px. Amplitude 0 / 0.02 / 0.05 / 0.10 × image mean. 3 seeds | **Yes.** Strictly increasing for every seed | wedge ratio 5.1 → 5.5 → 7.8 → 15.2 %; mean fraction 0.340 → 0.362 → 0.411 → 0.471; area 35.5 → 39.3 → 47.1 → 54.5 %; std 1.72 → 1.79 → 2.15 → 3.15 (means over seeds) |
| **Sharpness** (Tenengrad) | Gaussian blur, σ = 0 / 0.5 / 1 / 2 / 4 px | **Yes.** Strictly decreasing | 189 → 185 → 175 → 148 → 102 |
| **Contrast**, RMS CV | Contrast scaled about the mean, k = 0.25 / 0.5 / 0.75 / 1 | **Yes.** Exactly proportional to k | 0.087 → 0.173 → 0.260 → 0.346 |
| **Contrast**, Michelson | same | **Yes.** Increasing, but compressed (not proportional) | 0.29 → 0.52 → 0.70 → 0.85 |
| **Contrast**, EM staining | same | **Yes.** Increasing, but uneven steps | 0.022 → 0.044 → 0.055 → 0.088 |

Plots:
- [outputs/curtaining_score_vs_amplitude.png](outputs/curtaining_score_vs_amplitude.png)
- [outputs/curtain_mask_overlays.png](outputs/curtain_mask_overlays.png)
- [outputs/sharpness_vs_blur.png](outputs/sharpness_vs_blur.png)
- [outputs/contrast_vs_scale.png](outputs/contrast_vs_scale.png)

## Findings that matter for real-time QC

1. **Curtaining direction is right, but the spatial mask is not a curtain detector yet.**
   - On the *clean* image, 35.5 % of pixels are already flagged (mean fraction 0.340, just
     under the 0.35 threshold).
   - Even at the highest amplitude, only ~45 % of flagged pixels fall inside the injected
     patch, which covers 30 % of the frame (`mask_px_in_patch_pct` in `scores.csv`).
   - The overlays show the mask lighting up the flat, low-texture regions. The curtain
     fraction is curtain RMS ÷ local texture RMS, so it inflates wherever texture is low.
   - By contrast, isotropic white noise scores ≈ 0 % area (fraction 0.21). The threshold is
     fine for noise; it is image content like `cell()`'s that pushes the baseline up.
   - Not verified: how much the missing FFT window (edge wrap-around puts energy on the
     horizontal axis) adds to this baseline.
   - Practical reading: use **wedge_energy_ratio** and the **change from a clean baseline**,
     not the absolute area %. The ratio sits at the isotropic floor (~4.4–5 %) when clean and
     shows the clearest dose-response. Calibrate the area threshold on real FIB-SEM.
2. **Sensitivity to faint curtains is weak.** At 2 % of the mean, the wedge ratio moves only
   5.1 → 5.5 %, smaller than the spread you would expect between real images. Detecting
   faint curtains will probably need per-site baselines or frame-to-frame deltas.
3. **Sharpness.**
   - Tenengrad behaves as expected.
   - `cell()` is already smooth, so σ=0.5 changes the score by only 2 %.
   - Tenengrad also grows with contrast² and with noise, so on real data it should be read
     alongside contrast.
4. **Contrast.**
   - RMS CV is the only one of the three that is proportional to k.
   - Michelson is bounded and concave, as its definition implies.
   - Staining contrast is tiny on `cell()`: p75−p25 of the low-gradient pixels is only ~6 grey
     levels, so its uneven step at k=0.75 is most likely uint8 quantisation. That is not
     verified.

## Caveats

- Synthetic curtains are idealised: perfectly vertical, a stationary profile, additive.
  Real curtains are wavy, tilted, and change in amplitude down the column.
- `cell()` is not a FIB-SEM image. Treat the absolute numbers as illustrative and the
  directions as the result.
- The contrast sweep covers **reduction only** (k ≤ 1). Scaling up about the mean drives
  `cell()` negative (mean ≈ 69, min ≈ 1), which breaks Michelson and staining contrast.
- Pins: [requirements.txt](requirements.txt) pins only the subset of the repo's
  `requirements.txt` that this code imports. That is numpy, scipy, scikit-image, matplotlib,
  tifffile and pandas, each meeting its floor, plus pytest. jupyterlab and napari are left
  out on purpose.
