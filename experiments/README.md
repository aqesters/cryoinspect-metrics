# experiments/: synthetic validation of the QC metrics

This folder checks that each metric responds to a synthetic version of the defect it is meant
to measure: first on a stand-in image, then (curtaining only) on real FIB-SEM slices. It is
groundwork for a real-time QC proof-of-concept. **The notebooks are unchanged.** The scoring code is copied out of them,
with the same algorithms and default parameters.

| File | What it is |
|---|---|
| [metrics.py](metrics.py) | Array-in scoring functions, copied verbatim from the notebooks (see below) |
| [test_synthetic.py](test_synthetic.py) | Defect-injection sweeps, assertions, plots, and a notebook-parity test |
| [fetch_fibsem.py](fetch_fibsem.py) | Downloads the two real FIB-SEM crops from OpenOrganelle (plain numpy N5 reader + `curl`) |
| [test_fibsem.py](test_fibsem.py) | Curtaining sweep on the FIB-SEM crops vs static noise, with curtain strength in in-band energy |
| [outputs/](outputs/) | Plots and `scores.csv` from `test_synthetic.py` |
| [outputs/fibsem/](outputs/fibsem/) | The FIB-SEM crops (16-bit TIFF + PNG preview, `crops.json`), plots and CSVs from `test_fibsem.py` |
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
.venv/bin/python -m pytest -v                     # all 8 tests (5 synthetic + 3 FIB-SEM)
.venv/bin/python test_synthetic.py                # + prints the score tables
.venv/bin/python test_fibsem.py                   # + prints the FIB-SEM tables
.venv/bin/python fetch_fibsem.py                  # only to re-download the crops (~140 MB of blocks, needs curl)
```

The crops are committed, so the FIB-SEM tests run offline. They skip if the crops are missing.

## Results: did each metric track its injected defect?

The base image is **static noise**: i.i.d. Gaussian white noise (mean 128, std 32, seed 2026),
rounded and clipped to 1..255 as 8-bit, at **768 × 768**, the same size as the FIB-SEM crops.
It has no zero pixels, so the curtaining scorer's valid mask (`img > 0`) keeps the whole frame,
and it has no structure, so any response comes from the injected defect alone.

| Metric | Injected defect | Tracked? | Numbers |
|---|---|---|---|
| **Curtaining**, wedge ratio, mean fraction, std | Vertical stripes in a tapered, centred patch (middle 60 % of rows × middle 50 % of columns). Per-column noise, Gaussian-smoothed σ=3 px. Amplitude 0 / 0.02 / 0.05 / 0.10 × image mean (stripe std 0 / 2.6 / 6.4 / 12.8 vs noise std 32). 3 seeds | **Yes.** Strictly increasing for every seed | wedge ratio 4.35 → 4.44 → 4.97 → 6.83 %; mean fraction 0.206 → 0.208 → 0.219 → 0.243; std 6.67 → 6.74 → 7.15 → 8.46 (means over seeds) |
| **Curtaining**, area % | same | **Yes from 0.05 up; not at 0.02.** Assertion relaxed (see below) | 0.006 → 0.008 → 1.04 → 9.66 %. Seed 0 dips 0.0057 → 0.0051 % at 0.02 |
| **Sharpness** (Tenengrad) | Gaussian blur, σ = 0 / 0.5 / 1 / 2 / 4 px | **Yes.** Strictly decreasing | 24 516 → 13 401 → 2 666 → 272 → 20 |
| **Contrast**, RMS CV | Contrast scaled about the mean, k = 0.25 / 0.5 / 0.75 / 1 | **Yes.** Exactly proportional to k | 0.062 → 0.125 → 0.187 → 0.250 |
| **Contrast**, Michelson | same | **Yes.** Proportional to within 0.3 % | 0.145 → 0.290 → 0.435 → 0.580 |
| **Contrast**, EM staining | same | **Yes.** Proportional | 0.086 → 0.172 → 0.258 → 0.344 |

**The one relaxed assertion.** With no curtains, 32 of 589 824 pixels (0.005 %) are flagged.
At 0.02 × mean the stripes are too faint to lift any pixel over the 0.35 threshold, so the
area wobbles by a few pixels either way. For seed 0 it dropped from 0.0057 to 0.0051 %. The test
was not retuned. Instead, `curtain_area_pct` must not drop by more than 0.01 points and must
rise strictly from 0.05 on. The other three curtaining scores keep the strict assertion.

Plots:
- [outputs/original_noise.png](outputs/original_noise.png): the clean static-noise base image
  (with an exact-value `original_noise.tif` alongside)
- [outputs/curtaining_score_vs_amplitude.png](outputs/curtaining_score_vs_amplitude.png)
- [outputs/curtain_mask_overlays.png](outputs/curtain_mask_overlays.png)
- [outputs/sharpness_vs_blur.png](outputs/sharpness_vs_blur.png)
- [outputs/contrast_vs_scale.png](outputs/contrast_vs_scale.png)

## Real FIB-SEM comparison (curtaining)

**Data.** Two 768 × 768 crops of one milled block-face slice (x-y plane, z = 1592 at level s1,
8 nm/px) from OpenOrganelle **`jrc_hela-2`**, a Janelia eFIB-SEM volume of a HeLa cell
([Heinrich et al. 2021, *Nature* 599:141](https://doi.org/10.1038/s41586-021-03977-3);
portal: [openorganelle.janelia.org](https://openorganelle.janelia.org); raw data in the public
`janelia-cosem-datasets` S3 bucket).
- **A:** cytoplasm, with a large area of resin below the cell.
- **B:** across the nucleus.

Exact coordinates are in [outputs/fibsem/crops.json](outputs/fibsem/crops.json).
⚠️ *License not confirmed:* a third-party mirror describes OpenOrganelle data as CC-BY-4.0,
but neither the bucket README nor a dataset page we could reach states a license. Check
before redistributing.

**Curtain strength is defined in-band.** Scaling stripes by the image mean or std doesn't
transfer across image types, because only the part of an image's variance inside the scorer's
frequency band (the R0..R1 annulus) competes with the stripes. An image dominated by smooth,
large-scale structure would make std-scaled stripes look far stronger than on FIB-SEM. White
noise is nearly all in band, so here the two scalings roughly agree: at 0.29 × std the stripes
carry 1.1 % of the noise's band energy vs 1.7–1.9 % of the FIB-SEM crops'. `test_fibsem.py`
sets strength as **in-band energy of the stripes ÷ in-band energy of the clean image**, with
levels 0 / 0.005 / 0.03 / 0.15.

| | Static noise | FIB-SEM A (cytoplasm + resin) | FIB-SEM B (nucleus) |
|---|---|---|---|
| Wedge ratio, 0 → 0.005 → 0.03 → 0.15 | 4.3 → 4.8 → 6.9 → 15.6 % | 5.5 → 6.0 → 8.1 → 17.1 % | 5.7 → 6.1 → 8.2 → 17.1 % |
| Curtain area, nothing added → 0.15 | 0.006 → 23.4 % | 26.0 → 47.4 % | 14.7 → 37.4 % |
| Flagged pixels inside the patch, nothing added → 0.15 (chance = 30 %) | 66 % of only 32 px → 96 % | 34 → 56 % | 24 → 64 % |
| All 4 scores strictly increasing, every seed | yes | yes | yes |

(Means over 3 stripe seeds; full table in
[outputs/fibsem/fibsem_vs_noise_scores.csv](outputs/fibsem/fibsem_vs_noise_scores.csv).)

- **With strength defined in-band, the wedge ratio responds almost identically on all three
  images** (+11.2 points on noise, +11.5 on A, +11.4 on B). That makes it the most
  transferable of the four scores. FIB-SEM's clean floor sits ~1.2–1.3 points above noise's.
- **Real image content creates false alarms that noise does not.** Clean FIB-SEM already
  flags 15–26 % of pixels, against 0.005 % for noise. The resin in crop A is flagged heavily
  (see the overlays).
- **Localisation is near-perfect on noise and partial on FIB-SEM.** On noise, 96–100 % of
  flagged pixels fall inside the patch once curtains are added. On FIB-SEM, the patch starts
  near its chance share (24–34 %, chance 30 %) and rises by +40 points on the nucleus (B) and
  +22 on crop A. The resin in A, outside the patch, stays heavily flagged throughout.
- **Possible native curtaining.** [outputs/fibsem/native_anisotropy.csv](outputs/fibsem/native_anisotropy.csv)
  compares how much column means vary with how much row means vary, after removing slow
  trends. Isotropic texture gives ≈ 1; vertical streaks inflate the column means.
  - Resin in A: 1.94.
  - Nucleus in B: 2.23.
  - Cytoplasm in A: 0.99.

  This fits faint native vertical streaks in the resin and nucleus. It is not confirmed by
  eye, and a scan artifact could also cause it. If it is real, the "clean" FIB-SEM baselines
  above already include some curtaining.

Plots: [outputs/fibsem/fibsem_vs_noise_scores.png](outputs/fibsem/fibsem_vs_noise_scores.png),
[outputs/fibsem/fibsem_vs_noise_overlays.png](outputs/fibsem/fibsem_vs_noise_overlays.png);
crop previews [hela_A_cyto.png](outputs/fibsem/hela_A_cyto.png),
[hela_B_nucleus.png](outputs/fibsem/hela_B_nucleus.png).

## Findings that matter for real-time QC

1. **On a clean background the curtain mask works; on real content it is not a curtain
   detector yet.**
   - On noise, the mask is essentially empty when clean (0.005 %), and at 0.05 × mean and
     above, 99–100 % of flagged pixels sit inside the injected patch.
   - On real FIB-SEM, 15–26 % of pixels are flagged with nothing added, and the patch only
     gets 56–64 % of flagged pixels at the top level. The curtain fraction is curtain RMS ÷
     local texture RMS, so it inflates wherever texture is low or column-coherent (resin).
   - Not verified: how much the missing FFT window (edge wrap-around puts energy on the
     horizontal axis) adds to the FIB-SEM baseline.
   - Practical reading: use **wedge_energy_ratio** and the **change from a clean baseline**,
     not the absolute area %. The ratio sits near the isotropic floor (4.3 % on noise,
     5.5–5.7 % on FIB-SEM) when clean and shows the clearest dose-response. Calibrate the area
     threshold on real FIB-SEM.
2. **Sensitivity to faint curtains is weak.** At 0.02 × mean (stripe std 8 % of the noise
   std), the wedge ratio moves only 4.35 → 4.44 % and the mask flags nothing. On FIB-SEM, stripes
   holding 0.5 % of the band energy move the ratio by only ~0.4–0.5 points. Detecting faint
   curtains will probably need per-site baselines or frame-to-frame deltas.
3. **Sharpness.**
   - Tenengrad behaves as expected and is very steep on noise (−45 % at σ=0.5, −99.9 % at
     σ=4), because white noise is all fine detail.
   - Tenengrad also grows with contrast² and with noise, so on real data a noisier frame can
     look "sharper". Read it alongside contrast.
4. **Contrast.**
   - On symmetric noise all three metrics are proportional to k: RMS CV exactly, staining
     exactly, Michelson to within 0.3 %. That is expected: scaling about the mean keeps
     p1 + p99 and the denominators near 2 × mean.
   - Real images with skewed histograms will not behave this proportionally for Michelson
     and staining contrast. That has not been tested here.

## Caveats

- Synthetic curtains are idealised: perfectly vertical, a stationary profile, additive.
  Real curtains are wavy, tilted, and change in amplitude down the column.
- Static noise is a best case: no structure, no false alarms, a symmetric histogram. Treat its
  numbers as the clean-background reference and the directions as the result. The FIB-SEM
  comparison covers curtaining only, on two crops of a single slice from one dataset;
  sharpness and contrast have not been run on real data.
- The contrast sweep covers **reduction only** (k ≤ 1). Scaling up about the mean drives
  the noise negative (mean ≈ 128, min 1), which breaks Michelson and staining contrast.
- Pins: [requirements.txt](requirements.txt) pins only the subset of the repo's
  `requirements.txt` that this code imports. That is numpy, scipy, scikit-image, matplotlib,
  tifffile and pandas, each meeting its floor, plus pytest. jupyterlab and napari are left
  out on purpose.
