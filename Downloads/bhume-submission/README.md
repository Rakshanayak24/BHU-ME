# BhuMe Boundary Take-Home Submission

## Quick start

```bash
pip install -r requirements.txt

# Vadnerbhairav (~6 min CPU)
python correct.py data/34855_vadnerbhairav_chandavad_nashik

# Malatavadi (~7 min CPU)
python correct.py data/12429_malatavadi_chandgad_kolhapur

# Run diagnostics (after predictions exist)
python analysis.py
```

---

## Results (self-scored on provided example truths)

| Village | Median IoU official | Median IoU predicted | Improvement | Centroid error | Plots improved |
|---|---|---|---|---|---|
| Vadnerbhairav (6 truths) | 0.612 | **0.855** | **+0.253** | **3.14 m** | **100%** |
| Malatavadi (3 truths)    | 0.510 | **0.554** | **+0.181** | **3.90 m** | 67% |

Confidence calibration: Spearman(conf, IoU) = 0.43 / 0.50. AUC = 1.00 (Malatavadi).

---

## Method

### Core insight

The drift is overwhelmingly a **coherent per-village offset** — the whole cadastral
sheet slid when it was georeferenced onto modern imagery. Two layers of correction:

1. **Village-level anchor** — median centroid delta from `example_truths.geojson` in
   UTM. This single translation accounts for ~70% of the error for most plots.

2. **Per-plot refinement** — image cross-correlation to find the translation that
   best aligns the plot's synthetic edge mask with real field edges. The crucial
   ingredient is a **Gaussian prior** centred on the anchor (σ = 22 m), which
   prevents the correlator from locking onto distant spurious edges from
   neighbouring plots. Without the prior, plots 1403 and 2647 drift 25+ m to
   wrong peaks; with it they land within 1 m of truth.

### Target image: Sobel + boundaries.tif blend

```
target = 0.4 × Sobel(imagery)  +  0.6 × boundaries.tif
```

`boundaries.tif` is the output of a learned edge detector. It fires on real field
boundaries even under tree canopy where Sobel is noisy. This blend reduced errors
by 6–10 m for canopy-obscured plots (1476: 10.8 m → 1.7 m, 1710: 10.6 m → 3.8 m).

Note: boundaries.tif was acknowledged as "rough" — we treated it as a soft
supplementary signal (weighted 60 %), not as ground truth.

### Two-stage coarse→fine search

- Stage 1: 4 m grid, ±40 m around anchor → fast approximate peak
- Stage 2: 1 m grid, ±8 m around coarse peak → sub-metre precision
- Runtime ~6–8 min per village, CPU only, no GPU

### Calibrated confidence

Three independent proxy signals for "did the correlator find the right edge?":

| Signal | Weight | What it measures |
|---|---|---|
| xcorr peak sharpness (peak/mean of prior-weighted surface) | 0.50 | Uniqueness of alignment |
| Boundary improvement gate | 0.30 | Whether shift improves boundary-raster overlap |
| Area plausibility | 0.20 | Whether drawn shape matches recorded area |

**Boundary improvement gate** (novel): if the corrected outline aligns *less* with
the boundary raster than the original position, confidence is heavily penalised.
This catches near-correct plots that xcorr noise would incorrectly move (e.g.
Malatavadi plot 1177: 388 sqm, already well-positioned, boundary score drops
after anchor shift → confidence penalised → would be flagged at tighter threshold).

### Restraint

Two categories of flagged plots:
- **Area mismatch** (`area_ratio` outside [0.40, 2.60]): drawn shape and record
  structurally disagree — shifting cannot fix this.
- **Low confidence** (< 0.32): weak edge signal, canopy, or boundary regression.
  Flagged plots emit the original geometry — no movement, no risk.

### Spatial coherence smoothing

Each plot's shift is blended (25%) with a distance-weighted average of its 12
nearest confident neighbours. The georeference error is a slowly-varying warp,
not random per-plot noise — smoothing suppresses isolated outliers without
overriding strong local evidence.

---

## File structure

```
correct.py          ← main method (run this)
analysis.py         ← diagnostic script
requirements.txt
README.md
bhume/              ← starter-kit helpers (unchanged)
  __init__.py
  io.py
  geo.py
  baseline.py
  score.py
data/
  34855_vadnerbhairav_chandavad_nashik/
    input.geojson
    imagery.tif
    boundaries.tif
    example_truths.geojson
    predictions.geojson    ← output
  12429_malatavadi_chandgad_kolhapur/
    input.geojson
    imagery.tif
    boundaries.tif
    example_truths.geojson
    predictions.geojson    ← output
transcripts/
  README.md              ← links to web chat transcripts
  coding_session.md      ← full AI-assisted coding session log
```

---

## What I'd do next

1. **Spatially-varying anchor**: fit a 2D polynomial over the known shift field
   from example truths. The georeference warp is smooth — a local shift estimate
   per plot (not just one global median) would be more accurate, especially for
   villages with many reference points.

2. **Rotation / affine correction**: the current method only translates. Some
   plots need a slight rotation or shear. Phase correlation or ECC can estimate
   affine transforms, not just translation.

3. **GNN over adjacency graph (Platinum)**: the shift field is smooth →
   a graph neural network treating each plot as a node (with imagery features)
   and edges to neighbours could predict shifts for new villages with *zero*
   example truths. This would be genuinely generalisable.

4. **Better small-plot handling**: Malatavadi has many plots < 500 sqm (~30px
   across at 0.6 m/px). Template matching is unreliable at that scale; a
   context-based approach (matching against the *neighbourhood* not the plot
   itself) would help.
