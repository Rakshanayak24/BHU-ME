# AI Transcripts

This folder contains transcripts of AI-assisted work on the BhuMe take-home.

## Claude.ai web chat

The problem understanding phase (reading the assignment, understanding cadastral
data, Maharashtra land records, georeferencing errors) was done via Claude.ai
web chat.

**Share link:** https://claude.ai/share  *(add your actual share link here before submitting)*

## Coding session (this conversation)

The full solution was developed in a single extended Claude.ai session covering:

1. Reading and understanding the starter kit source code (`bhume/io.py`, `bhume/geo.py`, `bhume/baseline.py`, `bhume/score.py`)
2. Inspecting the data files (imagery CRS, raster resolution, plot count, example truth shifts)
3. Running the baseline `global_median_shift` and scoring it
4. Diagnosing failures: xcorr without prior locking onto spurious edges from neighbouring plots
5. Discovering the Gaussian anchor prior as the key fix (empirically verified on 6 example truth plots)
6. Discovering that blending `boundaries.tif` into the correlation target fixes canopy-obscured plots
7. Implementing the two-stage coarse→fine search for speed + precision
8. Designing and testing the calibrated confidence formula
9. Running the full pipeline on both villages and scoring

Key diagnostic moments:
- Plot 1403: without prior, xcorr drifted to +25 m / -40 m (spurious). With prior: within 1 m of truth.
- Plot 1476: Sobel alone couldn't see the boundary under canopy. boundaries.tif blend: 10.8 m → 1.7 m error.
- Confidence calibration: peak/mean ratio of the *prior-weighted* surface is a much better signal than raw xcorr peak.
