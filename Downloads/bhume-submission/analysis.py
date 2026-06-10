#!/usr/bin/env python3
"""
analysis.py  —  Exploratory analysis and diagnostics for BhuMe submission.

Run after correct.py has produced predictions.geojson for each village.

    python analysis.py

Prints per-plot diagnostics, score breakdown, and confidence calibration.
"""

import sys, math, statistics
sys.path.insert(0, '.')

import geopandas as gpd
import numpy as np

from bhume.io import load
from bhume.score import score


def iou(a, b):
    if a is None or b is None or a.is_empty or b.is_empty: return 0.0
    u = a.union(b).area
    return float(a.intersection(b).area / u) if u > 0 else 0.0


def analyse_village(ddir, label):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")

    v     = load(ddir)
    preds = gpd.read_file(f"{ddir}/predictions.geojson")
    preds["plot_number"] = preds["plot_number"].astype(str)
    preds = preds.set_index("plot_number", drop=False)

    sc = score(preds, v)
    print(sc)

    if v.example_truths is not None:
        print("\n--- Per example-truth plot ---")
        utm = f"EPSG:{32600 + int((v.plots.geometry.iloc[0].centroid.x + 180) // 6) + 1}"
        truths_u = v.example_truths.to_crs(utm)
        official_u = v.plots.to_crs(utm)
        preds_u    = preds.to_crs(utm)

        confs, ious = [], []
        for pn in v.example_truths.index:
            t  = truths_u.loc[pn, "geometry"]
            o  = official_u.loc[pn, "geometry"]
            p  = preds_u.loc[pn, "geometry"]
            io = iou(o, t)
            ip = iou(p, t)
            c  = preds.loc[pn, "confidence"]
            true_dx = t.centroid.x - o.centroid.x
            true_dy = t.centroid.y - o.centroid.y
            our_dx  = p.centroid.x - o.centroid.x
            our_dy  = p.centroid.y - o.centroid.y
            err     = math.hypot(our_dx - true_dx, our_dy - true_dy)
            confs.append(c); ious.append(ip)
            print(f"  plot {pn:6}  IoU off={io:.3f} → pred={ip:.3f} (+{ip-io:.3f})"
                  f"  shift_err={err:.1f}m  conf={c}")

        print(f"\n  Confidence range: {min(confs):.3f} – {max(confs):.3f}")
        print(f"  IoU range:        {min(ious):.3f} – {max(ious):.3f}")

    # Coverage stats
    n_corr = (preds["status"] == "corrected").sum()
    n_flag = (preds["status"] == "flagged").sum()
    print(f"\n--- Coverage ---")
    print(f"  Total plots: {len(preds)}")
    print(f"  Corrected:   {n_corr} ({100*n_corr/len(preds):.1f}%)")
    print(f"  Flagged:     {n_flag} ({100*n_flag/len(preds):.1f}%)")

    corr = preds[preds["status"] == "corrected"]
    if len(corr) > 0:
        print(f"\n--- Confidence distribution (corrected) ---")
        confs_all = corr["confidence"].dropna()
        print(f"  min={confs_all.min():.3f}  p25={np.percentile(confs_all,25):.3f}  "
              f"median={np.median(confs_all):.3f}  p75={np.percentile(confs_all,75):.3f}  "
              f"max={confs_all.max():.3f}")

    # Why plots were flagged
    flagged = preds[preds["status"] == "flagged"]
    if len(flagged) > 0:
        area_flags = flagged["method_note"].str.contains("area_ratio").sum()
        conf_flags = flagged["method_note"].str.contains("conf=").sum()
        print(f"\n--- Flagged breakdown ---")
        print(f"  Area mismatch: {area_flags}")
        print(f"  Low confidence: {conf_flags}")


if __name__ == "__main__":
    analyse_village("data/34855_vadnerbhairav_chandavad_nashik", "Vadnerbhairav · Nashik")
    analyse_village("data/12429_malatavadi_chandgad_kolhapur",   "Malatavadi · Kolhapur")
