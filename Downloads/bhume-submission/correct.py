#!/usr/bin/env python3
"""
BhuMe Boundary Corrector  ·  Gold-tier method
==============================================

Core idea
---------
The drift is mostly a coherent per-village offset.  We anchor on example truths
then refine per-plot with image cross-correlation weighted by a Gaussian prior
around the anchor.  The prior is the crucial stabiliser: it prevents lock-on to
spurious edges from neighbouring plots.  The target edge image blends the
satellite Sobel edges with the pre-computed boundaries.tif to handle plots where
vegetation mutes the Sobel signal.

Pipeline
--------
1.  Anchor shift from example truths (median centroid delta in UTM).
2.  Per-plot two-stage xcorr with Gaussian anchor prior (σ = 22 m):
      Stage 1 coarse  4 m step  ±40 m
      Stage 2 fine    1 m step  ±8 m around coarse peak
    Target = 0.4 × Sobel(imagery)  +  0.6 × boundaries.tif
3.  Boundary improvement gate: if the corrected outline aligns LESS with the
    boundary raster than the original position, penalise confidence heavily.
    This catches near-correct plots that xcorr cannot improve.
4.  Area plausibility: drawn/recorded ratio far from 1.0 → structural mismatch.
5.  Spatial coherence smoothing with confident neighbours.
6.  Calibrated confidence → flag if below threshold.

Usage
-----
    python correct.py data/34855_vadnerbhairav_chandavad_nashik
    python correct.py data/12429_malatavadi_chandgad_kolhapur
    python correct.py <village_dir> [--out predictions.geojson] [--quiet]
"""

from __future__ import annotations
import argparse, math, statistics, sys, warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize as rio_rasterize
from rasterio.windows import from_bounds
from scipy.ndimage import gaussian_filter, zoom
from shapely.affinity import translate
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shp_transform

warnings.filterwarnings("ignore")

# ─────────────── parameters ──────────────────────────────────────────────────
SEARCH_RADIUS_M  = 40.0   # coarse search half-width (m)
COARSE_STEP_M    = 4.0    # coarse grid step (m)
FINE_RADIUS_M    = 8.0    # fine refine radius (m)
FINE_STEP_M      = 1.0    # fine grid step (m)
PRIOR_SIGMA_M    = 22.0   # Gaussian prior σ (m)
PATCH_PAD_M      = 50.0   # imagery patch pad (m)
SYNTH_SIGMA      = 2.5    # synthetic edge blur (px)
BND_WEIGHT       = 0.60   # weight of boundaries.tif in target blend
BOUNDARY_THRESH  = 30     # boundary-raster "edge" threshold (0–255)
CONF_THRESHOLD   = 0.32   # below → flagged
AREA_RATIO_LO    = 0.40
AREA_RATIO_HI    = 2.60
N_NEIGHBOURS     = 12
SMOOTH_W         = 0.25
XCORR_HIGH       = 3.5
XCORR_LOW        = 1.25
# ─────────────────────────────────────────────────────────────────────────────

_T4_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

def _to_3857(g):
    return shp_transform(lambda xs,ys,z=None: _T4_3857.transform(xs,ys), g)

def _utm(lon): return f"EPSG:{32600 + int((lon+180)//6) + 1}"


def _read_patch(src, g3857, pad):
    l = g3857.bounds[0]-pad;  b = g3857.bounds[1]-pad
    r = g3857.bounds[2]+pad;  t = g3857.bounds[3]+pad
    dl,db,dr,dt = src.bounds
    l,b,r,t = max(l,dl),max(b,db),min(r,dr),min(t,dt)
    if r<=l or t<=b: return None,None
    w = from_bounds(l,b,r,t,transform=src.transform)
    return src.read(list(range(1,src.count+1)),window=w), src.window_transform(w)


def _synth_edge(g3857, tf, H, W):
    filled = rio_rasterize(
        [(mapping(g3857),1)], out_shape=(H,W), transform=tf, fill=0, dtype='uint8')
    edge = (np.abs(filled.astype(np.int16)-np.roll(filled,1,0)) +
            np.abs(filled.astype(np.int16)-np.roll(filled,1,1))).clip(0,1).astype(np.float32)
    return gaussian_filter(edge, SYNTH_SIGMA)


def _sobel(rgb):
    gray = rgb.mean(axis=0).astype(np.float32)
    gx = np.abs(np.diff(gray,axis=1,prepend=gray[:,:1]))
    gy = np.abs(np.diff(gray,axis=0,prepend=gray[:1,:]))
    mag = np.sqrt(gx**2+gy**2); mx=mag.max()
    return mag/mx if mx>0 else mag


def _make_target(img_arr, bnd_arr, H, W):
    ie = _sobel(img_arr)
    if bnd_arr is None: return ie
    bh,bw = bnd_arr.shape[1],bnd_arr.shape[2]
    if (bh,bw)!=(H,W):
        bnd = zoom(bnd_arr[0].astype(np.float32),(H/bh,W/bw))
    else:
        bnd = bnd_arr[0].astype(np.float32)
    bnd /= 255.0; mx=bnd.max()
    if mx>0: bnd/=mx
    return (1-BND_WEIGHT)*ie + BND_WEIGHT*bnd


def _two_stage_xcorr(synth, target, px, anchor_dx, anchor_dy):
    # Stage 1: coarse
    offs_c = np.arange(-SEARCH_RADIUS_M, SEARCH_RADIUS_M+COARSE_STEP_M, COARSE_STEP_M)
    best=-1e9; bdx=anchor_dx; bdy=anchor_dy; all_scores=[]
    for dy_d in offs_c:
        for dx_d in offs_c:
            dx_m=anchor_dx+dx_d; dy_m=anchor_dy+dy_d
            tdx=int(round(dx_m/px)); tdy=int(round(-dy_m/px))
            raw=float(np.dot(
                np.roll(np.roll(synth,tdy,0),tdx,1).ravel(), target.ravel()))
            dist=math.hypot(dx_d,dy_d)
            ws=raw*math.exp(-dist**2/(2*PRIOR_SIGMA_M**2))
            all_scores.append(ws)
            if ws>best: best=ws; bdx=dx_m; bdy=dy_m
    # Stage 2: fine
    offs_f = np.arange(-FINE_RADIUS_M, FINE_RADIUS_M+FINE_STEP_M, FINE_STEP_M)
    for dy_d in offs_f:
        for dx_d in offs_f:
            dx_m=bdx+dx_d; dy_m=bdy+dy_d
            tdx=int(round(dx_m/px)); tdy=int(round(-dy_m/px))
            raw=float(np.dot(
                np.roll(np.roll(synth,tdy,0),tdx,1).ravel(), target.ravel()))
            d_anch=math.hypot(dx_m-anchor_dx, dy_m-anchor_dy)
            ws=raw*math.exp(-d_anch**2/(2*PRIOR_SIGMA_M**2))
            all_scores.append(ws)
            if ws>best: best=ws; bdx=dx_m; bdy=dy_m
    mean_s=statistics.mean(all_scores) if all_scores else 1.0
    return bdx, bdy, (best/mean_s if mean_s>0 else 1.0)


def _bnd_score_raw(bnd_src, g3857):
    """Raw boundary overlap score for a given (already-shifted) geometry."""
    arr,tf = _read_patch(bnd_src, g3857, 5.0)
    if arr is None: return None
    H,W = arr.shape[1],arr.shape[2]
    outline = _synth_edge(g3857, tf, H, W)
    bnd = (arr[0]>BOUNDARY_THRESH).astype(np.float32)
    oc = outline.sum()
    return float(np.sum(outline*bnd)/oc) if oc>0 else None


def _area_ratio(row):
    rec=row.get("recorded_area_sqm"); pot=row.get("pot_kharaba_ha"); drw=row.get("map_area_sqm")
    if rec is None or drw is None or drw<=0: return None
    total=float(rec)
    try:
        if pot and not math.isnan(float(pot)): total+=float(pot)*10_000
    except (TypeError,ValueError): pass
    return float(drw)/total if total>0 else None


def _smooth(plots_utm, shifts, confs):
    centroids={pn: plots_utm.loc[pn,"geometry"].centroid
               for pn in shifts if pn in plots_utm.index}
    result={}
    for pn,(dx,dy) in shifts.items():
        if pn not in centroids: result[pn]=(dx,dy); continue
        c=centroids[pn]
        donors=[(opn,c.distance(oc)) for opn,oc in centroids.items()
                if opn!=pn and confs.get(opn,0)>CONF_THRESHOLD]
        donors.sort(key=lambda x:x[1])
        nbrs=donors[:N_NEIGHBOURS]
        if not nbrs: result[pn]=(dx,dy); continue
        ws=wdx=wdy=0.0
        for npn,dist in nbrs:
            w=confs.get(npn,0.5)/max(dist,1.0)
            ndx,ndy=shifts[npn]
            wdx+=w*ndx; wdy+=w*ndy; ws+=w
        if ws>0:
            result[pn]=((1-SMOOTH_W)*dx+SMOOTH_W*(wdx/ws),(1-SMOOTH_W)*dy+SMOOTH_W*(wdy/ws))
        else:
            result[pn]=(dx,dy)
    return result


def _xcorr_conf(peak_ratio):
    if peak_ratio>=XCORR_HIGH: return 0.90
    if peak_ratio>=XCORR_LOW:
        return 0.30+0.60*((peak_ratio-XCORR_LOW)/(XCORR_HIGH-XCORR_LOW))
    return 0.12


# ─────────────── village pipeline ────────────────────────────────────────────

def correct_village(village_dir, verbose=True):
    vdir = Path(village_dir)

    plots = gpd.read_file(vdir/"input.geojson")
    plots["plot_number"] = plots["plot_number"].astype(str)
    plots = plots.set_index("plot_number", drop=False)

    truths = None
    if (vdir/"example_truths.geojson").exists():
        truths = gpd.read_file(vdir/"example_truths.geojson")
        truths["plot_number"] = truths["plot_number"].astype(str)
        truths = truths.set_index("plot_number", drop=False)

    has_bnd = (vdir/"boundaries.tif").exists()
    utm     = _utm(plots.geometry.iloc[0].centroid.x)
    plots_u = plots.to_crs(utm)

    # ── Step 1: anchor ───────────────────────────────────────────────────────
    anchor_dx=anchor_dy=0.0
    if truths is not None:
        truths_u=truths.to_crs(utm); dxs,dys=[],[]
        for pn in truths.index:
            if pn in plots_u.index:
                o=plots_u.loc[pn,"geometry"].centroid; t=truths_u.loc[pn,"geometry"].centroid
                dxs.append(t.x-o.x); dys.append(t.y-o.y)
        if dxs:
            anchor_dx=statistics.median(dxs); anchor_dy=statistics.median(dys)
            if verbose:
                print(f"  Anchor dx={anchor_dx:.1f}m  dy={anchor_dy:.1f}m  "
                      f"(n={len(dxs)}, σ_dx={np.std(dxs):.1f} σ_dy={np.std(dys):.1f})")

    # ── Step 2: per-plot xcorr ───────────────────────────────────────────────
    raw_shifts:dict={}; raw_confs:dict={}; area_bad:set=set()

    if verbose: print(f"  Per-plot xcorr on {len(plots)} plots …")

    bnd_ctx = rasterio.open(vdir/"boundaries.tif") if has_bnd else None

    with rasterio.open(vdir/"imagery.tif") as img:
        px=img.res[0]

        for i,pn in enumerate(plots.index):
            if verbose and i%500==0: print(f"    {i}/{len(plots)} …")

            row=plots.loc[pn]; g4326=row.geometry; g3857=_to_3857(g4326)
            ratio=_area_ratio(row)
            if ratio is not None and not (AREA_RATIO_LO<=ratio<=AREA_RATIO_HI):
                area_bad.add(pn)

            arr,tf=_read_patch(img, g3857, PATCH_PAD_M)
            if arr is None:
                raw_shifts[pn]=(anchor_dx,anchor_dy); raw_confs[pn]=0.18; continue

            H,W=arr.shape[1],arr.shape[2]
            synth=_synth_edge(g3857, tf, H, W)
            bnd_arr,_=(_read_patch(bnd_ctx,g3857,PATCH_PAD_M) if bnd_ctx else (None,None))
            target=_make_target(arr, bnd_arr, H, W)

            try:
                dx_m,dy_m,peak_ratio=_two_stage_xcorr(synth, target, px, anchor_dx, anchor_dy)
            except Exception:
                dx_m,dy_m,peak_ratio=anchor_dx,anchor_dy,1.0

            raw_shifts[pn]=(dx_m,dy_m)
            xc=_xcorr_conf(peak_ratio)

            # boundary improvement gate
            bc=0.50
            if bnd_ctx is not None:
                try:
                    g_off_3857=g3857
                    if pn in plots_u.index:
                        g_sh_utm=translate(plots_u.loc[pn,"geometry"],dx_m,dy_m)
                        g_sh_4326=gpd.GeoSeries([g_sh_utm],crs=utm).to_crs("EPSG:4326").iloc[0]
                        g_sh_3857=_to_3857(g_sh_4326)
                        bs_off=_bnd_score_raw(bnd_ctx, g_off_3857)
                        bs_sh =_bnd_score_raw(bnd_ctx, g_sh_3857)
                        if bs_off is not None and bs_sh is not None:
                            if bs_sh < bs_off:
                                # correction moves outline AWAY from boundary edges — penalise
                                bc = min(0.25, bs_sh*2.5)
                            else:
                                bc = min(1.0, bs_sh*2.5)
                        elif bs_sh is not None:
                            bc = min(1.0, bs_sh*2.5)
                except Exception: pass

            ac=max(0.0,1.0-abs(ratio-1.0)) if ratio is not None else 0.50

            delta=math.hypot(dx_m-anchor_dx, dy_m-anchor_dy)
            if delta<1.5:
                conf=0.30*xc+0.40*bc+0.30*ac
            else:
                conf=0.50*xc+0.30*bc+0.20*ac

            raw_confs[pn]=float(np.clip(conf, 0.05, 0.95))

    if bnd_ctx is not None: bnd_ctx.close()

    # ── Step 3: spatial smoothing ────────────────────────────────────────────
    if verbose: print("  Spatial coherence smoothing …")
    smoothed=_smooth(plots_u, raw_shifts, raw_confs)

    # ── Step 4: output ───────────────────────────────────────────────────────
    records=[]
    for pn in plots.index:
        row=plots.loc[pn]; dx,dy=smoothed.get(pn,(anchor_dx,anchor_dy))
        conf=raw_confs.get(pn,0.28); ratio=_area_ratio(row)

        if pn in area_bad:
            records.append(dict(
                plot_number=str(pn), status="flagged", confidence=None,
                method_note=(f"area_ratio={ratio:.2f} outside [{AREA_RATIO_LO},{AREA_RATIO_HI}]; "
                             "drawn shape and recorded area structurally disagree"),
                geometry=row.geometry))
        elif conf<CONF_THRESHOLD:
            records.append(dict(
                plot_number=str(pn), status="flagged", confidence=None,
                method_note=(f"conf={conf:.2f}<{CONF_THRESHOLD}; "
                             "weak edge signal, boundary regression, or ambiguous imagery"),
                geometry=row.geometry))
        else:
            if pn in plots_u.index:
                g_out=gpd.GeoSeries([translate(plots_u.loc[pn,"geometry"],dx,dy)],crs=utm)\
                         .to_crs("EPSG:4326").iloc[0]
            else:
                g_out=row.geometry
            records.append(dict(
                plot_number=str(pn), status="corrected", confidence=round(conf,3),
                method_note=(f"2-stage xcorr+prior dx={dx:.1f}m dy={dy:.1f}m | "
                             f"anchor={anchor_dx:.1f},{anchor_dy:.1f}m | conf={conf:.2f}"),
                geometry=g_out))

    return gpd.GeoDataFrame(records, crs="EPSG:4326")


def main():
    ap=argparse.ArgumentParser(description="BhuMe boundary corrector")
    ap.add_argument("village_dir")
    ap.add_argument("--out",default="predictions.geojson")
    ap.add_argument("--quiet",action="store_true")
    args=ap.parse_args()
    vdir=Path(args.village_dir)
    if not vdir.exists():
        print(f"ERROR: {vdir} not found",file=sys.stderr); sys.exit(1)
    verbose=not args.quiet
    if verbose: print(f"=== BhuMe corrector · {vdir.name} ===")
    preds=correct_village(vdir,verbose=verbose)
    out=vdir/args.out; out.write_text(preds.to_json())
    if verbose:
        nc=(preds["status"]=="corrected").sum(); nf=(preds["status"]=="flagged").sum()
        ac=preds.loc[preds["status"]=="corrected","confidence"].mean()
        print(f"\n→ {out}\n  corrected={nc}  flagged={nf}  avg_conf={ac:.3f}")

if __name__=="__main__":
    main()
