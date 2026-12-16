#! /usr/bin/env python3

##############################################################################
# 1st Necessary Modules
##############################################################################

import xarray as xr
import glob
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
import sys
sys.path.append('/home/aki/pyrtlib')
from pyrtlib.climatology import AtmosphericProfiles as atmp
from pyrtlib.tb_spectrum import TbCloudRTE
from pyrtlib.utils import ppmv2gkg, mr2rh
import shutil
import subprocess
import matplotlib.ticker as ticker
import matplotlib
from scipy.optimize import minimize_scalar
import warnings
from matplotlib import ticker

##############################################################################
# 2nd Params:
##############################################################################

matplotlib.use("Agg")
#first_col = np.arange(0, 360, 5)
#second_col = (first_col + 180) % 360
#azi_pairs = np.column_stack([first_col, second_col])
n_sigmas_rfi = 1.3
# HATPRO channel frequencies [GHz]: 7 K-band (water vapour) + 7 V-band (oxygen)
HATPRO_FREQS = np.array([22.24, 23.04, 23.84, 25.44, 26.24, 27.84, 31.40,
                         51.26, 52.28, 53.86, 54.94, 56.66, 57.30, 58.00])
ele_lowest = 4.

##############################################################################
# 3rd Argparse
##############################################################################

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="This script derives the instrument tilt and direction from a NetCDF file of TBs of 360° Azimuth scans at scan frequency."
    )
    parser.add_argument(
        "--infile", "-i",
        type=str,
        # default=os.path.expanduser("~/PhD_data/scans/MWR_scans_JOYCE_Joyhat_202408_obs.nc"),
        # default=os.path.expanduser("~/PhD_data/scans/MWR_scans_sinthern_may26_obs.nc"),
        # default=os.path.expanduser("~/PhD_data/scans/MWR_scans_vettweiss_may26_obs.nc"),
        # default=os.path.expanduser("~/PhD_data/scans/MWR_scans_airport_may26_obs.nc"),
        # default=os.path.expanduser("~/PhD_data/scans/MWR_scans_RAO_Foghat_202105_08_obs.nc"),
        # default=os.path.expanduser("~/PhD_data/scans/MWR_scans_aachen_may26_obs.nc"),
        # default=os.path.expanduser("~/PhD_data/scans/MWR_scans_juelich_may26_obs.nc"),
        #default=os.path.expanduser("~/PhD_data/scans/MWR_scans_foghat_may26_obs.nc"),
        default="../temp/MWR_scans_resamp_temp_obs.nc",
        help="Input NetCDF file which is already resampled to scan frequency."
    )
    # ./derive_angle_and_direction_of_tilt.py --infile /home/aki/PhD_data/scans/MWR_scans_RAO_Foghat_202105_08.nc
    parser.add_argument(
        "--rttov", "-rt",
        type=str,
        default=os.path.expanduser("~/RTTOV-gb"),
        help="Runscript for RTTOV-gb."
    )
    return parser.parse_args()

##############################################################################
# 4th Functions
###############################################################################

def clausius_clapeyron_liq(temp_celsius):
    # Sättigungsdampfdruck für eine Temperatur in °C
    # es returned in Pa
    # https://en.wikipedia.org/wiki/Latent_heat - enthalpiewerte
    L = 2.5e6
    esl = 610.78 * np.exp(L / 462 * (1/273.15 - 1/(273.15+temp_celsius)))
    return esl

###############################################################################

def rh2ppmv(RH=70, abs_T=273.15+15, p=101325):
    es = clausius_clapeyron_liq(abs_T-273.15)
    e = es * RH / 100
    ppmv = 1000000*e / p
    return ppmv

###############################################################################

def get_TB_opposite_differences(ds, azi_pairs=None, i_elev=0):
    tb_da = ds["tb"].isel(elevation=i_elev).mean(dim="time")
    pair_labels = []
    dtbs = np.full((len(ds["azimuth"].values), 14), np.nan)
    
    n = len(ds["azimuth"])
    for i, azi in enumerate(ds["azimuth"].values):
        anti_index = (i + n // 2) % n       

        # Calculate TB difference for every pair of opposite angles:
        dtbs[i, :] =  tb_da.values[i,:]- tb_da.values[anti_index,:]        
        pair_labels.append(str(ds["azimuth"].values[i])+" - "+str(ds["azimuth"].values[anti_index]))
    
    return ds["azimuth"].values, dtbs, pair_labels

###############################################################################

def write1profile2str(t_array, ppmv_array,length_value,\
        p_array, liquid_array, height_in_km=0., deg_lat=50.,\
        zenith_angle=0., clear_sky_bool=True):
    string = ""
    
    if clear_sky_bool:
        liquid_array = np.array([0.]*len(liquid_array))
    
    for value in p_array:
        string+=f"{value:8.4f}\n"
    for value in t_array:
        string+=f"{value:6.3f}\n"
    for value in ppmv_array:
        string+=f"{value:9.4f}\n"
    for value in liquid_array:
        string+=f"{value:12.6E}\n"
    string+=f"{t_array[-1]:10.4f}{p_array[-1]:10.2f}\n"
    string+=f"{height_in_km:6.3f}{deg_lat:6.1f}\n"
    string+=f"{zenith_angle:6.4f}\n"
        
    return string
    
###############################################################################

def get_rttov_outputs(rttovgb_outfile=\
        "/home/aki/RTTOV-gb/rttov_test/test_example_k.1/output_example_k.dat.gfortran-openmp",\
                   n_azis=0,n_levels=0):
    
    tbs = np.full((n_azis,14), np.nan)
    
    switch = False
    tb_string = ""
    switch_count = 0

    file = open(rttovgb_outfile, "r")
    
    # Read in TBs: 
    for i, line in enumerate(file.readlines()):
            
        if "Profile      " in line:
            prof_idx=int(line.split(" ")[-1])-1
        
        if switch and switch_count<2:
            switch_count+= 1
            tb_string+= line
        elif "CALCULATED BRIGHTNESS TEMPERATURES (K):" in line:
            switch = True
        elif switch:
            switch = False
            liste = tb_string.split(" ")
            tbs_rs = [float(s.strip("\n")) for s in liste if s.strip() != ""]
            tb_string = ""
            switch_count = 0
            tbs[prof_idx,:] = np.array(tbs_rs)
            
    file.close()
    return tbs #, trans, trans_by_lev, jacs_by_lev

###############################################################################

def calc_TBs4_72_cases(args, angs=None, model="RTTOV-gb"):
    # Determine params:
    z, p, d, t, md = atmp.gl_atm(atm=1) # midlatitude summer!
    gkg = ppmv2gkg(md[:, atmp.H2O], atmp.H2O)
    rh = mr2rh(p, t, gkg)[0] / 100      

    if model=="RTTOV-gb":
        z_in = z*1000
        ppmv = np.full((len(rh)), np.nan)
        for i, rh1 in enumerate(rh):
            ppmv[i] = rh2ppmv(RH=rh1*100, abs_T=t[i], p=p[i]*100)

        # Processing for several angles:
        profiles = ""
        for ang in angs:
            profile1 = write1profile2str(t[::-1], ppmv[::-1],len(ppmv), p[::-1],\
                    np.array([0.]*len(ppmv)), height_in_km=z_in[1], deg_lat=50.,\
                zenith_angle=(90-ang), clear_sky_bool=True)
            profiles+=profile1

        # After loops - save results:
        dir_name = os.path.dirname(args.infile)
        outfile = os.path.expanduser("~/prof_plev.dat")
        out = open(outfile, "w")
        out.write(profiles)
        out.close()

        # Modify runscript copy prof_plev.dat and run RTTOV-gb:
        nlevels=len(ppmv)
        shutil.copy(outfile, args.rttov+"/rttov_test/test_example_k.1/")
        with open(args.rttov+"/rttov_test/run_apschera.sh", "r") as f:
            lines = f.readlines()
            # Zeile 30 (Index 29) ersetzen
        lines[28] = f"NPROF="+str(len(angs))+"\n"    
        lines[29] = f"NLEVELS={nlevels}\n"
        with open(args.rttov+"/rttov_test/run_apschera.sh", "w") as f:
            f.writelines(lines) 
        subprocess.run(["bash", args.rttov+"/rttov_test/run_apschera.sh",\
                "ARCH=gfortran-openmp"], cwd=args.rttov+"/rttov_test/") 

        # Read outputs:
        tbs = get_rttov_outputs(rttovgb_outfile=\
            args.rttov+"/rttov_test/test_example_k.1/output_example_k.dat.gfortran-openmp",\
            n_azis=len(angs),n_levels=nlevels)

    return tbs
            
###############################################################################

def calc_TB_diffs_360deg4tilt(azis,pair,args, ang0=30, tilt=0.5):

    # Calculate Tbs for all 72 Azimuths:
    angs = []
    for i, azi in enumerate(azis):
        grad = azi-pair[0]
        angs.append(ang0+tilt*np.cos(np.deg2rad(grad)))
    tbs = calc_TBs4_72_cases(args, angs=np.array(angs), model="RTTOV-gb")
    
    # Calculate Tb differences for all angle pairs:
    dtbs_mod = np.full((len(azis), 14), np.nan)
    n = len(azis)
    for i, azi in enumerate(azis):
        anti_index = (i + n // 2) % n
        dtbs_mod[i, :] =  tbs[i,:]- tbs[anti_index,:]    
        
    return dtbs_mod

###############################################################################

def calc_estimated_tilt(azis, dtbs, pair_labels, args, elevation=30,
                        azi_pairs=None, delta=0.1, chan_weights=None,
                        k_clip=3.0, max_drop_frac=0.2, n_iter=5,
                        tilt_max=3.0, refine=True, verbose=True):
    """
    Estimate instrument tilt from an azimuth scan.

    1) Linearised fit: for every pair the TB response to a small tilt (delta) is computed
       once; the best tilt per pair follows analytically (least-squares projection).
    2) Robust outlier removal: azimuths whose RMS residual exceeds median + k_clip*MAD
       are excluded, refit, repeat until stable (max. max_drop_frac of azimuths dropped).
    3) Optional nonlinear refinement of the tilt with the full model (bounded Brent)
       for the best pair and its neighbours.

    Returns: tilt [deg], angle_pair (element of azi_pairs), modelled dTBs (n_azi, n_chan)
             (+ keep mask per azimuth if return_keep=True)
    """
    dtbs = np.array(dtbs, dtype=float)          # copy: caller's array is not modified
    n_azi, n_chan = dtbs.shape
    n_pairs = len(azi_pairs)
    w = np.ones(n_chan) if chan_weights is None else np.asarray(chan_weights, float)
    w[9:] = 0.
    azis_arr = np.asarray(azis)

    def pair_coverage(mask, tag=""):
        """Print number of valid opposite pairs and how evenly their axes cover the circle."""
        half = n_azi // 2
        # a pair (i, i+180°) counts as valid if at least one of its two rows is kept
        pair_ok = mask[:half] | mask[half:2 * half]
        n_ok = int(pair_ok.sum())
        axes = np.sort(azis_arr[:half][pair_ok] % 180.0)            # pair axes on the 0–180° circle
        if n_ok >= 2:
            gaps = np.diff(np.r_[axes, axes[0] + 180.0])
            max_gap = float(gaps.max())
            # eigenvalue ratio of the cos/sin design: 1 = evenly distributed, 0 = all in one direction
            ph = np.deg2rad(azis_arr[mask])
            X = np.column_stack([np.cos(ph), np.sin(ph)])
            ev = np.linalg.eigvalsh(X.T @ X)
            cond = ev[0] / ev[1] if ev[1] > 0 else 0.0
        else:
            max_gap, cond = 180.0, 0.0
        flag = "  <- WARNING: uneven coverage" if (cond < 0.2 or max_gap > 60) else ""
        #if verbose:
        #    print(f"*** {tag}valid angle pairs: {n_ok} of {half} ({100 * n_ok / half:.0f} %), "
        #          f"largest gap between pair axes: {max_gap:.0f}°, "
        #          f"coverage ratio: {cond:.2f} (1 = even){flag}")
        return n_ok, max_gap, cond

    def label(i):
        if pair_labels is not None and len(pair_labels) == n_pairs:
            return pair_labels[i]
        return azi_pairs[i]

    def model(pair, tilt):
        return np.asarray(calc_TB_diffs_360deg4tilt(azis, pair, args,
                                                    ang0=elevation, tilt=tilt), float)

    # ------------------------------------------------------------------
    # 1) Linear responses: dTB(pair, tau) ~ m0 + tau * R[pair]
    # ------------------------------------------------------------------
    m0 = model(azi_pairs[0], 0.0)    # untilted model (if tilt=0 fails, use e.g. 1e-4)
    R = np.stack([(model(p, delta) - m0) / delta for p in azi_pairs])   # (n_pairs, n_azi, n_chan)

    def linear_fit(keep):
        y = np.where(keep[:, None], (dtbs - m0) * w, np.nan)
        taus = np.zeros(n_pairs)
        cost = np.full(n_pairs, np.inf)
        for i in range(n_pairs):
            x = R[i] * w
            ok = np.isfinite(x) & np.isfinite(y)
            if not ok.any() or np.sum(x[ok] ** 2) == 0:
                continue
            tau = np.clip(np.sum(x[ok] * y[ok]) / np.sum(x[ok] ** 2), 0.0, tilt_max)
            taus[i] = tau
            cost[i] = np.mean((y[ok] - tau * x[ok]) ** 2)
        return taus, cost

    # ------------------------------------------------------------------
    # 2) Iterative robust clipping of outlier azimuths
    # ------------------------------------------------------------------
    keep = np.isfinite(dtbs).any(axis=1)
    n_min = int(np.ceil((1 - max_drop_frac) * keep.sum()))
    n_ok, max_gap, cond = pair_coverage(keep, tag="before clipping: ")

    for it in range(n_iter):
        taus, cost = linear_fit(keep)
        i_best = int(np.argmin(cost))
        fit = m0 + taus[i_best] * R[i_best]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r_azi = np.sqrt(np.nanmean(((dtbs - fit) * w) ** 2, axis=1))
        valid = np.isfinite(r_azi)
        med = np.nanmedian(r_azi)
        mad = 1.4826 * np.nanmedian(np.abs(r_azi - med))

        new_keep = valid & (r_azi <= med + k_clip * mad) if mad > 0 else valid.copy()
        if new_keep.sum() < n_min:                       # cap number of dropped azimuths
            new_keep = np.zeros(n_azi, bool)
            new_keep[np.argsort(np.where(valid, r_azi, np.inf))[:n_min]] = True

        if verbose:
            print(f"*** iter {it}: pair={label(i_best)}, tilt(lin)={taus[i_best]:.3f}°, "
                  f"dropped azimuths: {azis_arr[~new_keep & valid]}")
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep

    taus, cost = linear_fit(keep)                        # final linear fit on final mask
    i_best = int(np.argmin(cost))
    tilt, i_pair = taus[i_best], i_best

    # ------------------------------------------------------------------
    # 3) Nonlinear refinement with the full model (best pair + neighbours)
    # ------------------------------------------------------------------
    if refine:
        mask = keep[:, None] & np.isfinite(dtbs)

        def cost_full(pair, tau):
            r = (dtbs - model(pair, tau)) * w
            return np.nanmean(r[mask] ** 2)

        best_cost = np.inf
        for i in range(max(0, i_best - 1), min(n_pairs, i_best + 2)):
            lo, hi = max(0.0, taus[i] - 0.3), min(tilt_max, taus[i] + 0.3)
            res = minimize_scalar(lambda t: cost_full(azi_pairs[i], t),
                                  bounds=(lo, hi), method="bounded",
                                  options={"xatol": 1e-3})
            if verbose:
                print(f"    refine pair={label(i)}: tilt={res.x:.3f}°, cost={res.fun:.4g}")
            if res.fun < best_cost:
                best_cost, tilt, i_pair = res.fun, res.x, i

    angle_pair = azi_pairs[i_pair]
    dtbs_mod = model(angle_pair, tilt)

    if verbose:
        print(f"*** Final: tilt={tilt:.3f}°, pair={label(i_pair)}, "
              f"used {keep.sum()}/{n_azi} azimuths")

    return tilt, angle_pair, dtbs_mod, n_ok, max_gap, cond

##############################################################################

FLAG_VARS = ["comb_flag", "obs_flag"]

def clear_dataset(ds0, flag_vars=FLAG_VARS, verbose=True):
    """Return a copy of ds0 where all numeric data variables are set to NaN
    wherever any flag in `flag_vars` is active (flag != 0).
    A flag is applied to a variable only if all flag dims are contained in the variable's dims."""
    ds = ds0.copy()

    # boolean "bad" masks; fillna(0) treats missing flag values as clean
    bad_masks = {}
    for f in flag_vars:
        if f not in ds0:
            print(f"  [clear_dataset] '{f}' not in dataset, skipped")
            continue
        bad_masks[f] = ds0[f].fillna(0) != 0       # robust for int, float and bool flags

    used = set()
    for var in ds.data_vars:
        if var in flag_vars:
            continue
        da = ds[var]
        if not np.issubdtype(da.dtype, np.number):  # skip bool, strings, datetimes
            continue

        mask = None
        for f, bad in bad_masks.items():
            if set(bad.dims) <= set(da.dims):
                mask = bad if mask is None else (mask | bad)
                used.add(f)
        if mask is None:
            continue

        ds[var] = da.where(~mask).transpose(*da.dims)
        if verbose:
            frac = float(mask.broadcast_like(da).mean())
            print(f"  [clear_dataset] {var:20s} {100 * frac:5.1f} % set to NaN")

    for f in set(bad_masks) - used:
        print(f"  [clear_dataset] WARNING: '{f}' {bad_masks[f].dims} matched no variable "
              f"- check dimension names!")
    return ds

##############################################################################

def plot_tilt_comparison(azis, dtbs, dtbs_mod, tilt, angle_pair,\
        save_path=os.path.expanduser("~/PhD_plots/tilts/02_tilts_QCgit/tilts_"),tag="",\
        elevation=90):

    grad  = azis
    theta = np.deg2rad(grad)
    short_tag = tag.split(".")[0]

    # ── Style ────────────────────────────────────────────────────────────────
    plt.rcParams.update({
        "font.family":      "serif",
        "font.serif":       ["Times New Roman", "DejaVu Serif"],
        "font.size":        13,
        "axes.linewidth":   1.2,
        "axes.spines.top":  False,
        "axes.spines.right":False,
        "xtick.direction":  "in",
        "ytick.direction":  "in",
        "xtick.major.size": 5,
        "ytick.major.size": 5,
        "legend.frameon":   True,
        "legend.framealpha":0.9,
        "legend.edgecolor": "0.7",
    })

    fig, ax = plt.subplots(figsize=(16, 9))

    # ── Data ─────────────────────────────────────────────────────────────────
    y_meas = np.nanmean(dtbs,     axis=1)   # (azimuth,)
    y_mod  = np.nanmean(dtbs_mod, axis=1)

    ax.plot(grad, y_meas,
            color="#1f4e79", lw=1.8, marker="o", ms=3.5,
            label="Observed TB difference")
    ax.plot(grad, y_mod,
            color="#c0392b", lw=2.0, ls="--",
            label=f"Modelled tilt signal ({tilt:.2f}°)")

    ax.axhline(0, color="0.4", lw=0.8, ls=":")

    # ── Axes ─────────────────────────────────────────────────────────────────
    ax.set_xlim(grad.min(), grad.max())
    ax.set_xlabel("Azimuth angle [°]", fontsize=14)
    ax.set_ylabel(r"Mean $\Delta T_\mathrm{B}$ [K]", fontsize=14)

    ax.set_xticks(grad[::5])
    ax.set_xticklabels(pair_labels[::5], rotation=45, ha='right', fontsize=10)

    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))

    # ── Annotations ──────────────────────────────────────────────────────────
    ax.set_title(
        f"Azimuthal brightness temperature differences and estimated instrument tilt ({short_tag} / elevation: {elevation}°)\n"
        f"Tilt magnitude: {tilt:.2f}°   |   "
        f"Identified tilt angles: {angle_pair[0]:.0f}° (high) to {angle_pair[1]:.0f}° (low) | Tilt axes: {(angle_pair[0]+90)%360}° - {(angle_pair[1]+90)%360}°",
        fontsize=13, pad=12, loc="left"
    )

    ax.legend(loc="upper right", fontsize=12)

    # ── Tilt-axis marker ─────────────────────────────────────────────────────
    for ang in angle_pair:
        ax.axvline(ang, color="#c0392b", lw=0.8, ls=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(save_path+"00"+short_tag+"_"+str(elevation)+".png",dpi=300,\
        bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}"+"00"+short_tag+"_"+str(elevation)+".png")

    ########
    # ══════════════════════════════════════════════════════════════════════════
    # 2nd plot: observed differences corrected by the modelled tilt signal
    # ══════════════════════════════════════════════════════════════════════════
    y_corr = np.nanmean(dtbs - dtbs_mod, axis=1)            # (azimuth,)

    rms_before = np.sqrt(np.nanmean(y_meas ** 2))
    rms_after  = np.sqrt(np.nanmean(y_corr ** 2))

    fig, ax = plt.subplots(figsize=(16, 9))

    ax.plot(grad, y_meas,
            color="#1f4e79", lw=1.2, marker="o", ms=2.5, alpha=0.35,
            label=f"Observed TB difference (RMS {rms_before:.2f} K)")
    ax.plot(grad, y_corr,
            color="#117a65", lw=1.8, marker="o", ms=3.5,
            label=f"Tilt-corrected TB difference (RMS {rms_after:.2f} K)")

    ax.axhline(0, color="0.4", lw=0.8, ls=":")

    # ── Axes ─────────────────────────────────────────────────────────────────
    ax.set_xlim(grad.min(), grad.max())
    ax.set_xlabel("Azimuth angle [°]", fontsize=14)
    ax.set_ylabel(r"Mean $\Delta T_\mathrm{B}$ [K]", fontsize=14)

    ax.set_xticks(grad[::5])
    ax.set_xticklabels(pair_labels[::5], rotation=45, ha='right', fontsize=10)

    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))

    # ── Annotations ──────────────────────────────────────────────────────────
    ax.set_title(
        f"Azimuthal brightness temperature differences after tilt correction ({short_tag} / elevation: {elevation}°)\n"
        f"Removed tilt signal: {tilt:.2f}°   |   "
        f"RMS reduced from {rms_before:.2f} K to {rms_after:.2f} K "
        f"({100 * (1 - rms_after / rms_before):.0f} %)",
        fontsize=13, pad=12, loc="left"
    )

    ax.legend(loc="upper right", fontsize=12)

    for ang in angle_pair:
        ax.axvline(ang, color="#c0392b", lw=0.8, ls=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(save_path+short_tag+"_"+str(elevation)+"_corr.png", dpi=300,\
        bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}"+short_tag+"_"+str(elevation)+"_corr.png")

##############################################################################
 
def _rms(x):
    """RMS ignoring NaNs; NaN if no valid value."""
    x = np.asarray(x, float)
    return np.sqrt(np.nanmean(x ** 2)) if np.isfinite(x).any() else np.nan
 
 
def _corr(a, b):
    """Pearson correlation of two series on their common valid points."""
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.nanstd(a[ok]) == 0 or np.nanstd(b[ok]) == 0:
        return np.nan
    return np.corrcoef(a[ok], b[ok])[0, 1]
 
 
def plot_tilt_comparison_channels(azis, dtbs, dtbs_mod, tilt, angle_pair,
        save_path=os.path.expanduser("~/PhD_plots/tilts/02_tilts_QCgit/tilts_"), tag="",
        elevation=90, pair_labels=None, freqs=HATPRO_FREQS, n_k=7):
    """
    Per-channel version of plot_tilt_comparison.
 
    Produces two multiplots (7 rows x 2 columns: K-band left, V-band right):
      1) observed TB differences vs. modelled tilt signal per channel
      2) observed vs. tilt-corrected TB differences per channel
 
    azis      : (n_azi,)          azimuth angles [deg]
    dtbs      : (n_azi, n_chan)   observed TB differences [K]
    dtbs_mod  : (n_azi, n_chan)   modelled tilt signal [K]
    pair_labels : tick labels per azimuth (optional; defaults to azimuth values)
    freqs     : channel frequencies [GHz] for the panel labels
    n_k       : number of K-band channels (first n_k columns of dtbs)
    """
    grad = np.asarray(azis, float)
    dtbs = np.asarray(dtbs, float)
    dtbs_mod = np.asarray(dtbs_mod, float)
    dtbs_corr = dtbs - dtbs_mod
    short_tag = tag.split(".")[0]
 
    n_chan = dtbs.shape[1]
    n_v = n_chan - n_k
    n_rows = max(n_k, n_v)
    has_freqs = freqs is not None and len(freqs) == n_chan
    freqs = np.asarray(freqs, float) if has_freqs else np.arange(n_chan, dtype=float)
    freq_unit = " GHz" if has_freqs else ""
 
    if pair_labels is None or len(pair_labels) != len(grad):
        pair_labels = [f"{a:.0f}" for a in grad]
 
    tilt_axes = f"{(angle_pair[0] + 90) % 360}° - {(angle_pair[1] + 90) % 360}°"
 
    # ── Style ────────────────────────────────────────────────────────────────
    plt.rcParams.update({
        "font.family":      "serif",
        "font.serif":       ["Times New Roman", "DejaVu Serif"],
        "font.size":        11,
        "axes.linewidth":   1.0,
        "axes.spines.top":  False,
        "axes.spines.right":False,
        "xtick.direction":  "in",
        "ytick.direction":  "in",
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "legend.frameon":   True,
        "legend.framealpha":0.9,
        "legend.edgecolor": "0.7",
    })
 
    def channel_axes(axes):
        """Yield (channel index, axis): K-band in left column, V-band in right column."""
        for c in range(n_chan):
            col, row = (0, c) if c < n_k else (1, c - n_k)
            yield c, axes[row, col]
 
    def setup_figure():
        fig, axes = plt.subplots(n_rows, 2, figsize=(16, 2.6 * n_rows),
                                 sharex=True, constrained_layout=True)
        axes = np.atleast_2d(axes)
        # hide unused panels if K and V have different channel numbers
        for col, n_used in ((0, n_k), (1, n_v)):
            for row in range(n_used, n_rows):
                axes[row, col].set_visible(False)
        axes[0, 0].set_title("K-band", fontsize=13, fontweight="bold")
        axes[0, 1].set_title("V-band", fontsize=13, fontweight="bold")
        return fig, axes
 
    def finish_axes(ax, c):
        ax.axhline(0, color="0.4", lw=0.8, ls=":")
        for ang in angle_pair:
            ax.axvline(ang, color="#c0392b", lw=0.8, ls=":", alpha=0.6)
        ax.set_xlim(grad.min(), grad.max())
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))
        ax.text(0.01, 0.95, f"{freqs[c]:.2f}{freq_unit}", transform=ax.transAxes,
                ha="left", va="top", fontsize=11, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
 
    def finish_figure(fig, axes, title, fname):
        # x ticks: shared, labels only on the lowest visible panel of each column
        for col, n_used in ((0, n_k), (1, n_v)):
            if n_used == 0:
                continue
            ax = axes[n_used - 1, col]
            ax.set_xticks(grad[::5])
            ax.set_xticklabels(pair_labels[::5], rotation=45, ha="right", fontsize=9)
            ax.tick_params(labelbottom=True)
        fig.supxlabel("Azimuth angle [°]", fontsize=13)
        fig.supylabel(r"$\Delta T_\mathrm{B}$ [K]", fontsize=13)
        fig.suptitle(title, fontsize=13, x=0.01, ha="left")
        fig.savefig(fname, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {fname}")
 
    # ══════════════════════════════════════════════════════════════════════════
    # 1st plot: observed differences vs. modelled tilt signal, per channel
    # ══════════════════════════════════════════════════════════════════════════
    fig, axes = setup_figure()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for c, ax in channel_axes(axes):
            r = _corr(dtbs[:, c], dtbs_mod[:, c])
            amp = 0.5 * (np.nanmax(dtbs_mod[:, c]) - np.nanmin(dtbs_mod[:, c])) \
                if np.isfinite(dtbs_mod[:, c]).any() else np.nan
 
            ax.plot(grad, dtbs[:, c], color="#1f4e79", lw=1.4, marker="o", ms=2.5,
                    label="Observed TB difference")
            ax.plot(grad, dtbs_mod[:, c], color="#c0392b", lw=1.6, ls="--",
                    label=f"Modelled tilt signal ({tilt:.2f}°)")
            ax.text(0.99, 0.95, f"r = {r:.2f}   |   model amp. {amp:.2f} K",
                    transform=ax.transAxes, ha="right", va="top", fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
            finish_axes(ax, c)
    axes[0, 0].legend(loc="lower left", fontsize=9)
 
    finish_figure(
        fig, axes,
        f"Azimuthal TB differences per channel and estimated instrument tilt "
        f"({short_tag} / elevation: {elevation}°)\n"
        f"Tilt magnitude: {tilt:.2f}°   |   Identified tilt angles: {angle_pair[0]:.0f}° (high) "
        f"to {angle_pair[1]:.0f}° (low)   |   Tilt axes: {tilt_axes}",
        save_path + short_tag + "_" + str(elevation) + "_channels.png")
 
    # ══════════════════════════════════════════════════════════════════════════
    # 2nd plot: observed vs. tilt-corrected differences, per channel
    # ══════════════════════════════════════════════════════════════════════════
    fig, axes = setup_figure()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for c, ax in channel_axes(axes):
            rms_b, rms_a = _rms(dtbs[:, c]), _rms(dtbs_corr[:, c])
            red = 100 * (1 - rms_a / rms_b) if rms_b > 0 else np.nan
 
            ax.plot(grad, dtbs[:, c], color="#1f4e79", lw=1.0, marker="o", ms=2.0,
                    alpha=0.35, label="Observed TB difference")
            ax.plot(grad, dtbs_corr[:, c], color="#117a65", lw=1.4, marker="o", ms=2.5,
                    label="Tilt-corrected TB difference")
            ax.text(0.99, 0.95, f"RMS {rms_b:.2f} → {rms_a:.2f} K ({red:.0f} %)",
                    transform=ax.transAxes, ha="right", va="top", fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
            finish_axes(ax, c)
    axes[0, 0].legend(loc="lower left", fontsize=9)
 
    rms_b_all, rms_a_all = _rms(dtbs), _rms(dtbs_corr)
    finish_figure(
        fig, axes,
        f"Azimuthal TB differences per channel after tilt correction "
        f"({short_tag} / elevation: {elevation}°)\n"
        f"Removed tilt signal: {tilt:.2f}°   |   RMS over all channels reduced from "
        f"{rms_b_all:.2f} K to {rms_a_all:.2f} K ({100 * (1 - rms_a_all / rms_b_all):.0f} %)",
        save_path + short_tag + "_" + str(elevation) + "_channels_corr.png")

##############################################################################

def derive_single_tilt(tilts, angle_pairs, ns_pairs, max_gaps, conds, azi_pairs):
    # Reduces tilts from different elevations to one tilt estimate:

    tilt = 0
    angle_pair = (np.nan, np.nan)
    tiltsum = 0
    div = 0.
    pairsum1 = 0.
    pairsum2 = 0.

    for i in range(len(tilts)):
        if conds[i]<0.5 or ns_pairs[i]<len(azi_pairs)/4 or max_gaps[i]>70:
            # print("Skipped tilt at Index: ", i)
            continue
        else: 
            tiltsum+=tilts[i]*ns_pairs[i]
            div += ns_pairs[i]
            pairsum1+= angle_pairs[i][0]*ns_pairs[i]
            pairsum2+= angle_pairs[i][1]*ns_pairs[i]

    if tiltsum >0:
        tilt = tiltsum / div
        angle_pair = [ pairsum1 / div, pairsum2 / div]

    #########################
    print("tilts: ", tilts)
    print("Retrieved tilt", tilt)
    print("angle_pairs: ", angle_pairs)
    print("Retrieved pair: ", angle_pair)
    
    #print("angle_pairs: ", angle_pairs)
    #print("ns_pairs: ", ns_pairs)
    #print("max_gaps: ", max_gaps)
    #print("conds: ", conds)
    #print("azi_pairs: ", azi_pairs)
    #print("len(azi_pairs)", len(azi_pairs))

    #tilts:  [np.float64(0.1284027560906164), np.float64(0.16511219604666216), np.float64(0.24544167062684522), np.float64(0.3960144544988104)]
    #angle_pairs:  [array([145., 325.]), array([145., 325.]), array([ 95., 275.]), array([ 85., 265.])]
    #ns_pairs:  [16, 12, 1, 1]
    #max_gaps:  [20.0, 50.0, 180.0, 180.0]
    #conds:  [np.float64(0.9180006431417418), np.float64(0.5495279724916105), 0.0, 0.0]

    ###############

    return tilt, angle_pair
'''
###############################################################################
# Tilt result + RTTOV-gb model curve TB(elevation) for the per-sample correction in 04
###############################################################################

def make_elevation_grid(ele_min=4.0, ele_max=90.0):
    """Fine elevation grid: dense at low elevations, where TB changes fast."""
    return np.unique(np.round(np.r_[np.arange(ele_min, 10.0, 0.05),
                                    np.arange(max(10.0, ele_min), 30.0, 0.1),
                                    np.arange(max(30.0, ele_min), ele_max + 1e-3, 0.5)], 3))

def calc_tb_elevation_curve(args, ele_min=4.0, chunk=36, min_valid=10, verbose=True):
    """
    Clear-sky TB(elevation) with RTTOV-gb on a fine grid, run in small chunks
    (large runs returned incomplete output). Returns (ele_fine, tbs_fine[n_ele, 14]).
    """
    ele_fine = make_elevation_grid(ele_min)
    tbs_list = []
    for i in range(0, len(ele_fine), chunk):
        angs = ele_fine[i:i + chunk]
        t = calc_TBs4_72_cases(args, angs=angs)
        bad = ~np.isfinite(t).all(axis=1)
        if bad.any():
            print(f"  WARNING RTTOV-gb: {bad.sum()} of {len(t)} profiles missing at elevations {angs[bad]}")
        tbs_list.append(t)
    tbs_fine = np.vstack(tbs_list)

    good = np.isfinite(tbs_fine).all(axis=1)
    if verbose:
        print(f"  RTTOV-gb model curve: {good.sum()} of {len(ele_fine)} elevations valid "
              f"({ele_fine.min():g}–{ele_fine.max():g}°, {int(np.ceil(len(ele_fine) / chunk))} runs)")
    if good.sum() < min_valid:
        raise RuntimeError(f"RTTOV-gb model curve: only {good.sum()} valid elevations – check RTTOV output.")
    return ele_fine, tbs_fine


def add_tilt_to_dataset(ds, tilt, angle_pair, ele_fine, tbs_fine):
    """Write tilt_angle, tilt_azimuth (time_t) and the model curve tb_model_ele into ds."""
    time_t0 = ds["time"].mean().values
    ds["tilt_angle"] = xr.DataArray(
        np.array([tilt], dtype="float32"),
        dims=["time_t"],
        coords={"time_t": np.array([time_t0], dtype="datetime64[ns]")},
        attrs={"long_name": "instrument tilt angle (magnitude of elevation offset)",
               "units": "degree",
               "comment": "Weighted vector mean over the azimuth-scan elevations; "
                          "elevation offset = tilt_angle * cos(azimuth - tilt_azimuth)"})
    ds["time_t"].attrs = {"long_name": "mean time of all scans used for the tilt estimate"}
    ds["tilt_azimuth"] = xr.DataArray(
        np.asarray(angle_pair, dtype="float32").reshape(1, 2),
        dims=["time_t", "tilt_side"],
        coords={"time_t": ds["time_t"],
                "tilt_side": ["max_positive_elevation_offset", "max_negative_elevation_offset"]},
        attrs={"long_name": "azimuth of maximum positive / negative elevation offset",
               "units": "degree",
               "comment": "clockwise from north; positive elevation offset -> negative TB offset"})
    ds["tb_model_ele"] = xr.DataArray(
        tbs_fine.astype("float32"),
        dims=["ele_model", "N_Channels"],
        coords={"ele_model": ele_fine, "N_Channels": ds["N_Channels"]},
        attrs={"long_name": "modelled clear-sky TB as a function of elevation (RTTOV-gb)",
               "units": "K",
               "comment": "Tilt correction of the raw data in 04: corr = TB_model(ele) - "
                          "TB_model(ele + tilt_angle*cos(azi - tilt_azimuth)); NaN = RTTOV failed"})
    return ds

def derive_tilt_and_model_curve(ds, args, tilts, angle_pairs, ns_pairs, max_gaps, conds, azi_pairs,
                                ele_lowest=4.2, tilt_margin=0.2, chunk=36, verbose=True):
    """
    1) one tilt from all azimuth-scan elevations (weighted vector mean),
    2) RTTOV-gb model curve TB(elevation), starting low enough for ele_lowest - tilt,
    3) write tilt_angle, tilt_azimuth, tb_model_ele into ds.
    ele_lowest: lowest elevation that occurs in the RAW files (BL scans), not only in the scan grid.
    """
    tilt, angle_pair = derive_single_tilt(tilts, angle_pairs, ns_pairs, max_gaps, conds, azi_pairs)
    ele_min = max(1.0, round(ele_lowest - tilt - tilt_margin, 2))
    ele_fine, tbs_fine = calc_tb_elevation_curve(args, ele_min=ele_min, chunk=chunk, verbose=verbose)
    ds = add_tilt_to_dataset(ds, tilt, angle_pair, ele_fine, tbs_fine)
    return ds, tilt, angle_pair
'''
##############################################################################

def derive_tilt_correction_mask(tilt, angle_pair, azimuths, args):
    elevations = np.array([30.0, 19.2, 15.0, 14.4, 11.4, 10.0, 8.4,\
        6.6, 5.4, 5.0, 4.8, 4.2])
    corr_mask = np.full((len(elevations), len(azimuths),14), np.nan)

    for i_elev, elevation in enumerate(elevations):
        print("****************")
        print(i_elev, elevation)
        print("azimuths: ", azimuths)
        print("angle_pair: ", angle_pair)
        print("elevation: ", elevation)
        print("tilt: ", tilt)

#azimuths:  [  5.  15.  25.  35.  45.  55.  65.  75.  85.  95. 105. 115. 125. 135.
# 145. 155. 165. 175. 185. 195. 205. 215. 225. 235. 245. 255. 265. 275.
# 285. 295. 305. 315. 325. 335. 345. 355.]
#angle_pair:  [np.float64(145.0), np.float64(325.0)]
#elevation:  4.2
#tilt:  0.14413537321463601

 
        tb_diffs = calc_TB_diffs_360deg4tilt(azimuths, angle_pair, args, ang0=elevation, tilt=tilt) # azi x ch
        corr_mask[i_elev,:,:] = -tb_diffs/2

    return corr_mask, elevations, azimuths

##############################################################################

def check_func(dtbs, tilt_corr_mask, ele, elevations, azimuths):
    index = int(np.argmin(np.abs(ele - elevations)))

    plt.figure()
    plt.plot(azimuths, dtbs[:,5], label="TB diffs original")  
    plt.plot(azimuths, -2*tilt_corr_mask[index,:,5], label="detcted tilt")  
    plt.plot(azimuths, 2*tilt_corr_mask[index,:,5], label="correction mask")  
    plt.plot(azimuths, dtbs[:,5]+2*tilt_corr_mask[index,:,5], label="TB_Diffs corrected")  
    plt.axhline(0,color="black")
    plt.legend()
    plt.title("Checked at Ele: "+str(ele)+" and ch"+str(5))
    plt.savefig(os.path.expanduser("~/PhD_plots/tilts/02_tilts_QCgit/Teste_Maske.png"))
    plt.close()  
    
    return 0

##############################################################################
# 5th Main code:
##############################################################################

if __name__=="__main__":    
    args = parse_arguments()

    ds0 = xr.open_dataset(args.infile)

    tag=(args.infile).split("/")[-1]
    short_tag = tag.split(".")[0]
    dtbs_mod_all_elevs = np.full((len(ds0["elevation"]), len(ds0["azimuth"]),14), np.nan)
    tilts = []
    angle_pairs = []
    ns_pairs = []
    max_gaps = []
    conds = []

    # Apply Cloud, RFI and obstacle flags:
    ds = clear_dataset(ds0)

    # Derive azi_pairs:
    first_col = ds["azimuth"].values
    second_col = (first_col + 180) % 360
    azi_pairs = np.column_stack([first_col, second_col])
    
    ###
    # Tilt derivation:
    for i_elev, ele in enumerate(ds["elevation"].values):
        azis,dtbs, pair_labels = get_TB_opposite_differences(ds, i_elev=i_elev,\
            azi_pairs=azi_pairs)
        tilt, angle_pair, dtbs_mod, n_ok, max_gap, cond =\
            calc_estimated_tilt(azis,dtbs, pair_labels,\
            args, elevation=ds["elevation"].values[i_elev],azi_pairs=azi_pairs)

        
        ################
        if abs(ele-15)<0.1:
            dtbs_test = dtbs

        # Create a comparison plot: => def function
        plot_tilt_comparison(azis, dtbs, dtbs_mod, tilt, angle_pair,\
            tag=tag, elevation=ds["elevation"].values[i_elev])
        # Plot it also by channel:
        plot_tilt_comparison_channels(azis, dtbs, dtbs_mod, tilt, angle_pair,
            tag=tag, elevation=ds["elevation"].values[i_elev],pair_labels=pair_labels)

        # Datafile: => def function
        with open(os.path.expanduser("~/PhD_plots/tilts/tilt_detection_"+\
                short_tag+"_"+str(ele)+".txt"), "w") as f:
            f.writelines("Tilt: "+str(tilt)+"°\n") 
            f.writelines("Angle_pair: "+str(angle_pair)+"°\n")
        ################

        # Add this elevation to correction mask:
        dtbs_mod_all_elevs[i_elev,:,:] = -dtbs_mod
        tilts.append(tilt)
        angle_pairs.append(angle_pair)
        ns_pairs.append(n_ok)
        max_gaps.append(max_gap)
        conds.append(cond)

    ####
    # Estimate tilt from all azimuth scan elevations:
    tilt, angle_pair = derive_single_tilt(tilts, angle_pairs, ns_pairs, max_gaps, conds, azi_pairs)
    tilt_corr_mask, elevations, azimuths = derive_tilt_correction_mask(tilt, angle_pair, ds["azimuth"].values, args)

    check_func(dtbs_test , tilt_corr_mask, 15., elevations, azimuths)

    time_t0 = ds["time"].mean().values
    ds["tilt_angle"] = xr.DataArray(
        np.array([tilt], dtype="float32"),
        dims=["time_t"],
        coords={"time_t": np.array([time_t0], dtype="datetime64[ns]")},
        attrs={"long_name": "instrument tilt angle (magnitude of elevation offset)",
               "units": "degree",
               "comment": "Estimated from azimuth scans; elevation offset = "
                          "tilt_angle * cos(azimuth - tilt_azimuth)"}
    )
    ds["tilt_azimuth"] = xr.DataArray(
        np.asarray(angle_pair, dtype="float32").reshape(1, 2),
        dims=["time_t", "tilt_side"],
        coords={"time_t": ds["tilt_angle"]["time_t"],
                "tilt_side": ["max_positive_elevation_offset", "max_negative_elevation_offset"]},
        attrs={"long_name": "azimuth of maximum positive elevation offset (negative TB offset) / maximum negative elevation offset (positive TB offset)",
               "units": "degree",
               "comment": "clockwise from north"}
    )
    ds["tilt_corr"] = xr.DataArray(
        tilt_corr_mask.astype("float32"),                      
        dims=["corr_elevation", "azimuth", "N_Channels"],
        coords={
            "corr_elevation": elevations,
            "azimuth":        ds["azimuth"],
            "N_Channels":     ds["N_Channels"],
        },
        attrs={"long_name": "tilt correction for single TBs", "units": "K",
               "comment": "Add to tb to obtain tilt-corrected TBs: tb_corr = tb + tilt_corr(ele, azi); "
                          "0 at zenith"})
    ds["corr_elevation"].attrs = {"long_name": "elevations of the tilt correction table", "units": "degree"}


    # Estimate one tilt from all azimuth-scan elevations + model curve for 04:
    #ds, tilt, angle_pair = derive_tilt_and_model_curve(ds, args, tilts,\
    #    angle_pairs, ns_pairs, max_gaps, conds, azi_pairs, ele_lowest=4.2)
    '''
    tilt, angle_pair = derive_single_tilt(tilts,\
        angle_pairs, ns_pairs, max_gaps, conds, azi_pairs)
    ###
    # Add correction mask:
    ele_min = max(1.0, round(ele_lowest - tilt - tilt_margin, 2))
    ele_fine, tbs_fine = calc_tb_elevation_curve(args, ele_min=ele_min, chunk=chunk, verbose=verbose)
    ds = add_tilt_to_dataset(ds, tilt, angle_pair, ele_fine, tbs_fine)
    

    ####
    # ADDING CORRECTION:
    ds["tb_model_ele"] = xr.DataArray(
        tbs_fine.astype("float32"),
        dims=["ele_model", "N_Channels"],
        coords={"ele_model": ELE_FINE, "N_Channels": ds["N_Channels"]},
        attrs={"long_name": "modelled clear-sky TB as a function of elevation (RTTOV-gb)",
               "units": "K",
               "comment": "Used for the tilt correction of the raw data: "
                          "corr = TB_model(ele) - TB_model(ele + tilt_angle*cos(azi - tilt_azimuth))"})

    ########
    ds["tilt_corr"] = xr.DataArray(
        dtbs_mod_all_elevs,
        dims=["elevation", "azimuth", "N_Channels"],
        coords={
            "elevation":  ds["elevation"],
            "azimuth":    ds["azimuth"],
            "N_Channels":    ds["N_Channels"],
        },
        attrs={"long_name": "tilt correction", "units": "K",
               "comment": "Add this mask from TBs to receive tilt corrected values"}
    )
    tb_tilt_corr = ds["tb"].values + dtbs_mod_all_elevs            # (time, ele, azi, 14) + (ele, azi, 14)
    ds["tb_tilt_corr"] = xr.DataArray(
        tb_tilt_corr,
        dims=ds["tb"].dims, 
        coords=ds["tb"].coords,
        attrs={"long_name": "tilt correction", "units": "K",
               "comment": "Add this mask from TBs to receive tilt corrected values"}
    )  
    '''

    site_file = args.infile
    ds.to_netcdf(site_file.replace("_obs.nc", "_tiltcorr.nc"))
    ds.close()
    del ds

    ##############
    # 3. get another profile from a radiosonde instead of pure clim! => or mean profile of these TBs...
    # Understand current algorithm to find tilt :D






















