#! /usr/bin/env python3

##############################################################################
# Tilt estimation by the first azimuthal harmonic (no RTM)
##############################################################################
#
# Physics: with tilt tau and direction phi0 the true elevation is
#     theta'(phi) = theta + tau * cos(phi - phi0)
# so the opposite-azimuth difference is (2nd order cancels exactly):
#     dTB(phi) = TB(phi) - TB(phi+180) = G(theta, c) * tau * cos(phi - phi0),
#     G = 2 * dTB/dtheta   [K/deg]
# Writing A = tau*cos(phi0), B = tau*sin(phi0) the model is LINEAR in (A, B):
#     dTB_ec(phi) = G_ec * (A cos(phi) + B sin(phi))
# -> one weighted least-squares fit over all elevations, channels and azimuths.
# G is taken from a slab model fitted to the azimuth-mean TBs of the scan file:
#     TB(theta) = T_cmb + (T_mr - T_cmb) * (1 - exp(-tau_z / sin(theta)))
##############################################################################

from scipy.optimize import curve_fit

T_CMB = 2.73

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

    print("Reading in RTTOV-gb output from: ", rttovgb_outfile)
    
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
    print("Finished reading RTTOV-gb output from: ", rttovgb_outfile)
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
    n = len(ds["azimuth"])
    for i, azi in enumerate(ds["azimuth"].values):
        anti_index = (i + n // 2) % n
        dtbs_mod[i, :] =  tbs[i,:]- tbs[anti_index,:]    
        
    return dtbs_mod

###############################################################################

def calc_estimated_tilt(azis, dtbs, pair_labels, args, elevation=30,
                        azi_pairs=None, delta=0.1, chan_weights=None,
                        k_clip=3.0, max_drop_frac=0.2, n_iter=5,
                        tilt_max=3.0, refine=True, return_keep=False, verbose=True):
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

    if return_keep:
        return tilt, angle_pair, dtbs_mod, keep
    return tilt, angle_pair, dtbs_mod

##############################################################################

FLAG_VARS = ["comb_flag", "obs_flag", "rfi_flag"]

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
        save_path=os.path.expanduser("~/PhD_plots/tilts/tilt_plot_"),tag="",\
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
        save_path=os.path.expanduser("~/PhD_plots/tilts/tilt_plot_"), tag="",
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

##############################################################################

###############################################################################
###############################################################################


def slab_tb(ele, tmr, tz):
    """Slab-model brightness temperature at elevation(s) ele [deg]."""
    m = 1.0 / np.sin(np.deg2rad(ele))
    return T_CMB + (tmr - T_CMB) * (1.0 - np.exp(-tz * m))


def slab_dtb_dele(ele, tmr, tz):
    """dTB/d(elevation) of the slab model [K/deg] (negative: TB decreases with elevation)."""
    th = np.deg2rad(ele)
    m = 1.0 / np.sin(th)
    return -(tmr - T_CMB) * tz * np.exp(-tz * m) * np.cos(th) / np.sin(th) ** 2 * np.pi / 180.0


def fit_slab(ele, tb, tmr_default=280.0):
    """Fit (T_mr, tau_z) of one channel to azimuth-mean TBs over elevation.
    >= 3 elevations: both parameters are fitted; fewer: T_mr fixed, tau_z fitted."""
    ele, tb = np.asarray(ele, float), np.asarray(tb, float)
    ok = np.isfinite(ele) & np.isfinite(tb) & (ele > 0)
    ele, tb = ele[ok], tb[ok]
    if ok.sum() == 0:
        return np.nan, np.nan
    if ok.sum() >= 3:
        try:
            p, _ = curve_fit(slab_tb, ele, tb, p0=(tmr_default, 0.1),
                             bounds=([150.0, 1e-5], [340.0, 50.0]), maxfev=10000)
            return float(p[0]), float(p[1])
        except Exception:
            pass
    tmr = max(tmr_default, np.nanmax(tb) + 1.0)
    frac = np.clip((tb - T_CMB) / (tmr - T_CMB), 1e-6, 1 - 1e-6)
    tz = np.nanmedian(-np.log(1.0 - frac) * np.sin(np.deg2rad(ele)))
    return float(tmr), float(tz)


def _harmonic_lsq(phi, y, G=None, w=None):
    """Weighted LSQ of y ~ G*(A cos phi + B sin phi). Returns A, B, residual sum, n."""
    G = np.ones_like(y) if G is None else G
    w = np.ones_like(y) if w is None else w
    ok = np.isfinite(y) & np.isfinite(G) & np.isfinite(w) & (w > 0)
    if ok.sum() < 3:
        return np.nan, np.nan, np.nan, int(ok.sum())
    x1, x2 = G[ok] * np.cos(phi[ok]), G[ok] * np.sin(phi[ok])
    ww, yy = w[ok], y[ok]
    M = np.array([[np.sum(ww * x1 * x1), np.sum(ww * x1 * x2)],
                  [np.sum(ww * x1 * x2), np.sum(ww * x2 * x2)]])
    v = np.array([np.sum(ww * x1 * yy), np.sum(ww * x2 * yy)])
    try:
        A, B = np.linalg.solve(M, v)
    except np.linalg.LinAlgError:
        return np.nan, np.nan, np.nan, int(ok.sum())
    res = yy - (A * x1 + B * x2)
    return A, B, float(np.sum(res ** 2)), int(ok.sum())


def _ab_to_tilt(A, B):
    """(A, B) -> tilt [deg] and angle_pair [azimuth of max. positive elevation offset, opposite]."""
    tau = float(np.hypot(A, B))
    phi0 = float(np.degrees(np.arctan2(B, A)) % 360.0)
    return tau, np.array([phi0, (phi0 + 180.0) % 360.0])


def calc_estimated_tilt_harmonic(ds, args=None, azi_pairs=None, chan_weights=None,
                                 min_free_frac=0.5, min_cond=0.2, zenith_min=89.0,
                                 k_clip=3.0, max_drop_frac=0.2, n_iter=5, tilt_max=3.0,
                                 sigma_floor=0.05, tmr_default=280.0, verbose=True):
    """
    Estimate instrument tilt from all azimuth scans of `ds` (tb: time, elevation, azimuth,
    channel; flagged values already NaN) with ONE fit of the first azimuthal harmonic over
    all elevations, channels and azimuths (no radiative transfer model).

    Elevation selection: an elevation enters the fit only if
      - >= min_free_frac of the opposite-azimuth pairs are valid (both azimuths free), and
      - the valid azimuths constrain both cos and sin (eigenvalue ratio >= min_cond).
    Weights: each (elevation, channel) by 1 / residual variance of its own harmonic fit, so
    elevations with large gain G = 2 dTB/dtheta and a clean sinusoid dominate (Fisher info).
    Robustness: iterative MAD clipping of outlier azimuths per elevation.

    Returns
      tilt        : tilt angle [deg]
      angle_pair  : [azimuth of max. positive elevation offset, opposite azimuth] [deg]
      dtbs_mod    : (n_ele, n_azi, n_chan) modelled opposite differences dTB for ALL
                    off-zenith elevations of the grid (0 at zenith); TB correction = -0.5*dtbs_mod
      diag        : dict with per-elevation diagnostics (see end of function)
      old         : results of the old RTTOV method per elevation (None if block removed)
    """
    ele = ds["elevation"].values.astype(float)
    azi = ds["azimuth"].values.astype(float)
    phi = np.deg2rad(azi)
    n_ele, n_azi = len(ele), len(azi)

    # opposite differences per elevation (same helper as before)
    dtbs_all, pair_labels = None, None
    for i_e in range(n_ele):
        _, d, labels = get_TB_opposite_differences(ds, i_elev=i_e, azi_pairs=azi_pairs)
        if dtbs_all is None:
            dtbs_all = np.full((n_ele,) + d.shape, np.nan)
            pair_labels = labels
        dtbs_all[i_e] = d
    n_chan = dtbs_all.shape[2]

    wc = np.ones(n_chan) if chan_weights is None else np.asarray(chan_weights, float).copy()
    if chan_weights is None:
        wc[9:] = 0.0                                   # opaque V-band channels: no tilt signal
    use_c = wc > 0

    # ── slab model per channel -> gain G(elevation, channel) ────────────────
    tb_mean = ds["tb"].mean("time").mean("azimuth").transpose("elevation", ...).values.astype(float)
    tmr, tz = np.full(n_chan, np.nan), np.full(n_chan, np.nan)
    for c in range(n_chan):
        tmr[c], tz[c] = fit_slab(ele, tb_mean[:, c], tmr_default=tmr_default)
    G = 2.0 * slab_dtb_dele(ele[:, None], tmr[None, :], tz[None, :])      # (n_ele, n_chan)
    G[ele >= zenith_min] = 0.0

    # ── elevation selection: coverage of valid opposite pairs ──────────────
    valid0 = np.isfinite(dtbs_all[:, :, use_c]).any(axis=2)              # (n_ele, n_azi)
    frac_free = valid0.mean(axis=1)
    cond = np.zeros(n_ele)
    for i_e in range(n_ele):
        v = valid0[i_e]
        if v.sum() >= 3:
            X = np.column_stack([np.cos(phi[v]), np.sin(phi[v])])
            ev = np.linalg.eigvalsh(X.T @ X)
            cond[i_e] = ev[0] / ev[1] if ev[1] > 0 else 0.0
    used = (ele < zenith_min) & (frac_free >= min_free_frac) & (cond >= min_cond) \
        & np.isfinite(G[:, use_c]).all(axis=1)
    if verbose:
        for i_e in range(n_ele):
            why = ("zenith" if ele[i_e] >= zenith_min else
                   f"free pairs {100 * frac_free[i_e]:.0f} % < {100 * min_free_frac:.0f} %"
                   if frac_free[i_e] < min_free_frac else
                   f"poor azimuth coverage (cond {cond[i_e]:.2f})" if cond[i_e] < min_cond else "")
            print(f"  elevation {ele[i_e]:5.1f}°: free pairs {100 * frac_free[i_e]:5.1f} %, "
                  f"cond {cond[i_e]:.2f} -> {'used' if used[i_e] else 'excluded (' + why + ')'}")
    if not used.any():
        raise RuntimeError("No elevation with enough free azimuth pairs for the tilt fit "
                           f"(>= {100 * min_free_frac:.0f} % required).")

    # ── iterative fit: per-(ele, chan) variance -> joint fit -> clipping ─────
    keep = valid0.copy()
    n_min = np.ceil((1 - max_drop_frac) * valid0.sum(axis=1)).astype(int)
    sigma2 = np.full((n_ele, n_chan), np.nan)
    for it in range(n_iter):
        for i_e in np.flatnonzero(used):
            for c in np.flatnonzero(use_c):
                y = np.where(keep[i_e], dtbs_all[i_e, :, c], np.nan)
                _, _, rss, n = _harmonic_lsq(phi, y)
                sigma2[i_e, c] = max(rss / max(n - 2, 1), sigma_floor ** 2) if n >= 3 else np.nan

        Y = np.where(keep[:, :, None], dtbs_all, np.nan)[used][:, :, use_c]          # (e, azi, c)
        Gu = np.broadcast_to(G[used][:, None, use_c], Y.shape)

        ####################
        # Weights put to same value for all elevations!
        # Wu = np.broadcast_to((wc[use_c] / sigma2[used][:, use_c])[:, None, :], Y.shape)
        # weights per (elevation, channel): channel weight / noise variance
        w_ec = wc[None, :] / sigma2                                          # (n_ele, n_chan)
        if True: # equal_ele_weight:
            # normalise each elevation's information (sum of G^2 * w over channels and kept azimuths)
            # -> every used elevation has the same influence on (A, B)
            info_e = np.nansum(G[:, use_c] ** 2 * w_ec[:, use_c], axis=1) * keep.sum(axis=1)
            w_ec = w_ec / np.where(info_e > 0, info_e, np.nan)[:, None]
        Wu = np.broadcast_to(w_ec[used][:, use_c][:, None, :], Y.shape)
        ################

        Pu = np.broadcast_to(phi[None, :, None], Y.shape)
        A, B, _, _ = _harmonic_lsq(Pu.ravel(), Y.ravel(), Gu.ravel(), Wu.ravel())

        model = G[:, None, :] * (A * np.cos(phi)[None, :, None] + B * np.sin(phi)[None, :, None])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            z2 = ((dtbs_all - model) ** 2 / sigma2[:, None, :])[:, :, use_c]
            r_azi = np.sqrt(np.nanmean(z2, axis=2))                                 # (n_ele, n_azi)
        new_keep = keep.copy()
        for i_e in np.flatnonzero(used):
            r = np.where(valid0[i_e], r_azi[i_e], np.nan)
            med = np.nanmedian(r)
            mad = 1.4826 * np.nanmedian(np.abs(r - med))
            k = valid0[i_e] & (r <= med + k_clip * mad) if mad > 0 else valid0[i_e].copy()
            if k.sum() < n_min[i_e]:
                k = np.zeros(n_azi, bool)
                k[np.argsort(np.where(valid0[i_e], r, np.inf))[:n_min[i_e]]] = True
            new_keep[i_e] = k
        tau_it, pair_it = _ab_to_tilt(A, B)
        if verbose:
            print(f"*** harmonic iter {it}: tilt={tau_it:.3f}°, direction={pair_it[0]:.1f}°, "
                  f"dropped azimuth samples: {int((valid0 & ~new_keep)[used].sum())}")
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep

    tilt, angle_pair = _ab_to_tilt(A, B)
    if tilt > tilt_max:
        print(f"  WARNING: tilt {tilt:.2f}° > tilt_max {tilt_max}° – check the data!")

    # ── per-elevation estimates (consistency check, not used for the result) ─
    tilt_ele, dir_ele, weight_ele = (np.full(n_ele, np.nan) for _ in range(3))
    rms_obs, rms_new = np.full(n_ele, np.nan), np.full(n_ele, np.nan)
    for i_e in range(n_ele):
        if ele[i_e] >= zenith_min or not np.isfinite(sigma2[i_e, use_c]).any():
            continue
        Y = np.where(keep[i_e][:, None], dtbs_all[i_e], np.nan)[:, use_c]
        Gi = np.broadcast_to(G[i_e, use_c][None, :], Y.shape)
        Wi = np.broadcast_to((wc[use_c] / sigma2[i_e, use_c])[None, :], Y.shape)
        Pi = np.broadcast_to(phi[:, None], Y.shape)
        a, b, _, _ = _harmonic_lsq(Pi.ravel(), Y.ravel(), Gi.ravel(), Wi.ravel())
        if np.isfinite(a):
            tilt_ele[i_e], p = _ab_to_tilt(a, b)
            dir_ele[i_e] = p[0]
        weight_ele[i_e] = np.nansum(G[i_e, use_c] ** 2 * wc[use_c] / sigma2[i_e, use_c]) \
            * keep[i_e].sum() if used[i_e] else 0.0
    weight_ele = weight_ele / np.nansum(weight_ele) if np.nansum(weight_ele) > 0 else weight_ele

    dtbs_mod = G[:, None, :] * (A * np.cos(phi)[None, :, None] + B * np.sin(phi)[None, :, None])
    dtbs_mod[ele >= zenith_min] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i_e in range(n_ele):
            o = dtbs_all[i_e][:, use_c]
            rms_obs[i_e] = np.sqrt(np.nanmean(o ** 2))
            rms_new[i_e] = np.sqrt(np.nanmean((o - dtbs_mod[i_e][:, use_c]) ** 2))

    if verbose:
        print(f"*** Harmonic final: tilt={tilt:.3f}°, direction (max. elevation)="
              f"{angle_pair[0]:.1f}°, opposite={angle_pair[1]:.1f}°, "
              f"elevations used: {ele[used].tolist()}")

    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
    # >>> OLD METHOD (RTTOV-gb, per elevation) – for comparison only.
    # >>> To remove: delete this block (and calc_estimated_tilt, calc_TB_diffs_360deg4tilt,
    # >>> calc_TBs4_72_cases, get_rttov_outputs, write1profile2str if unused elsewhere).
    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
    old = {"tilt": np.full(n_ele, np.nan), "angle_pair": np.full((n_ele, 2), np.nan),
           "dtbs_mod": np.full_like(dtbs_all, np.nan)}
    for i_e in range(n_ele):
        if ele[i_e] >= zenith_min or not np.isfinite(dtbs_all[i_e]).any():
            continue
        try:
            t_o, p_o, m_o = calc_estimated_tilt(azi, dtbs_all[i_e], pair_labels, args,
                                                elevation=ele[i_e], azi_pairs=azi_pairs,
                                                verbose=False)
            old["tilt"][i_e], old["angle_pair"][i_e], old["dtbs_mod"][i_e] = t_o, p_o, m_o
            if verbose:
                print(f"  [old RTTOV] elevation {ele[i_e]:5.1f}°: tilt={t_o:.3f}°, pair={p_o}")
        except Exception as e:
            print(f"  [old RTTOV] elevation {ele[i_e]:5.1f}° failed: {e}")
    # <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    # <<< END OF OLD METHOD
    # <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

    diag = {"elevation": ele, "azimuth": azi, "pair_labels": pair_labels,
            "dtbs": dtbs_all, "keep": keep, "valid": valid0, "used": used,
            "frac_free": frac_free, "cond": cond, "G": G, "sigma2": sigma2,
            "chan_weights": wc, "tb_mean": tb_mean, "tmr": tmr, "tz": tz,
            "tilt_ele": tilt_ele, "dir_ele": dir_ele, "weight_ele": weight_ele,
            "rms_obs": rms_obs, "rms_new": rms_new, "A": A, "B": B}
    return tilt, angle_pair, dtbs_mod, diag, old          # without old method: ..., diag


##############################################################################
'''
def plot_tilt_method_comparison(tilt, angle_pair, dtbs_mod, diag, old=None,
                                save_path=os.path.expanduser("~/PhD_plots/tilts/tilt_methods_"),
                                tag="", plot_chan=6, freqs=HATPRO_FREQS):
    """
    Diagnostic plots: new harmonic tilt fit vs. old RTTOV method.
      Figure 1 (summary): tilt and direction per elevation, RMS of opposite differences
        before/after correction, slab-model fit, slab gain vs. RTTOV gain, elevation weights.
      Figure 2 (curves): observed opposite differences vs. both models per elevation
        for channel `plot_chan`.
    """
    short_tag = tag.split(".")[0]
    ele, azi = diag["elevation"], diag["azimuth"]
    phi = np.deg2rad(azi)
    used, wc = diag["used"], diag["chan_weights"]
    use_c = wc > 0
    off = ele < 89.0
    x = np.arange(len(ele))
    xl = [f"{e:g}°" for e in ele]
    has_old = old is not None and np.isfinite(old["tilt"]).any()
    C_NEW, C_OLD, C_OBS = "#0072B2", "#D55E00", "0.35"

    plt.rcParams.update({"font.family": "serif", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})

    # old method: per-(ele, chan) gain implied by RTTOV (projection on tau*cos(phi - phi0))
    G_old = np.full_like(diag["G"], np.nan)
    rms_old = np.full(len(ele), np.nan)
    if has_old:
        for i_e in range(len(ele)):
            t_o, p_o = old["tilt"][i_e], old["angle_pair"][i_e, 0]
            if not np.isfinite(t_o):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                rms_old[i_e] = np.sqrt(np.nanmean((diag["dtbs"][i_e] - old["dtbs_mod"][i_e])[:, use_c] ** 2))
            if t_o < 0.02:
                continue
            u = t_o * np.cos(phi - np.deg2rad(p_o))
            for c in range(G_old.shape[1]):
                y = old["dtbs_mod"][i_e, :, c]
                ok = np.isfinite(y)
                if ok.sum() > 3:
                    G_old[i_e, c] = np.sum(y[ok] * u[ok]) / np.sum(u[ok] ** 2)

    fig, axs = plt.subplots(2, 3, figsize=(17, 9.5), constrained_layout=True)

    # (a) tilt per elevation
    ax = axs[0, 0]
    ax.axhline(tilt, color=C_NEW, lw=2, label=f"harmonic joint fit: {tilt:.3f}°")
    ax.scatter(x[used], diag["tilt_ele"][used], color=C_NEW, s=45, zorder=3, label="harmonic per elevation")
    ax.scatter(x[~used], diag["tilt_ele"][~used], facecolor="none", edgecolor=C_NEW, s=45, zorder=3,
               label="harmonic per elevation (excluded)")
    if has_old:
        ax.scatter(x, old["tilt"], marker="x", color=C_OLD, s=50, zorder=3, label="old RTTOV per elevation")
    ax.set(xticks=x, xticklabels=xl, xlabel="Elevation", ylabel="Tilt angle [°]", title="(a) Tilt angle")
    ax.legend(fontsize=8)

    # (b) direction per elevation
    ax = axs[0, 1]
    ax.axhline(angle_pair[0], color=C_NEW, lw=2, label=f"harmonic joint fit: {angle_pair[0]:.1f}°")
    ax.scatter(x[used], diag["dir_ele"][used], color=C_NEW, s=45, zorder=3)
    ax.scatter(x[~used], diag["dir_ele"][~used], facecolor="none", edgecolor=C_NEW, s=45, zorder=3)
    if has_old:
        ax.scatter(x, old["angle_pair"][:, 0], marker="x", color=C_OLD, s=50, zorder=3, label="old RTTOV")
    ax.set(xticks=x, xticklabels=xl, xlabel="Elevation", ylim=(0, 360), yticks=range(0, 361, 90),
           ylabel="Azimuth of max. elevation [°]", title="(b) Tilt direction")
    ax.legend(fontsize=8)

    # (c) RMS of opposite differences before / after correction
    ax = axs[0, 2]
    bw = 0.27
    ax.bar(x - bw, diag["rms_obs"], bw, color=C_OBS, label="observed")
    ax.bar(x, diag["rms_new"], bw, color=C_NEW, label="after harmonic model")
    if has_old:
        ax.bar(x + bw, rms_old, bw, color=C_OLD, label="after old RTTOV model")
    for i in np.flatnonzero(~used & off):
        ax.text(x[i], 0, "excl.", rotation=90, ha="center", va="bottom", fontsize=7)
    ax.set(xticks=x, xticklabels=xl, xlabel="Elevation", ylabel="RMS ΔTB [K] (fit channels)",
           title="(c) Residual opposite differences")
    ax.legend(fontsize=8)

    # (d) slab model fit
    ax = axs[1, 0]
    e_fine = np.linspace(max(np.nanmin(ele), 2.0), 90, 300)
    for c, col in zip([0, 3, 6, 7, 8], ["#000000", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"]):
        if c >= diag["tb_mean"].shape[1]:
            continue
        ax.scatter(ele, diag["tb_mean"][:, c], color=col, s=25, zorder=3)
        ax.plot(e_fine, slab_tb(e_fine, diag["tmr"][c], diag["tz"][c]), color=col, lw=1.2,
                label=f"{freqs[c]:.2f} GHz (T_mr {diag['tmr'][c]:.0f} K, τ_z {diag['tz'][c]:.3f})")
    ax.set(xscale="log", xlabel="Elevation [°]", ylabel="Azimuth-mean TB [K]",
           title="(d) Slab model fit (points: data)")
    ax.legend(fontsize=7)

    # (e) gain: slab vs RTTOV
    ax = axs[1, 1]
    if has_old and np.isfinite(G_old).any():
        sel = np.isfinite(G_old) & use_c[None, :] & off[:, None]
        sc = ax.scatter(diag["G"][sel], G_old[sel], c=np.broadcast_to(ele[:, None], G_old.shape)[sel],
                        cmap="viridis", s=25)
        lim = np.nanmax(np.abs(np.concatenate([diag["G"][sel], G_old[sel]]))) * 1.05
        ax.plot([-lim, 0], [-lim, 0], color="0.5", ls="--", lw=0.8)
        fig.colorbar(sc, ax=ax, label="Elevation [°]")
        ax.set(xlabel="G slab model = 2 dTB/dθ [K/°]", ylabel="G implied by RTTOV [K/°]",
               title="(e) Gain: slab model vs. RTTOV (1:1 dashed)")
    else:
        Gs = np.where(off[:, None], diag["G"], np.nan)
        im = ax.imshow(Gs.T, aspect="auto", cmap="viridis")
        fig.colorbar(im, ax=ax, label="G [K/°]")
        ax.set(xticks=x, xticklabels=xl, ylabel="Channel", title="(e) Slab gain G (no old results)")

    # (f) elevation weights and coverage
    ax = axs[1, 2]
    ax.bar(x, 100 * np.nan_to_num(diag["weight_ele"]), color=np.where(used, C_NEW, "0.8"))
    for i in range(len(ele)):
        if off[i]:
            ax.text(x[i], 100 * np.nan_to_num(diag["weight_ele"][i]) + 1,
                    f"{100 * diag['frac_free'][i]:.0f}%\nc={diag['cond'][i]:.2f}",
                    ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, max(100 * np.nanmax(np.nan_to_num(diag["weight_ele"])), 1) * 1.2)
    ax.set(xticks=x, xticklabels=xl, xlabel="Elevation", ylabel="Weight in joint fit [%]",
           title="(f) Elevation weights (text: free pairs, coverage cond.)")

    fig.suptitle(f"Tilt estimation: first harmonic (no RTM) vs. old RTTOV method – {short_tag}\n"
                 f"tilt {tilt:.3f}°, max. elevation at {angle_pair[0]:.1f}° azimuth", x=0.01, ha="left")
    fname = save_path + short_tag + "_summary.png"
    fig.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fname}")

    # ── Figure 2: curves per elevation ──────────────────────────────────────
    idx = [i for i in range(len(ele)) if off[i] and np.isfinite(diag["dtbs"][i, :, plot_chan]).any()]
    if not idx:
        return
    ncol = 2
    nrow = int(np.ceil(len(idx) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(15, 2.6 * nrow + 1), sharex=True,
                            squeeze=False, constrained_layout=True)
    for ax, i in zip(axs.flat, idx):
        y = diag["dtbs"][i, :, plot_chan]
        k = diag["keep"][i]
        ax.plot(azi[k], y[k], "o", ms=3, color=C_OBS, label="observed (used)")
        ax.plot(azi[~k], y[~k], "o", ms=4, mfc="none", color=C_OBS, label="observed (clipped / invalid)")
        ax.plot(azi, dtbs_mod[i, :, plot_chan], color=C_NEW, lw=1.8, label="harmonic model")
        if has_old:
            ax.plot(azi, old["dtbs_mod"][i, :, plot_chan], color=C_OLD, lw=1.4, ls="--", label="old RTTOV")
        ax.axhline(0, color="0.6", lw=0.7, ls=":")
        for a in angle_pair:
            ax.axvline(a, color=C_NEW, lw=0.7, ls=":")
        ax.set_title(f"{ele[i]:g}°  ({'used' if used[i] else 'excluded'}, "
                     f"free pairs {100 * diag['frac_free'][i]:.0f} %)", fontsize=9)
    for ax in axs.flat[len(idx):]:
        ax.set_visible(False)
    axs.flat[0].legend(fontsize=7)
    fig.supxlabel("Azimuth [°]")
    fig.supylabel(f"ΔTB opposite azimuths [K], {freqs[plot_chan]:.2f} GHz")
    fig.suptitle(f"Opposite-azimuth differences per elevation – {short_tag}", x=0.01, ha="left")
    fname = save_path + short_tag + "_curves.png"
    fig.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fname}")
'''
def plot_tilt_method_comparison(tilt, angle_pair, dtbs_mod, diag, old=None,
                                save_path=os.path.expanduser("~/PhD_plots/tilts/tilt_methods_"),
                                tag="", plot_chan=6, freqs=HATPRO_FREQS, ref_ele=None,
                                model_fn=None, min_pair_frac=0.5):
    """
    Fair comparison of tilt solutions: every candidate is ONE parameter set (tilt, direction)
    that is applied to ALL elevations, and its residuals are evaluated at every elevation.

    Candidates
      harmonic (slab G)    : joint harmonic fit, gains from the slab model (= dtbs_mod)
      harmonic (RTTOV G)   : same tilt/direction, but gains implied by RTTOV
                             -> separates "parameter estimate" from "gain model"
      old @ ref_ele        : old RTTOV estimate of ONE elevation, applied to all elevations
      old weighted mean    : vector mean of the old per-elevation estimates,
                             weight = healthy opposite pairs * R^2 of the per-elevation fit
      old own fit (ref.)   : old fit of each elevation with ITS OWN tilt/direction
                             (2 free parameters per elevation -> best case, not a fair competitor)

    ref_ele   : elevation [deg] whose old estimate is used for "old @ ref_ele"
                (None: the elevation with the highest weight of the weighted mean)
    model_fn  : optional callable model_fn(azi, angle_pair, ele, tilt) -> (n_azi, n_chan)
                opposite differences (e.g. calc_TB_diffs_360deg4tilt with RTTOV or LUT).
                None: linear approximation with the gains implied by the old RTTOV fits.
    """
    short_tag = tag.split(".")[0]
    ele, azi = diag["elevation"], diag["azimuth"]
    phi = np.deg2rad(azi)
    used, wc = diag["used"], diag["chan_weights"]
    use_c = wc > 0
    off = ele < 89.0
    valid = diag["valid"]
    dtbs = diag["dtbs"]
    n_ele = len(ele)
    x = np.arange(n_ele)
    xl = [f"{e:g}°\n{100 * f:.0f}%" for e, f in zip(ele, diag["frac_free"])]
    has_old = old is not None and np.isfinite(old["tilt"]).any()

    plt.rcParams.update({"font.family": "serif", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})

    def rms_per_ele(model):
        """RMS of (observed - model) per elevation over all valid azimuths and fit channels."""
        out = np.full(n_ele, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for i in range(n_ele):
                if not off[i]:
                    continue
                r = np.where(valid[i][:, None], dtbs[i] - model[i], np.nan)[:, use_c]
                out[i] = np.sqrt(np.nanmean(r ** 2))
        return out

    def lin_model(G, tau, phi0):
        m = G[:, None, :] * (tau * np.cos(phi - np.deg2rad(phi0)))[None, :, None]
        m[~off] = 0.0
        return m

    # ── gains implied by the old RTTOV fits (projection on tau*cos(phi - phi0)) ─
    G_old = np.full_like(diag["G"], np.nan)
    r2_old = np.full(n_ele, np.nan)
    if has_old:
        for i in range(n_ele):
            t_o, p_o = old["tilt"][i], old["angle_pair"][i, 0]
            if not (np.isfinite(t_o) and off[i]):
                continue
            ok = valid[i][:, None] & np.isfinite(dtbs[i]) & use_c[None, :]
            ss_tot = np.sum((dtbs[i] ** 2)[ok])
            r2_old[i] = max(0.0, 1 - np.sum(((dtbs[i] - old["dtbs_mod"][i]) ** 2)[ok]) / ss_tot) \
                if ss_tot > 0 else 0.0
            if t_o < 0.02:
                continue
            u = t_o * np.cos(phi - np.deg2rad(p_o))
            for c in range(G_old.shape[1]):
                y = old["dtbs_mod"][i, :, c]
                ok_c = np.isfinite(y)
                if ok_c.sum() > 3:
                    G_old[i, c] = np.sum(y[ok_c] * u[ok_c]) / np.sum(u[ok_c] ** 2)

    def old_model(tau, phi0):
        """Old (RTTOV) model for ONE parameter set at all elevations."""
        if model_fn is None:
            return lin_model(G_old, tau, phi0)
        m = np.zeros_like(dtbs)
        pair = np.array([phi0, (phi0 + 180) % 360])
        for i in np.flatnonzero(off):
            m[i] = model_fn(azi, pair, ele[i], tau)
        return m

    # ── candidates: one (tilt, direction) each, applied to all elevations ──────
    cands = {}                                     # name -> (tilt, direction, model, color, style)
    cands["harmonic (slab G)"] = (tilt, angle_pair[0], dtbs_mod, "#0072B2", "-")
    w_old = None
    if has_old:
        cands["harmonic (RTTOV G)"] = (tilt, angle_pair[0], old_model(tilt, angle_pair[0]), "#56B4E9", "-")

        # weighted vector mean of the old per-elevation estimates
        pairs_n = valid.sum(axis=1) / 2
        ok_e = off & np.isfinite(old["tilt"]) & (diag["frac_free"] >= min_pair_frac)
        w_old = np.where(ok_e, pairs_n * np.nan_to_num(r2_old), 0.0)
        if w_old.sum() > 0:
            w_old = w_old / w_old.sum()
            ph = np.deg2rad(old["angle_pair"][:, 0])
            A = np.nansum(w_old * old["tilt"] * np.cos(ph))
            B = np.nansum(w_old * old["tilt"] * np.sin(ph))
            t_m, p_m = float(np.hypot(A, B)), float(np.degrees(np.arctan2(B, A)) % 360)
            cands["old weighted mean"] = (t_m, p_m, old_model(t_m, p_m), "#009E73", "-")

        # old estimate of one reference elevation
        if ref_ele is None:
            i_ref = int(np.argmax(w_old)) if w_old.sum() > 0 else int(np.nanargmax(np.where(off, old["tilt"], -1)))
        else:
            i_ref = int(np.argmin(np.abs(ele - ref_ele)))
        t_r, p_r = old["tilt"][i_ref], old["angle_pair"][i_ref, 0]
        cands[f"old @ {ele[i_ref]:g}°"] = (t_r, p_r, old_model(t_r, p_r), "#D55E00", "-")

    rms = {k: rms_per_ele(v[2]) for k, v in cands.items()}
    rms_obs = rms_per_ele(np.zeros_like(dtbs))
    rms_own = rms_per_ele(old["dtbs_mod"]) if has_old else None
    sel = off & np.isfinite(rms_obs)                                   # elevations for the score
    score = {k: float(np.sqrt(np.nanmean(v[sel] ** 2))) for k, v in rms.items()}
    score_obs = float(np.sqrt(np.nanmean(rms_obs[sel] ** 2)))

    print("Fair comparison (one tilt/direction applied to all elevations):")
    print(f"  {'candidate':26s} {'tilt':>7s} {'dir':>7s} {'RMS all ele':>12s} {'reduction':>10s}")
    print(f"  {'observed (no correction)':26s} {'':>7s} {'':>7s} {score_obs:10.3f} K")
    for k, (t, p, *_ ) in cands.items():
        print(f"  {k:26s} {t:6.3f}° {p:6.1f}° {score[k]:10.3f} K {100 * (1 - score[k] / score_obs):8.0f} %")
    if has_old:
        print(f"  {'old own fit (reference)':26s} {'per ele':>7s} {'per ele':>7s} "
              f"{np.sqrt(np.nanmean(rms_own[sel] ** 2)):10.3f} K")

    # ── Figure 1: summary ───────────────────────────────────────────────────
    fig, axs = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)

    # (a) tilt per elevation + candidates
    ax = axs[0, 0]
    ax.scatter(x[used], diag["tilt_ele"][used], color="#0072B2", s=40, zorder=3, label="harmonic per elevation")
    ax.scatter(x[~used & off], diag["tilt_ele"][~used & off], facecolor="none", edgecolor="#0072B2", s=40,
               zorder=3, label="harmonic per elevation (excluded)")
    if has_old:
        ax.scatter(x, old["tilt"], marker="x", color="#D55E00", s=50, zorder=3, label="old RTTOV per elevation")
    for k, (t, p, _, col, ls) in cands.items():
        ax.axhline(t, color=col, lw=1.8, ls=ls, label=f"{k}: {t:.3f}°")
    ax.set(xticks=x, xticklabels=xl, ylabel="Tilt angle [°]", title="(a) Tilt angle")
    ax.legend(fontsize=7)

    # (b) direction per elevation + candidates
    ax = axs[0, 1]
    ax.scatter(x[used], diag["dir_ele"][used], color="#0072B2", s=40, zorder=3)
    ax.scatter(x[~used & off], diag["dir_ele"][~used & off], facecolor="none", edgecolor="#0072B2", s=40, zorder=3)
    if has_old:
        ax.scatter(x, old["angle_pair"][:, 0], marker="x", color="#D55E00", s=50, zorder=3)
    for k, (t, p, _, col, ls) in cands.items():
        ax.axhline(p, color=col, lw=1.8, ls=ls, label=f"{k}: {p:.1f}°")
    ax.set(xticks=x, xticklabels=xl, ylim=(0, 360), yticks=range(0, 361, 90),
           ylabel="Azimuth of max. elevation [°]", title="(b) Tilt direction")
    ax.legend(fontsize=7)

    # (c) residual RMS per elevation for every candidate (same parameters at all elevations)
    ax = axs[0, 2]
    names = ["observed"] + list(cands) + (["old own fit (ref.)"] if has_old else [])
    vals = [rms_obs] + [rms[k] for k in cands] + ([rms_own] if has_old else [])
    cols = ["0.4"] + [cands[k][3] for k in cands] + (["0.75"] if has_old else [])
    bw = 0.85 / len(names)
    for j, (n, v, c) in enumerate(zip(names, vals, cols)):
        ax.bar(x - 0.425 + (j + 0.5) * bw, v, bw, color=c, label=n,
               hatch="//" if n.startswith("old own") else None, edgecolor="white" if n.startswith("old own") else None)
    ax.set(xticks=x, xticklabels=xl, ylabel="RMS ΔTB residual [K] (fit channels)",
           title="(c) Residuals per elevation – each candidate applied to all elevations")
    ax.legend(fontsize=7)

    # (d) slab model fit
    ax = axs[1, 0]
    e_fine = np.linspace(max(np.nanmin(ele), 2.0), 90, 300)
    for c, col in zip([0, 3, 6, 7, 8], ["#000000", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"]):
        if c >= diag["tb_mean"].shape[1]:
            continue
        ax.scatter(ele, diag["tb_mean"][:, c], color=col, s=25, zorder=3)
        ax.plot(e_fine, slab_tb(e_fine, diag["tmr"][c], diag["tz"][c]), color=col, lw=1.2,
                label=f"{freqs[c]:.2f} GHz (T_mr {diag['tmr'][c]:.0f} K, τ_z {diag['tz'][c]:.3f})")
    ax.set(xscale="log", xlabel="Elevation [°]", ylabel="Azimuth-mean TB [K]",
           title="(d) Slab model fit (points: data)")
    ax.legend(fontsize=7)

    # (e) gain: slab vs RTTOV
    ax = axs[1, 1]
    if has_old and np.isfinite(G_old).any():
        s = np.isfinite(G_old) & use_c[None, :] & off[:, None]
        sc = ax.scatter(diag["G"][s], G_old[s], c=np.broadcast_to(ele[:, None], G_old.shape)[s],
                        cmap="viridis", s=25)
        lim = np.nanmax(np.abs(np.concatenate([diag["G"][s], G_old[s]]))) * 1.05
        ax.plot([-lim, 0], [-lim, 0], color="0.5", ls="--", lw=0.8)
        fig.colorbar(sc, ax=ax, label="Elevation [°]")
        ax.set(xlabel="G slab model = 2 dTB/dθ [K/°]", ylabel="G implied by RTTOV [K/°]",
               title="(e) Gain: slab model vs. RTTOV (1:1 dashed)")
    else:
        ax.set_visible(False)

    # (f) overall score per candidate
    ax = axs[1, 2]
    names_s = ["observed"] + list(cands)
    vals_s = [score_obs] + [score[k] for k in cands]
    cols_s = ["0.4"] + [cands[k][3] for k in cands]
    if has_old:
        names_s.append("old own fit (ref.)")
        vals_s.append(float(np.sqrt(np.nanmean(rms_own[sel] ** 2))))
        cols_s.append("0.75")
    yb = np.arange(len(names_s))[::-1]
    ax.barh(yb, vals_s, color=cols_s)
    for yy, v in zip(yb, vals_s):
        ax.text(v, yy, f" {v:.3f} K ({100 * (1 - v / score_obs):.0f} %)", va="center", fontsize=8)
    ax.set_yticks(yb, names_s)
    ax.set_xlim(0, max(vals_s) * 1.45)
    ax.set(xlabel="RMS residual over all off-zenith elevations [K]",
           title="(f) Overall score (lower = better; hatched/grey: not a single parameter set)")

    fig.suptitle(f"Tilt solutions compared at ALL elevations – {short_tag}   "
                 f"(x labels: elevation / free opposite pairs)", x=0.01, ha="left")
    fname = save_path + short_tag + "_summary.png"
    fig.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fname}")

    # ── Figure 2: curves per elevation, all candidates ──────────────────────
    idx = [i for i in range(n_ele) if off[i] and np.isfinite(dtbs[i, :, plot_chan]).any()]
    if not idx:
        return
    ncol = 2
    nrow = int(np.ceil(len(idx) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(16, 2.9 * nrow + 1), sharex=True,
                            squeeze=False, constrained_layout=True)
    for ax, i in zip(axs.flat, idx):
        y = dtbs[i, :, plot_chan]
        v = valid[i]
        ax.plot(azi[v], y[v], "o", ms=3, color="0.35", label="observed")
        if has_old:
            ax.plot(azi, old["dtbs_mod"][i, :, plot_chan], color="0.6", lw=1.0, ls=":",
                    label="old own fit of this elevation")
        txt = []
        for k, (t, p, m, col, ls) in cands.items():
            ax.plot(azi, m[i, :, plot_chan], color=col, lw=1.5, ls=ls, label=k)
            short = (k.replace("harmonic (slab G)", "harm. slab").replace("harmonic (RTTOV G)", "harm. RTTOV")
                     .replace("old weighted mean", "old mean"))
            txt.append(f"{short}: {rms[k][i]:.2f}")
        ax.axhline(0, color="0.6", lw=0.7, ls=":")
        ax.set_title(f"{ele[i]:g}° (free pairs {100 * diag['frac_free'][i]:.0f} %) – RMS [K]: "
                     + ", ".join(txt), fontsize=8)
    for ax in axs.flat[len(idx):]:
        ax.set_visible(False)
    axs.flat[0].legend(fontsize=7, ncol=2)
    fig.supxlabel("Azimuth [°]")
    fig.supylabel(f"ΔTB opposite azimuths [K], {freqs[plot_chan]:.2f} GHz")
    fig.suptitle(f"Opposite-azimuth differences: one parameter set per candidate at all elevations – {short_tag}",
                 x=0.01, ha="left")
    fname = save_path + short_tag + "_curves.png"
    fig.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fname}")
###############################################################################
###############################################################################


###############################################################################

if __name__=="__main__":
    args = parse_arguments()
    ds0 = xr.open_dataset(args.infile)
    tag = os.path.basename(args.infile)
    short_tag = tag.split(".")[0]

    ds = clear_dataset(ds0)                                   # cloud, RFI, obstacle flags -> NaN
    first_col = ds["azimuth"].values
    azi_pairs = np.column_stack([first_col, (first_col + 180) % 360])

    # Joint tilt fit over all elevations (+ old RTTOV method per elevation for comparison)
    try:
        tilt, angle_pair, dtbs_mod_all, diag, old = calc_estimated_tilt_harmonic(ds, args, azi_pairs=azi_pairs)
    except RuntimeError as e:
        sys.exit(f"ERROR: {e}")

    plot_tilt_method_comparison(tilt, angle_pair, dtbs_mod_all, diag, old, tag=tag)
    pair_labels = diag["pair_labels"]                         # global, used by plot_tilt_comparison
    for i_elev, ele in enumerate(diag["elevation"]):
        if ele >= 89 or not np.isfinite(diag["dtbs"][i_elev]).any():
            continue
        plot_tilt_comparison(diag["azimuth"], diag["dtbs"][i_elev], dtbs_mod_all[i_elev],
                             tilt, angle_pair, tag=tag, elevation=ele)
        plot_tilt_comparison_channels(diag["azimuth"], diag["dtbs"][i_elev], dtbs_mod_all[i_elev],
                                      tilt, angle_pair, tag=tag, elevation=ele, pair_labels=pair_labels)

    with open(os.path.expanduser(f"~/PhD_plots/tilts/tilt_detection_{short_tag}.txt"), "w") as f:
        f.write(f"Tilt (harmonic, all elevations): {tilt:.4f}°\nAngle_pair (harmonic): {angle_pair}°\n")
        if old is not None:
            for e, t, p in zip(diag["elevation"], old["tilt"], old["angle_pair"]):
                f.write(f"Old RTTOV {e:g}°: tilt {t:.4f}°, pair {p}\n")

    # TB correction = minus HALF the modelled opposite difference (see note below)
    dtbs_mod_all_elevs = -0.5 * dtbs_mod_all

    # ── from here unchanged: ds["tilt_corr"], ds["tilt_angle"], ds["tilt_azimuth"], tb_tilt_corr, to_netcdf
