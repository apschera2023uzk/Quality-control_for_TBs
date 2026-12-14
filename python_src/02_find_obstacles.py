#! /usr/bin/env python3

##############################################################################
# 1st Necessary Modules
##############################################################################

import xarray as xr
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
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
import gc
import pandas as pd
import warnings

##############################################################################
# 2nd Params:
##############################################################################

matplotlib.use("Agg")
first_col = np.arange(0, 360, 5)
second_col = (first_col + 180) % 360
azi_pairs = np.column_stack([first_col, second_col])
n_sigmas_rfi = 1.3
lowest_pos_sigma = 2.5 # add 2. nearly all wrong detection in tophat vanished; at 2.5 all
min_std_fac = 1.
mod_std_fac = 1.5
sigsig_fac = 3. # determines thrs high and low sigma values in TB
lowest_pos_sigsig = 20.

vitII = ["../temp/MWR_scans_resamp_temp.nc"]

##############################################################################
# 3rd Argparse
##############################################################################

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="This script finds obstacles at different Azimuths and elevations."
    )
    '''
    parser.add_argument(
        "--infile", "-i",
        type=str,
        default="../temp/MWR_scans_resamp_temp.nc",
        help="Input NetCDF file which is already resampled to scan frequency."
    )
    '''


##############################################################################
# 4th Functions
##############################################################################

def obstacle_regression(ds, i_elev, tb_var="tb", agg="1D", ta_var=None, exclude=None,
                        ref_q=50.0, n_iter=2, f_ref_max=0.1, min_n=10, verbose=True):
    """
    Estimate the blocked beam fraction per azimuth and channel by linear regression
    of each azimuth against the unobstructed sky at the same elevation:

        TB(azi, t) = a + b * TB_ref(t) [+ c * T_amb(t)],     f_blocked = 1 - b

    Physical basis: a partially blocked beam measures TB = f*T_obs + (1-f)*TB_sky, so the
    sky variability (clouds, humidity, weather changes) is damped by (1 - f) while the
    obstacle adds the offset a = f*T_obs. Clouds help: they provide the variance.

    ds        : scan dataset with tb(time, elevation, azimuth, channel) – clear AND cloudy scans
    i_elev    : index of the elevation
    agg       : time aggregation before the regression (e.g. "1D", "3h"; None = none).
                Averages out the spatial cloud heterogeneity between azimuths, which would
                otherwise bias the slope towards 0 (errors-in-variables) -> f too large.
    ta_var    : optional ambient temperature variable (time) as 2nd regressor; captures the
                diurnal temperature cycle of the obstacle itself (c ~ f * emissivity).
    exclude   : optional boolean array (time) of scans to drop (e.g. rain / wet radome).
    ref_q     : percentile over azimuth used as sky reference (50 = median; valid while
                < 50 % of the azimuths are blocked).
    n_iter    : reference iterations; azimuths with f > f_ref_max are removed from the
                reference in the next iteration.
    min_n     : minimum number of (aggregated) time steps per azimuth/channel.

    Returns
    f_blocked : (azimuth, channel) blocked fraction 1 - b (0 = free, 1 = fully blocked)
    diag      : dict of (azimuth, channel) arrays: b, a, c, r2, n, t_obs (plausibility
                check: mean obstacle TB, ~250-300 K for a real obstacle), plus ref_std (channel).
    """
    da = ds[tb_var].isel(elevation=i_elev)
    chan_dims = [d for d in da.dims if d not in ("time", "azimuth")]
    da = da.transpose("time", "azimuth", *chan_dims)
    ta = ds[ta_var] if ta_var is not None else None
    if exclude is not None:
        keep = ~np.asarray(exclude, dtype=bool)
        da = da.isel(time=keep)
        ta = ta.isel(time=keep) if ta is not None else None
    if agg:
        da = da.resample(time=agg).mean()
        ta = ta.resample(time=agg).mean() if ta is not None else None

    X = da.values.astype("f8")                                  # (time, azi, chan)
    if X.ndim == 2:
        X = X[..., None]
    T = ta.reindex(time=da["time"]).values.astype("f8") if ta is not None else None
    n_t, n_az, n_ch = X.shape
    use_ref = np.ones((n_az, n_ch), bool)                        # azimuths allowed in reference

    for it in range(max(n_iter, 1)):
        # sky reference per time step and channel from the (so far) unobstructed azimuths
        Xr = np.where(use_ref[None], X, np.nan)
        with np.errstate(all="ignore"):
            R = np.nanpercentile(Xr, ref_q, axis=1)              # (time, chan)

        m = np.isfinite(X) & np.isfinite(R)[:, None, :]
        if T is not None:
            m &= np.isfinite(T)[:, None, None]
        n = m.sum(0).astype(float)                               # (azi, chan)

        def cmean(v):                                            # masked mean per cell
            return np.where(m, v, 0).sum(0) / np.where(n > 0, n, np.nan)

        Rb = np.broadcast_to(R[:, None, :], X.shape)
        xc = np.where(m, X - cmean(X)[None], 0)
        rc = np.where(m, Rb - cmean(Rb)[None], 0)
        Sxr, Srr, Sxx = (xc * rc).sum(0), (rc * rc).sum(0), (xc * xc).sum(0)

        if T is None:
            with np.errstate(all="ignore"):
                b = Sxr / Srr
            c = np.full_like(b, np.nan)
            fit = b * rc
        else:
            Tb = np.broadcast_to(T[:, None, None], X.shape)
            tc = np.where(m, Tb - cmean(Tb)[None], 0)
            Stt, Srt, Sxt = (tc * tc).sum(0), (rc * tc).sum(0), (xc * tc).sum(0)
            with np.errstate(all="ignore"):
                det = Srr * Stt - Srt ** 2
                b = (Sxr * Stt - Sxt * Srt) / det
                c = (Sxt * Srr - Sxr * Srt) / det
            fit = b * rc + c * tc

        with np.errstate(all="ignore"):
            a = cmean(X) - b * cmean(Rb) - (np.nan_to_num(c) * cmean(Tb) if T is not None else 0)
            r2 = 1 - ((xc - fit) ** 2).sum(0) / Sxx
            off = cmean(X) - b * cmean(Rb)          # = f * mean obstacle TB (incl. c*T term)
        bad = n < min_n
        for arr in (b, a, c, r2):
            arr[bad] = np.nan
        f = 1 - b

        new_ref = ~(f > f_ref_max)                               # NaN stays in the reference
        if verbose:
            print(f"  [ele idx {i_elev}] iter {it + 1}: {n_t} time steps"
                  f"{f' ({agg} means)' if agg else ''}, azimuths with f > {f_ref_max} "
                  f"(any channel): {int((f > f_ref_max).any(axis=1).sum())} of {n_az}")
        if it > 0 and np.array_equal(new_ref, use_ref):
            break
        use_ref = new_ref

    with np.errstate(all="ignore"):
        t_obs = np.where(f > 0.05, off / f, np.nan)
        ref_std = np.nanstd(R, axis=0)
    diag = {"b": b, "a": a, "c": c, "r2": r2, "n": n, "t_obs": t_obs, "ref_std": ref_std}
    return f, diag

##############################################################################

def determine_obstacle_probability(ds, i_elev,
        tbs_mod=np.array([54.83,53.18,46.26,33.72,29.82,25.41,23.36,
                          121.3,166.14,263.94,287.9,291.96,292.31,292.48])):

    # Exclude or include clouds - by combined flag:
    clear = ~ds["comb_flag"].values         
    ds_clear = ds.isel(time=clear)
    print(f"{clear.sum()} of {ds.sizes['time']} time steps kept (comb_flag == False)")
    tb = ds_clear["tb"].isel(elevation=i_elev).values
    tb_cloudy = ds["tb"].isel(elevation=i_elev).values

    valid = ~np.isnan(tb[..., 4:7]).all(axis=2)        # (time, azimuth): any of ch 5–7 present
    print("time steps with data:", valid.any(axis=1).sum(),
      "| azimuths with data:", valid.any(axis=0).sum(), "of", tb.shape[1])
    if np.isnan(valid).all():
        print("ERROR: Too few timesteps without clouds. Obstacle can only be detected in clear sky. "
              "Pick bigger chunks of several days to process!", file=sys.stderr)
        sys.exit(1)
    # reference minimum is derived as: mean over time 15th percentile over azimuth:
    ref_min46 = np.nanpercentile(np.nanmean(np.nanmean(tb, axis=0)[:,4:7], axis=1), 10.,axis=0)

    # Averaged over time (azi x chan == 36 x 14 for HATPRO):
    tb_mean = np.nanmean(tb, axis=0)   
    tb_std  = np.nanstd(tb_cloudy,  axis=0)

    overmin_azi_obs = tb_mean - ref_min46          
    overmin_azi_rfi = tb_mean - np.nanpercentile(np.nanmean(tb, axis=0), 10.,axis=0) # 36 x14 remains
    azi_stds    = tb_std    
                                 
    # Regression method: blocked beam fraction per azimuth and channel (36 x 14)
    f_blocked, reg = obstacle_regression(ds, i_elev, agg=None, min_n=8)

    #################
    '''
    da = ds["tb"].isel(elevation=i_elev)
    print("dims:", da.dims, "| time dtype:", ds["time"].dtype)
    print("Zeitraum:", ds["time"].values.min(), "–", ds["time"].values.max(), "|", ds.sizes["time"], "Scans")
    print("Anteil gültiger TB bei dieser Elevation: %.1f %%" % (100 * float(da.notnull().mean())))
    for agg in [None, "1h", "3h", "1D"]:
        f, d = obstacle_regression(ds, i_elev, agg=agg, min_n=3, verbose=False)
        print(f"agg={agg!s:5}: Zeitschritte je Zelle max {int(np.nanmax(d['n']))}, "
              f"gültige f: {int(np.isfinite(f).sum())} von {f.size}")
    '''
    #################

    return overmin_azi_obs, overmin_azi_rfi, azi_stds, f_blocked

##############################################################################

def plot_obstacle_overview(overmin_ele_azi, std_ele_azi,
                           obstacle_flag, azimuth, elevations,
                           outpath="/home/aki/PhD_plots/", tag=""):
    """
    4-panel colorplot: x=azimuth, y=elevation, color=mean over K-band (Ch 1-7)
    One single plot covering all elevations and azimuths.
    """
    # Mean over K-band channels (index 0-6):
    overmin_2d  = np.nanmean(overmin_ele_azi[:, :, 0:7],  axis=2)  # (elev, azi)
    # overmod_2d  = np.nanmean(overmod_ele_azi[:, :, 0:7],  axis=2)
    std_2d      = np.nanmean(std_ele_azi[:,    :, 0:7],   axis=2)    

    fig, axes = plt.subplots(3, 1, figsize=(18, 10))
    fig.suptitle(f"Obstacle detection — all elevations — K-band mean (Ch 1–7)  [{tag}]",
                 fontsize=14, fontweight="bold")

    plots = [
        (axes[0], overmin_2d,        "Deviation from 10th percentile of mean brightness temperature [K]",   "RdYlGn_r", 0, 100),
        (axes[1], obstacle_flag.astype(float), "Obstacle flag (1=obstacle)",    "Reds",      0,    1),
        (axes[2], std_2d,            "Temporal standard deviation of mean TB [K] average over all channels - highest value: "+str(np.nanmax(std_2d)),            "viridis",   0,    40),
    ]

    for ax, data, title, cmap, vmin, vmax in plots:
        im = ax.pcolormesh(azimuth, elevations, data,
                           cmap=cmap, vmin=vmin, vmax=vmax,
                           shading="auto")
        plt.colorbar(im, ax=ax)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Azimuth [°]")
        ax.set_ylabel("Elevation [°]")
        ax.set_xticks(np.arange(0, 361, 30))
        ax.set_yticks(elevations)

    plt.tight_layout()
    plt.savefig("/home/aki/PhD_plots/obs_only_plot_{tag}.png", dpi=200, bbox_inches="tight")
    plt.close()

##############################################################################
# 5th Main code:
##############################################################################

if __name__=="__main__":    
    args = parse_arguments()

    # To process other inputs replace site file and loop with args.infile...

    for site_file in vitII:

        ds = xr.open_dataset(site_file, mask_and_scale=False)
        overmin_ele_azi = np.full((len(ds["elevation"]), len(ds["azimuth"]),14), np.nan)
        std_ele_azi = np.full((len(ds["elevation"]), len(ds["azimuth"]),14), np.nan)
        obstacle_flag = np.full((len(ds["elevation"]), len(ds["azimuth"])), np.nan) 
        rfi_flag = np.full((len(ds["elevation"]), len(ds["azimuth"]),14), np.nan)

        ################
        # LOOP BY ELEVS STARTS:
        for i_elev, ele in enumerate(ds["elevation"].values):
            print("*****")
            print(i_elev, ele)

            # tbs_mod = tbs_mod_cache[ele]
            overmin_azi_obs, overmin_azi_rfi, azi_stds, f_blocked =\
                determine_obstacle_probability(\
                    ds, i_elev) # excluding model: , tbs_mod=tbs_mod

            # Save results:
            overmin_ele_azi[i_elev, :,:] = overmin_azi_obs
            std_ele_azi[i_elev, :, :] = azi_stds

            obstacle_flag[i_elev, :] = np.where(
                (np.nanmean(overmin_azi_obs[:,4:7],axis=1) > 5.),
                 1, 0
            )
            
            ####################
            #obstacle_flag[i_elev, :] = np.where(
            #    (np.nanmean(azi_stds[:,0:8],axis=1) < 10+40*np.sin(np.deg2rad(ele))), #  100.*np.sin(np.deg2rad(ele))
            #    1, 0
            #)
            # threshold sollte höher sein für höhere Elevation!
            # *np.sin(np.deg2rad(ele))

            #print("f_blocked: ",f_blocked)
            #obstacle_flag[i_elev, :] = np.where(
            #    (np.nanmean(f_blocked[:, 4:7], axis=1) > 0.25), #  100.*np.sin(np.deg2rad(ele))
            #     1, 0
            #)
            #####################

        ########
        # Save results:
        # 2nd create colorplots of stds; overshots and flag
        plot_obstacle_overview(
            overmin_ele_azi, std_ele_azi,
            obstacle_flag,\
            azimuth=ds["azimuth"].values,
            elevations=ds["elevation"].values,
            tag=os.path.basename(site_file).split(".")[0]
        )  
        # 3rd Write obstacles flag into input file:
        ds["obs_flag"] = xr.DataArray(
            obstacle_flag,
            dims=["elevation", "azimuth"],
            coords={
                "elevation":  ds["elevation"],
                "azimuth":    ds["azimuth"],
            },
            attrs={"long_name": "Obstacle flag", "units": "1",
                   "comment": "1=obstacle detected, 0=clean"}
        )
        ds.to_netcdf(site_file.replace(".nc", "_obs.nc"))
        ds.close()

        ######
        # RAM:
        del ds
        del overmin_ele_azi, std_ele_azi, obstacle_flag
        gc.collect()

        #############
        # Optional:
        # Checke aussortierenden Algorithmus für Liquid und cloud....
        # Kommt bei Tophat shcon aus resample script nicht mit...
        # Zunächst prozentuale Wahrscheinlichkeit...



















