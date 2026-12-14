#! /usr/bin/env python3

##############################################################################
# 1st Necessary Modules
##############################################################################

import xarray as xr
import glob
import numpy as np
import argparse
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib
import pandas as pd
from datetime import datetime
import re
from scipy.optimize import curve_fit

T_CMB = 2.73

##############################################################################
# 2nd Params:
##############################################################################

matplotlib.use("Agg")
max_elev_azi_diff = 0.05 #°
azimuths = np.arange(0.,355.1,5.) # Interpolate between these!
elevations = np.array([90, 70, 50,45,40,35, 30, 25, 20, 19.2, 15, 14.4, 11.4, 10, 8.4,  6.6,\
                               5.4, 5, 4.8, 4.2])
FILL_VALUE = -9999

# Alle Höhen-Spalten, die als "gültige Wolkenhöhe" in Frage kommen:
HEIGHT_COLS = ["z_first", "z_second", "z_third", "z_vis",
              "z_low", "z_mid", "z_high"]

##############################################################################
# 3rd Argparse
##############################################################################

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Add pattern of MWR l1 files with scan TBs. And the program returns a NetCDF of all scans in scan frequency."
    )
    parser.add_argument(
        "--in_pattern", "-i",
        type=str,
        # default=os.path.expanduser("~/PhD_data/tophat_joyce_2025/2025/*/sups_joy_mwr00_l1_tb_p00_*.nc"),
        # default=os.path.expanduser("~/PhD_data/scans/joyhat_raw_jun_jul_aug_sep/MWR_1C01_*.nc"),
        # default=os.path.expanduser("~/PhD_data/FESSTVaL_14GB/foghat/l1/*/*/fval_uzk_mwr00_l1_tb*.nc"),
        # default=os.path.expanduser("~/PhD_data/scans/vitII_site_eval/aachen_may26/MWR_1C01_aachen_*.nc"),

        # default=os.path.expanduser("/home/aki/PhD_data/vitII_data/MWR/juelich/sups_joy_mwr00_l1_tb_p00_20260903000015.nc"),
        default=os.path.expanduser("/home/aki/PhD_data/vitII_data/MWR/sinthern/MWR_1C01_sinthern_20260729.nc"),
        # default=os.path.expanduser("/home/aki/PhD_data/vitII_data/MWR/sinthern/MWR_1C01_sinthern_20260730.nc"),

        #default=os.path.expanduser("~/PhD_data/scans/vitII_site_eval/vettweiss_may26/MWR_1C01_vettweiss_*.nc"),
        # default=os.path.expanduser("~/PhD_data/scans/vitII_site_eval/airport_may26/*/MWR_1C01_airport_*.nc"),
        # default=os.path.expanduser("~/PhD_data/scans/vitII_site_eval/juelich_may26/sups_joy_mwr00_l1_tb_p00_*.nc"),   
        # default=os.path.expanduser("~/PhD_data/scans/vitII_site_eval/foghat_may26/MWR_1C01_*.nc"),
        # default=os.path.expanduser("~/PhD_data/scans/vitII_site_eval/mecken_jun26/MWR_1C01_*.nc"),
        help="Pattern of MWR output files with TBs of scans."
    )
    parser.add_argument(
        "--outfile", "-o",
        type=str,
        # default=os.path.expanduser("~/PhD_data/scans/MWR_scans_JOYCE_Tophat_202510_12.nc"),
        # default=os.path.expanduser("~/PhD_data/scans/MWR_scans_JOYCE_Joyhat_202406_09.nc"),
        default=os.path.expanduser("../temp/MWR_scans_resamp_temp.nc"),
        # default=os.path.expanduser("~/PhD_data/scans/MWR_scans_airport_may26.nc"),
        #default=os.path.expanduser("~/PhD_data/scans/MWR_scans_vettweiss_may26.nc"),
        # default=os.path.expanduser("~/PhD_data/scans/MWR_scans_aachen_may26.nc"),
        # default=os.path.expanduser("~/PhD_data/scans/MWR_scans_juelich_may26.nc"),
        # default=os.path.expanduser("~/PhD_data/scans/MWR_scans_foghat_may26.nc"),
        # default=os.path.expanduser("~/PhD_data/scans/MWR_scans_mechat_jun26.nc"),
        help="NetCDF Output file path."
    )
    return parser.parse_args()

##############################################################################
# 4th Functions
##############################################################################

# Default behaviour – change here (or per call) without touching the function:
#   "strict" -> exclude every time step with any flag != 0
#   "rain"   -> exclude only rain-flagged time steps
#   [...]    -> exclude only the named flags, e.g. ["rain_detected", "sun_moon_in_beam"]
FLAG_MODE = "strict"


def _flag_definitions(da):
    """Return {flag_name: bitmask} from CF attributes (flag_masks/flag_meanings)
    or from a 'Bit n: name' text definition (ACTRIS/E-PROFILE, 1-based bit numbers)."""
    if "flag_masks" in da.attrs and "flag_meanings" in da.attrs:
        masks = np.atleast_1d(da.attrs["flag_masks"]).astype(int)
        names = str(da.attrs["flag_meanings"]).split()
        if len(masks) != len(names):
            raise ValueError(f"'{da.name}': {len(masks)} flag_masks but {len(names)} flag_meanings.")
        return dict(zip(names, masks.tolist()))
    text = " ".join(str(da.attrs.get(k, "")) for k in ("definition", "flag_definition", "comment"))
    found = re.findall(r"Bit\s*(\d+)\s*:\s*([A-Za-z0-9_]+)", text)
    if found:
        return {name: 1 << (int(n) - 1) for n, name in found}
    raise ValueError(f"Cannot read flag definitions from the attributes of '{da.name}'.")


def _detect_flag_variable(ds):
    """Identify the input format by its quality-flag variable."""
    if "quality_flag" in ds:
        return "quality_flag", "ACTRIS/E-PROFILE (mwrpy)"
    if "flag" in ds:
        return "flag", "HDCP2/RPG"
    raise KeyError("No quality flag variable ('quality_flag' or 'flag') found in the dataset.")

def exclude_flagged(ds, mode=FLAG_MODE, drop=False, nan_flag_is_bad=True, verbose=True):
    """
    Exclude flagged time steps from an MWR dataset (ACTRIS/E-PROFILE 'quality_flag' or HDCP2 'flag').

    mode            : "strict" (any flag != 0), "rain" (rain flag only) or a list of flag names
    drop            : True -> remove flagged time steps; False -> set them to NaN (time axis kept)
    nan_flag_is_bad : treat time steps with a missing (NaN) flag as bad
                      (not applied where _FillValue = 0 means "not flagged", as in HDCP2 files)
    Returns (cleaned dataset, boolean mask of excluded time steps).
    """
    var, fmt = _detect_flag_variable(ds)
    da = ds[var]

    # HDCP2: _FillValue = 0 means "not flagged". xarray decodes these zeros to NaN,
    # so they must be set back to 0 – otherwise every unflagged step counts as bad.
    fill = da.encoding.get("_FillValue", da.attrs.get("_FillValue"))
    try:
        fill_is_zero = fill is not None and float(fill) == 0.0
    except (TypeError, ValueError):
        fill_is_zero = False
    if fill_is_zero:
        n_fill = int(da.isnull().sum())
        da = da.fillna(0)
        if verbose:
            print(f"[{fmt}] '{var}': _FillValue = 0 (= not flagged) -> {n_fill:,} NaN set back to 0")

    if bool(da.isnull().all()):
        raise ValueError(f"Flag variable '{var}' contains only NaN – data quality cannot be checked.")

    defs = _flag_definitions(da)
    rain_names = [n for n in defs if "rain" in n.lower()]
    if not rain_names:
        raise ValueError(f"No rain flag defined in '{var}'. Available flags: {list(defs)}")

    qf = da.fillna(0).astype("int64")          # bitwise operations need integers
    if mode == "strict":
        bad = qf != 0                          # also catches undocumented bits
    else:
        names = rain_names if mode == "rain" else list(mode)
        unknown = set(names) - set(defs)
        if unknown:
            raise ValueError(f"Unknown flag names {sorted(unknown)}. Available: {list(defs)}")
        bits = 0
        for n in names:
            bits |= int(defs[n])
        bad = (qf & bits) != 0
    if nan_flag_is_bad:
        bad = bad | da.isnull()                # after the HDCP2 fix only real gaps remain NaN

    other_dims = [d for d in bad.dims if d != "time"]          # e.g. 'frequency' in ACTRIS files
    bad_t = bad.any(other_dims) if other_dims else bad

    if verbose:
        print(f"[{fmt}] '{var}', mode={mode!r}: excluding {int(bad_t.sum()):,} of "
              f"{bad_t.sizes['time']:,} time steps ({100 * float(bad_t.mean()):.1f} %)")
        for name, m in defs.items():
            hit = (qf & int(m)) != 0
            hit = hit.any(other_dims) if other_dims else hit
            mark = "  <- rain" if name in rain_names else ""
            print(f"    {name:42s} {100 * float(hit.mean()):6.2f} %{mark}")
        n_nan = int(da.isnull().any(other_dims).sum()) if other_dims else int(da.isnull().sum())
        if n_nan:
            print(f"    {'missing flag (NaN)':42s} {100 * n_nan / bad_t.sizes['time']:6.2f} %"
                  f"{'  -> excluded' if nan_flag_is_bad else '  -> kept'}")

    if drop:
        return ds.isel(time=~bad_t.values), bad_t

    out = ds.copy()
    skip = {var, f"{var}_status", "time_bnds"}
    for v in out.data_vars:
        if "time" in out[v].dims and v not in skip and np.issubdtype(out[v].dtype, np.number):
            out[v] = out[v].where(~bad_t)
    return out, bad_t
'''
def exclude_flagged(ds, mode=FLAG_MODE, drop=False, nan_flag_is_bad=True, verbose=True):
    """
    Exclude flagged time steps from an MWR dataset.

    mode            : "strict" (any flag != 0), "rain" (rain flag only) or a list of flag names
    drop            : True -> remove flagged time steps; False -> set them to NaN (time axis kept)
    nan_flag_is_bad : treat time steps with a missing (NaN) flag as bad
    Returns (cleaned dataset, boolean mask of excluded time steps).
    """
    var, fmt = _detect_flag_variable(ds)
    da = ds[var]
    if bool(da.isnull().all()):
        raise ValueError(f"Flag variable '{var}' contains only NaN – data quality cannot be checked.")

    defs = _flag_definitions(da)
    rain_names = [n for n in defs if "rain" in n.lower()]
    if not rain_names:
        raise ValueError(f"No rain flag defined in '{var}'. Available flags: {list(defs)}")

    qf = da.fillna(0).astype("int64")          # bitwise operations need integers
    if mode == "strict":
        bad = qf != 0                          # also catches undocumented bits
    else:
        names = rain_names if mode == "rain" else list(mode)
        unknown = set(names) - set(defs)
        if unknown:
            raise ValueError(f"Unknown flag names {sorted(unknown)}. Available: {list(defs)}")
        bits = 0
        for n in names:
            bits |= int(defs[n])
        bad = (qf & bits) != 0
    if nan_flag_is_bad:
        bad = bad | da.isnull()

    other_dims = [d for d in bad.dims if d != "time"]          # e.g. 'frequency' in ACTRIS files
    bad_t = bad.any(other_dims) if other_dims else bad

    if verbose:
        print(f"[{fmt}] '{var}', mode={mode!r}: excluding {int(bad_t.sum()):,} of "
              f"{bad_t.sizes['time']:,} time steps ({100 * float(bad_t.mean()):.1f} %)")
        for name, m in defs.items():
            hit = (qf & int(m)) != 0
            hit = hit.any(other_dims) if other_dims else hit
            mark = "  <- rain" if name in rain_names else ""
            print(f"    {name:42s} {100 * float(hit.mean()):6.2f} %{mark}")

    if drop:
        return ds.isel(time=~bad_t.values), bad_t

    out = ds.copy()
    skip = {var, f"{var}_status", "time_bnds"}
    for v in out.data_vars:
        if "time" in out[v].dims and v not in skip and np.issubdtype(out[v].dtype, np.number):
            out[v] = out[v].where(~bad_t)
    return out, bad_t
'''
##############################################################################

def determine_scan_slices(ds_in, ele_var="ele", azi_var="azi",
                          max_elev_azi_diff=max_elev_azi_diff, max_ele=87,
                          min_azi_points=30, ele_tol=0.15, azi_tol=1.0,
                          max_gap=None, verbose=True):
    """
    Split time series into azimuth scans (constant elevation, >= min_azi_points
    distinct azimuths) and BL scans (constant azimuth, varying elevation < max_ele).
    Output: two lists of lists of time indices (one list per scan).
    max_gap: optional np.timedelta64; a time gap larger than this always starts a new scan.
    """
    ele = ds_in[ele_var].values.astype(float)
    azi = ds_in[azi_var].values.astype(float)
    t   = ds_in["time"].values
    n   = len(ele)
    idx = np.arange(n)

    valid = np.isfinite(ele) & np.isfinite(azi) & (ele >= 0) & (ele <= 180)
    low   = valid & (ele < max_ele)
    gap   = (np.diff(t) > max_gap) if max_gap is not None else np.zeros(n - 1, bool)

    # --- 1) Azimuth scans: runs of (nearly) constant low elevation ---
    brk = np.ones(n, bool)
    brk[1:] = (low[1:] != low[:-1]) | (np.abs(np.diff(ele)) > ele_tol) | gap
    segments = np.split(idx, np.flatnonzero(brk)[1:])

    time_indices_list_list = []
    in_azi = np.zeros(n, bool)
    for seg in segments:
        if not low[seg[0]]:
            continue
        n_azi_unique = len(np.unique(np.round(azi[seg]) % 360))
        if len(seg) >= min_azi_points and n_azi_unique >= min_azi_points:
            time_indices_list_list.append(seg.tolist())
            in_azi[seg] = True

    # --- 2) BL scans: remaining low samples, runs of constant azimuth ---
    bl = low & ~in_azi
    dazi = np.abs((np.diff(azi) + 180) % 360 - 180)          # wrap-safe azimuth difference
    brk = np.ones(n, bool)
    brk[1:] = (bl[1:] != bl[:-1]) | (dazi > azi_tol) | gap
    segments = np.split(idx, np.flatnonzero(brk)[1:])
    BL_time_indices_list_list = [seg.tolist() for seg in segments if bl[seg[0]]]

    if verbose:
        eles = [round(float(np.nanmedian(ele[s])), 1) for s in time_indices_list_list]

    return time_indices_list_list, BL_time_indices_list_list

###############################################################################

def running_std_10min(ds,  timeslice,channel_idx=6):
    """
    Berechnet die rollende 10-Minuten-Standardabweichung für einen Kanal
    des tb-DataArrays, und extrahiert davon nur die gewünschten Zeitpunkte
    (timeslice = Array von Indizes).
    """
    # tb-Zeitreihe für den gewünschten Kanal als pandas Series
    # (Zeitindex bleibt identisch zur Originalauflösung!)
    times = ds["time"].values
    tb_channel = ds["tb"].values[:,channel_idx] 

    s = pd.Series(tb_channel, index=pd.DatetimeIndex(times))

    # Rollendes 10-Minuten-Fenster, zentriert:
    std_10min = s.rolling("10min", center=True, min_periods=1).std()
    # std_10min.values[timeslice] within intervall
    
    std10_before = std_10min.values[timeslice[0]-20:timeslice[0]-10]
    std10_after = std_10min.values[timeslice[0]+10:timeslice[0]+20]

    # Nur die gewünschten Zeitpunkte (timeslice-Indizes) zurückgeben:
    return std10_before, std10_after

##############################################################################

FLAG_REGISTRY = {
    "liquid_cloud_flag": {"kind": "mode012", "fill": np.nan},
    "flag":              {"kind": "bitwise", "fill": 0},
    "quality_flag":      {"kind": "bitwise", "fill": np.nan},
    "rain_flag":         {"kind": "bitwise", "fill": np.nan},
}

RATE_REGISTRY = {
    "rainfall_rate": {"fill": np.nan},
}


def _extract_fill(ds_old, var, fallback):
    """Prefer the variable's own _FillValue attribute, else use fallback."""
    if var in ds_old and "_FillValue" in ds_old[var].attrs:
        return ds_old[var].attrs["_FillValue"]
    return fallback


def _combine_flag_for_timeslice(vals, kind, fill):
    """Combine all valid flag values within one timeslice into a single value,
    following the rule: a single flagged sample sets the whole scan's flag."""
    valid = vals[~np.isnan(vals) & (vals != fill)] if np.issubdtype(vals.dtype, np.floating) \
        else vals[vals != fill]

    if len(valid) == 0:
        return np.nan

    valid = valid.astype(int)

    if kind == "mode012":
        if 1 in valid:
            return 1
        elif 2 in valid:
            return 2
        else:
            return 0

    elif kind == "bitwise":
        combined = 0
        for v in valid:
            combined |= v
        return combined

    else:
        raise ValueError(f"Unknown flag kind: {kind}")


def _detect_available_flags(ds_old):
    """
    Scan ds_old for known flag/rate variables (from the registries), plus any
    additional '*_flag' variables not explicitly registered (auto-detected,
    treated generically as bitwise flags).
    Returns dict: {var_name: {"kind": ..., "fill": ...}} for flags
           dict: {var_name: {"fill": ...}} for rate-like variables
    """
    found_flags = {}
    for var, meta in FLAG_REGISTRY.items():
        if var in ds_old.data_vars and "time" in ds_old[var].dims:
            found_flags[var] = {
                "kind": meta["kind"],
                "fill": _extract_fill(ds_old, var, meta["fill"]),
            }

    # Auto-detect any further "*_flag" variables not already registered:
    for var in ds_old.data_vars:
        if var not in found_flags and "flag" in var.lower() and "time" in ds_old[var].dims:
            found_flags[var] = {
                "kind": "bitwise",
                "fill": _extract_fill(ds_old, var, np.nan),
            }

    found_rates = {}
    for var, meta in RATE_REGISTRY.items():
        if var in ds_old.data_vars and "time" in ds_old[var].dims:
            found_rates[var] = {"fill": _extract_fill(ds_old, var, meta["fill"])}

    return found_flags, found_rates

##############################################################################

def std10_before_after_zenith(ds_old, timeslice, ele_var="ele",
                              tb_var="tb", channel_idx=6,
                              elevations=elevations, window="10min"):
    """
    Computes the std of TB (channel_idx, default=31GHz/ch7) over the 10min
    window directly before and directly after the scan, using ONLY samples
    with elevation angle == 90° (zenith). Returns (std_before, std_after),
    each a single float (NaN if no zenith samples found in that window).
    """
    scan_start = ds_old["time"].values[timeslice[0]]
    scan_end   = ds_old["time"].values[timeslice[-1]]

    win = np.timedelta64(10, "m")
    before_mask_time = (ds_old["time"].values >= scan_start - win) & \
                      (ds_old["time"].values <  scan_start)
    after_mask_time  = (ds_old["time"].values >  scan_end) & \
                      (ds_old["time"].values <= scan_end + win)

    zenith_mask = np.abs(ds_old[ele_var].values - 90.0) < max_elev_azi_diff

    before_mask = before_mask_time & zenith_mask
    after_mask  = after_mask_time  & zenith_mask

    tb_vals = ds_old[tb_var].values[:, channel_idx]

    std_before = np.nanstd(tb_vals[before_mask]) if before_mask.any() else np.nan
    std_after  = np.nanstd(tb_vals[after_mask])  if after_mask.any()  else np.nan

    return std_before, std_after

##############################################################################

def determine_data_in_time_for_scanset(ds_old, time_indices_list_list,
        tb_var="tb", ele_var="ele", azi_var="azi",
        elevations=elevations, azimuths=azimuths, cloudbases=None):

    n_scans = len(time_indices_list_list)

    # ── TB array (unverändert) ──────────────────────────────────────────────
    tbs = np.full((n_scans, len(elevations), len(azimuths), 14), np.nan)
    irt = np.full((n_scans, len(elevations), len(azimuths)), np.nan)

    # ── Auto-detect which flags/rates actually exist in this dataset ─────────
    available_flags, available_rates = _detect_available_flags(ds_old)

    # Output containers — one array per detected variable, NaN-filled if
    # nothing at all was found for that name:
    flag_outputs = {name: np.full(n_scans, np.nan) for name in available_flags}
    rate_outputs = {name: np.full(n_scans, np.nan) for name in available_rates}

    time_array = []
    std10_before_list = []
    std10_after_list  = []
    ir_cloudflag = []
    cloudbase_list = [] 
    scan_bnds_list = []

    # All scans within MWR file:
    for i, timeslice in enumerate(time_indices_list_list):

        # ── Generic flag aggregation ──────────────────────────────────────────
        for var, meta in available_flags.items():
            vals = ds_old[var].values[timeslice]
            flag_outputs[var][i] = _combine_flag_for_timeslice(
                vals, meta["kind"], meta["fill"])

        # ── Generic rate aggregation (mean, not logical combination) ───────────
        for var, meta in available_rates.items():
            vals = ds_old[var].values[timeslice]
            fill = meta["fill"]
            valid = vals[~np.isnan(vals) & (vals != fill)]
            if len(valid) > 0:
                rate_outputs[var][i] = np.nanmean(valid)

        ###############
        # 1st: 31 GHz std, 10min before and after scan (zenith-only samples):
        std10_before, std10_after = std10_before_after_zenith(
            ds_old, timeslice, ele_var=ele_var, tb_var=tb_var, elevations=elevations)
        std10_before_list.append(std10_before)
        std10_after_list.append(std10_after)

        #########
        # 2nd cloud flag based on T_ir values (if they are there):
        ir_threshold_K = 273.15 - 30  # -30°C in Kelvin
        if "tb_irp" in ds_old:
            ir_var = "tb_irp"
        elif "irt" in ds_old:
            ir_var = "irt"
        else: 
            print("No IR TB var found! Processing expects IR TBs and will crash!")

        ####
        # Always:
        # Average of time over timeslice:
        times = ds_old["time"].values[timeslice]
        scan_bnds_list.append([times.min(), times.max()])
        times_ns = times.astype("int64")
        mean_ns  = np.nanmean(times_ns)
        mean_time = mean_ns.astype("datetime64[ns]")
        time_array.append(mean_time)

        ###############
        # 3rd: Ceilometer cloud base — mean over the timeslice's time window:
        if cloudbases is not None:
            t_start = times.min()
            t_end   = times.max()
            mask = (cloudbases.index >= t_start) & (cloudbases.index <= t_end)
            vals_in_window = cloudbases.values[mask]
            if len(vals_in_window) > 0 and not np.all(np.isnan(vals_in_window)):
                cloudbase_list.append(np.nanmean(vals_in_window))
            else:
                cloudbase_list.append(np.nan)
        else:
            cloudbase_list.append(np.nan)

        # Check one scan of MWR in:
        for j in timeslice:
            try:
                k = np.nanargmin(np.abs(elevations - ds_old[ele_var].values[j]))
                m = np.nanargmin(np.abs(azimuths - ds_old[azi_var].values[j]))
                tbs[i, k, m, :] = ds_old[tb_var].values[j, :]
                irt[i, k, m] = ds_old[ir_var].values[j, 0]
            except:
                print("WARNING: Could not derive indices or TB or IRT for Azi scans!")
                continue

    return (time_array, tbs, flag_outputs, rate_outputs,\
            np.array(std10_before_list), np.array(std10_after_list),\
            irt, np.array(cloudbase_list),\
            np.array(scan_bnds_list, dtype="datetime64[ns]"))

###############################################################################

def determine_ds_vars4elev_azi_TB(ds_in):
    
    ele_candidates = ["elevation_angle", "ele", "elevation"]
    azi_candidates = ["azimuth_angle", "azi", "azimuth"]
    tb_candidates = ["tb"]
    
    for ele in ele_candidates:
        if ele in ds_in.data_vars:
            ele_var=ele
    
    for azi in azi_candidates:
        if azi in ds_in.data_vars:
            azi_var=azi
            
    for tb in tb_candidates:
        if tb in ds_in.data_vars:
            tb_var=tb
    
    return ele_var, azi_var, tb_var

###############################################################################

def create_scan_ds(time_array, tbs, flag_outputs, rate_outputs,
                   std10_before, std10_after, irt,cloudbases,
                   elevations=elevations, azimuths=azimuths,
                   ele_var="ele", tb_var="tb", azi_var="azi",scan_bnds=None):

    # Determine cloudflags:
    ceilo_flag = ~np.isnan(cloudbases)
    std_flag   = (std10_after > 0.2) | (std10_before > 0.2)
    irt_flag   = np.nanmean(np.nanmean(irt, axis=1), axis=1)>243.15
    comb_flag = std_flag | irt_flag

    # tbs -> DataArray, damit wir bequem über dims prüfen können
    tbs_da = xr.DataArray(
        tbs,
        dims=("time", "elevation", "azimuth", "N_Channels"),
        coords={
            "time": time_array,
            "elevation": elevations,
            "azimuth": azimuths,
            "N_Channels": np.arange(14) + 1,
        },
    )

    #exclude timesteps and elevations without content:
    has_data_time    = ~np.isnan(tbs_da).all(dim=("elevation", "azimuth", "N_Channels"))
    min_frac  = 0.05   # at least 10 % of all time steps ...
    min_count = 10  
    # Exclude invalid elevations:
    valid_t = (~np.isnan(tbs_da)).any(dim=("azimuth", "N_Channels"))   # (time, elevation)
    n_valid = valid_t.sum(dim="time")                                   # (elevation,)
    n_time  = tbs_da.sizes["time"]
    has_data_elev = (n_valid >= min_count) | (n_valid >= min_frac * n_time)

    # Exclude invalid azimuths:
    valid_t = (~np.isnan(tbs_da)).any(dim=("elevation", "N_Channels"))   # (time, elevation)
    n_valid = valid_t.sum(dim="time")                                   # (elevation,)
    n_time  = tbs_da.sizes["time"]
    has_data_azi = (n_valid >= min_count) | (n_valid >= min_frac * n_time)

    tbs_clean = tbs_da.sel(
        time=tbs_da.time[has_data_time],
        elevation=tbs_da.elevation[has_data_elev],
        azimuth=tbs_da.azimuth[has_data_azi],
    )

    ##########
    # Writing dataset:


    ds_out = xr.Dataset(
        data_vars={
            "tb": (("time", "elevation", "azimuth", "N_Channels"), tbs_clean.data),
        },
        coords={
            "time": tbs_clean.coords["time"],
            "elevation": tbs_clean.coords["elevation"],
            "azimuth": tbs_clean.coords["azimuth"],
            "N_Channels": tbs_clean.coords["N_Channels"],
        },
    )

    ###
    # scan_bnds
    ds_out["scan_bnds"] = xr.DataArray(
        scan_bnds[has_data_time.values], dims=("time", "bnds"),
        coords={"time": tbs_clean.coords["time"]},
        attrs={"long_name": "Start and end time of the raw samples belonging to this scan"})

    ####
    # Generic flag variables:
    for var_name, flag_vals in flag_outputs.items():
        flag_masked = np.asarray(flag_vals)[has_data_time.values]
        if np.all(np.isnan(flag_masked)):
            continue
        ds_out[var_name] = xr.DataArray(
            flag_masked, dims=("time",),
            coords={"time": tbs_clean.coords["time"]},
            attrs={"units": "1", "long_name": f"{var_name} (auto-aggregated per scan)",
                  "_FillValue": np.nan,
                  "comment": "A single flagged sample within the scan sets the whole scan's flag value."}
        )

    ####
    # Generic rate variables:
    for var_name, rate_vals in rate_outputs.items():
        rate_masked = np.asarray(rate_vals)[has_data_time.values]
        if np.all(np.isnan(rate_masked)):
            continue
        ds_out[var_name] = xr.DataArray(
            rate_masked, dims=("time",),
            coords={"time": tbs_clean.coords["time"]},
            attrs={"units": "unknown", "long_name": f"{var_name} (mean-aggregated per scan)",
                  "_FillValue": np.nan}
        )

    ###
    # std10_before / std10_after — replaces the old std10_cloud_flag:
    std_before_masked = np.asarray(std10_before)[has_data_time.values]
    if not np.all(np.isnan(std_before_masked.astype(float))):
        ds_out["std10_before"] = xr.DataArray(
            std_before_masked, dims=("time",),
            coords={"time": tbs_clean.coords["time"]},
            attrs={
                "units": "K",
                "long_name": "Std of 31 GHz TB (zenith-only) over 10min before scan",
                "comment": "Computed only from samples with elevation angle == 90°.",
            }
        )

    std_after_masked = np.asarray(std10_after)[has_data_time.values]
    if not np.all(np.isnan(std_after_masked.astype(float))):
        ds_out["std10_after"] = xr.DataArray(
            std_after_masked, dims=("time",),
            coords={"time": tbs_clean.coords["time"]},
            attrs={
                "units": "K",
                "long_name": "Std of 31 GHz TB (zenith-only) over 10min after scan",
                "comment": "Computed only from samples with elevation angle == 90°.",
            }
        )

    
    cloudbases_masked = np.asarray(cloudbases)[has_data_time.values]
    if not np.all(np.isnan(cloudbases_masked.astype(float))):
        ds_out["cloudbases"] = xr.DataArray(
            cloudbases_masked, dims=("time",),
            coords={"time": tbs_clean.coords["time"]},
            attrs={
                "units": "m",
                "long_name": "Cloudbases from Ceilometer",
                "comment": "Nan for clear sky, otherwise cbh",
            }
        )

    comb_flag_masked = np.asarray(comb_flag)[has_data_time.values]
    if not np.all(np.isnan(comb_flag_masked.astype(bool))):
        ds_out["comb_flag"] = xr.DataArray(
            comb_flag_masked, dims=("time",),
            coords={"time": tbs_clean.coords["time"]},
            attrs={
                "units": "m",
                "long_name": "combined cloud flag (Std & IR)",
                "comment": "0 for clear by std<0.2 at 31.4 GHz and mean IR<243.15",
            }
        )


    ###
    # Add IR brightness temperature (irt), same spatial structure as tb:
    irt_da = xr.DataArray(
        irt,
        dims=("time", "elevation", "azimuth"),
        coords={
            "time": time_array,
            "elevation": elevations,      # volle 20 Elevationen hier
            "azimuth": azimuths,
        },
    )

    # WICHTIG: mit der GLEICHEN Maske filtern wie tbs_clean:
    irt_clean = irt_da.sel(
        time=irt_da.time[has_data_time],
        elevation=irt_da.elevation[has_data_elev],   # ← reduziert auf 4
        azimuth=irt_da.azimuth[has_data_azi],
    )

    ds_out["irt"] = xr.DataArray(
        irt_clean.data,                               # jetzt shape (n_time, 4, n_azi)
        dims=("time", "elevation", "azimuth"),
        coords={
            "time": tbs_clean.coords["time"],
            "elevation": tbs_clean.coords["elevation"],  # 4 Elevationen
            "azimuth": tbs_clean.coords["azimuth"],
        },
        attrs={"units": "K", "long_name": "Infrared brightness temperature"}
    )

    # ds_out = interpolate_azimuths(ds_out, ele_var=ele_var, tb_var=tb_var)

    return ds_out

###############################################################################

def determine_data_in_time_for_BLset(ds_old, BL_time_indices_list_list,
        tb_var="tb", ele_var="ele", azi_var="azi",
        elevations=elevations, azimuths=azimuths, cloudbases=None):

    n_scans = len(BL_time_indices_list_list)

    # ── TB array: BL scans have no azimuth dimension (fixed azimuth) ─────────
    tbs = np.full((n_scans, len(elevations), 14), np.nan)
    irt = np.full((n_scans, len(elevations)), np.nan)

    # ── Auto-detect which flags/rates actually exist in this dataset ─────────
    available_flags, available_rates = _detect_available_flags(ds_old)
    flag_outputs = {name: np.full(n_scans, np.nan) for name in available_flags}
    rate_outputs = {name: np.full(n_scans, np.nan) for name in available_rates}

    time_array = []
    std10_before_list = []
    std10_after_list  = []
    cloudbase_list = []

    # All scans within MWR file:
    for i, timeslice in enumerate(BL_time_indices_list_list):

        # ── Generic flag aggregation ──────────────────────────────────────────
        for var, meta in available_flags.items():
            vals = ds_old[var].values[timeslice]
            flag_outputs[var][i] = _combine_flag_for_timeslice(
                vals, meta["kind"], meta["fill"])

        # ── Generic rate aggregation (mean, not logical combination) ───────────
        for var, meta in available_rates.items():
            vals = ds_old[var].values[timeslice]
            fill = meta["fill"]
            valid = vals[~np.isnan(vals) & (vals != fill)]
            if len(valid) > 0:
                rate_outputs[var][i] = np.nanmean(valid)

        ###############
        # 1st: 31 GHz std, 10min before and after scan (zenith-only samples):
        std10_before, std10_after = std10_before_after_zenith(
            ds_old, timeslice, ele_var=ele_var, tb_var=tb_var, elevations=elevations)
        std10_before_list.append(std10_before)
        std10_after_list.append(std10_after)

        #########
        # 2nd: IR TB variable detection (if there):
        if "tb_irp" in ds_old:
            ir_var = "tb_irp"
        elif "irt" in ds_old:
            ir_var = "irt"
        else:
            ir_var = None
            print("No IR TB var found for BL scan — irt will stay NaN.")

        ####
        # Always:
        # Average of time over timeslice:
        times = ds_old["time"].values[timeslice]
        times_ns = times.astype("int64")
        mean_ns  = np.nanmean(times_ns)
        mean_time = mean_ns.astype("datetime64[ns]")
        time_array.append(mean_time)

        ###############
        # 3rd: Ceilometer cloud base — mean over the timeslice's time window:
        if cloudbases is not None:
            t_start = times.min()
            t_end   = times.max()
            mask = (cloudbases.index >= t_start) & (cloudbases.index <= t_end)
            vals_in_window = cloudbases.values[mask]
            if len(vals_in_window) > 0 and not np.all(np.isnan(vals_in_window)):
                cloudbase_list.append(np.nanmean(vals_in_window))
            else:
                cloudbase_list.append(np.nan)
        else:
            cloudbase_list.append(np.nan)

        # Check one scan of MWR in (BL scans: fixed azimuth, varying elevation):
        for j in timeslice:
            k = np.nanargmin(np.abs(elevations - ds_old[ele_var].values[j]))
            tbs[i, k, :] = ds_old[tb_var].values[j, :]
            if ir_var is not None:
                irt[i, k] = ds_old[ir_var].values[j, 0]

    return (time_array, tbs, flag_outputs, rate_outputs,
            np.array(std10_before_list), np.array(std10_after_list),
            irt, np.array(cloudbase_list))

###############################################################################

def create_BL_ds(ds_old, time_array, tbs, flag_outputs, rate_outputs,
                 std10_before, std10_after, irt, cloudbases,
                 elevations=elevations,
                 ele_var="ele",
                 tb_var="tb",
                 out_file=None):

    time_array = np.array(time_array, dtype="datetime64[ns]")
 
    # Determine cloudflags (same logic as create_scan_ds, no azimuth axis here):
    ceilo_flag = ~np.isnan(cloudbases)
    std_flag   = (np.asarray(std10_after) > 0.2) | (np.asarray(std10_before) > 0.2)
    irt_flag   = np.nanmean(irt, axis=1) > 243.15
    comb_flag  = std_flag | irt_flag
 
    # tbs -> DataArray, damit wir bequem über dims prüfen können
    tbs_da = xr.DataArray(
        tbs,
        dims=("time", "elevation", "N_Channels"),
        coords={
            "time": time_array,
            "elevation": elevations,
            "N_Channels": np.arange(14) + 1,
        },
    )
    has_data_time = ~np.isnan(tbs_da).all(dim=("elevation", "N_Channels"))
    has_data_elev = ~np.isnan(tbs_da).all(dim=("time", "N_Channels"))
    tbs_clean = tbs_da.sel(
        time=tbs_da.time[has_data_time],
        elevation=tbs_da.elevation[has_data_elev],
    )
 
    # ── Frequency coordinate from original dataset ────────────────────────────
    n_chan = tbs.shape[-1]
    if "frequency" in ds_old.coords:
        freqs = ds_old["frequency"].values
    else:
        freqs = np.arange(n_chan, dtype=float)
 
    # ── Latitude / Longitude / Altitude scalars from original ─────────────────
    def scalar(var):
        if var in ds_old:
            v = ds_old[var].values.flat[0]
            return float(v) if not np.isnan(float(v)) else np.nan
        return np.nan
 
    lat = scalar("latitude")
    lon = scalar("longitude")
    alt = scalar("altitude")
    n_time_out = tbs_clean.sizes["time"]
 
    # ── Build Dataset ─────────────────────────────────────────────────────────
    ds_bl = xr.Dataset(
        data_vars={
            "tb": (("time", "elevation", "N_Channels"), tbs_clean.data.astype(np.float32)),
            "azimuth_angle": xr.DataArray(
                np.zeros(n_time_out, dtype=np.float32), dims=["time"],
                attrs={"units": "degrees",
                      "long_name": "Azimuth angle (fixed North for BL scans)"}
            ),
            "latitude": xr.DataArray(
                np.full(n_time_out, lat, dtype=np.float32), dims=["time"],
                attrs={"units": "degrees_north", "long_name": "Latitude"}
            ),
            "longitude": xr.DataArray(
                np.full(n_time_out, lon, dtype=np.float32), dims=["time"],
                attrs={"units": "degrees_east", "long_name": "Longitude"}
            ),
            "altitude": xr.DataArray(
                np.full(n_time_out, alt, dtype=np.float32), dims=["time"],
                attrs={"units": "m", "long_name": "Altitude above sea level"}
            ),
        },
        coords={
            "time": tbs_clean.coords["time"],
            "elevation": tbs_clean.coords["elevation"],
            "N_Channels": tbs_clean.coords["N_Channels"],
            "frequency": ("N_Channels", freqs.astype(np.float32),
                          {"units": "GHz", "long_name": "Frequency"}),
        },
        attrs={
            "title"      : "MWR Boundary Layer elevation scans",
            "institution": ds_old.attrs.get("institution", ""),
            "source"     : ds_old.attrs.get("source", ""),
            "scan_type"  : "BL_elevation_scan",
            "azimuth_fixed_deg": "0.0 (North)",
            "history"    : "Created by preproc_resample2scan_freq.py",
            "Conventions": "CF-1.8",
        }
    )
 
    ####
    # Generic flag variables:
    for var_name, flag_vals in flag_outputs.items():
        flag_masked = np.asarray(flag_vals)[has_data_time.values]
        if np.all(np.isnan(flag_masked)):
            continue
        ds_bl[var_name] = xr.DataArray(
            flag_masked, dims=("time",),
            coords={"time": tbs_clean.coords["time"]},
            attrs={"units": "1", "long_name": f"{var_name} (auto-aggregated per scan)",
                  "_FillValue": np.nan,
                  "comment": "A single flagged sample within the scan sets the whole scan's flag value."}
        )
 
    ####
    # Generic rate variables (e.g. rainfall_rate):
    for var_name, rate_vals in rate_outputs.items():
        rate_masked = np.asarray(rate_vals)[has_data_time.values]
        if np.all(np.isnan(rate_masked)):
            continue
        ds_bl[var_name] = xr.DataArray(
            rate_masked, dims=("time",),
            coords={"time": tbs_clean.coords["time"]},
            attrs={"units": "unknown", "long_name": f"{var_name} (mean-aggregated per scan)",
                  "_FillValue": np.nan}
        )
 
    ###
    # std10_before / std10_after:
    std_before_masked = np.asarray(std10_before)[has_data_time.values]
    if not np.all(np.isnan(std_before_masked.astype(float))):
        ds_bl["std10_before"] = xr.DataArray(
            std_before_masked, dims=("time",),
            coords={"time": tbs_clean.coords["time"]},
            attrs={
                "units": "K",
                "long_name": "Std of 31 GHz TB (zenith-only) over 10min before scan",
                "comment": "Computed only from samples with elevation angle == 90°.",
            }
        )
 
    std_after_masked = np.asarray(std10_after)[has_data_time.values]
    if not np.all(np.isnan(std_after_masked.astype(float))):
        ds_bl["std10_after"] = xr.DataArray(
            std_after_masked, dims=("time",),
            coords={"time": tbs_clean.coords["time"]},
            attrs={
                "units": "K",
                "long_name": "Std of 31 GHz TB (zenith-only) over 10min after scan",
                "comment": "Computed only from samples with elevation angle == 90°.",
            }
        )
 
    ###
    # Ceilometer cloud base:
    cloudbases_masked = np.asarray(cloudbases)[has_data_time.values]
    if not np.all(np.isnan(cloudbases_masked.astype(float))):
        ds_bl["cloudbases"] = xr.DataArray(
            cloudbases_masked, dims=("time",),
            coords={"time": tbs_clean.coords["time"]},
            attrs={
                "units": "m",
                "long_name": "Cloudbases from Ceilometer",
                "comment": "Nan for clear sky, otherwise cbh",
            }
        )
 
    ###
    # Combined cloud flag (Std & IR):
    comb_flag_masked = np.asarray(comb_flag)[has_data_time.values]
    if not np.all(np.isnan(comb_flag_masked.astype(bool))):
        ds_bl["comb_flag"] = xr.DataArray(
            comb_flag_masked, dims=("time",),
            coords={"time": tbs_clean.coords["time"]},
            attrs={
                "units": "1",
                "long_name": "combined cloud flag (Std & IR)",
                "comment": "0 for clear by std<0.2 at 31.4 GHz and mean IR<243.15",
            }
        )
 
    ###
    # Add IR brightness temperature (irt), same spatial structure as tb:
    irt_da = xr.DataArray(
        irt,
        dims=("time", "elevation"),
        coords={"time": time_array, "elevation": elevations},
    )
    irt_clean = irt_da.sel(
        time=irt_da.time[has_data_time],
        elevation=irt_da.elevation[has_data_elev],
    )
    ds_bl["irt"] = xr.DataArray(
        irt_clean.data,
        dims=("time", "elevation"),
        coords={
            "time": tbs_clean.coords["time"],
            "elevation": tbs_clean.coords["elevation"],
        },
        attrs={"units": "K", "long_name": "Infrared brightness temperature"}
    )
 
    # ── Save to NetCDF ────────────────────────────────────────────────────────
    if out_file is not None:
        os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
        ds_bl.to_netcdf(out_file)
        print(f"  Saved BL dataset: {out_file}")
 
    return ds_bl

###############################################################################

def resample_mwr_ds_on_scan_freq(ds_old, cloudbases=None):
    
    # 0th Determine azi, ele and tb vars:
    ele_var, azi_var, tb_var = determine_ds_vars4elev_azi_TB(ds_old)
    
    # 1st determine timeslices with const elev<90 and variable azi.
    time_indices_list_list, BL_time_indices_list_list =\
        determine_scan_slices(ds_old, ele_var=ele_var, azi_var=azi_var)
    
    #########################
    # 2nd calc mean timestamp and mean measurements for these timeslices
    time_array, tbs, flag_outputs, rate_outputs, std10_before, std10_after,\
            irt, cloudbases_out, scan_bnds =\
            determine_data_in_time_for_scanset(ds_old,\
            time_indices_list_list, tb_var=tb_var, ele_var=ele_var,\
            azi_var=azi_var) 
    time_array_bl, tbs_bl, flag_outputs_bl, rate_outputs_bl, std10_before_bl, \
        std10_after_bl, irt_bl, cloudbases_bl = \
            determine_data_in_time_for_BLset(ds_old, BL_time_indices_list_list,\
            tb_var=tb_var, ele_var=ele_var, azi_var=azi_var)

    # 3rd Create new dataset of scans:
    ds_new = create_scan_ds(time_array, tbs, flag_outputs, rate_outputs,
                            std10_before, std10_after, irt, cloudbases_out,
                            elevations=elevations, azimuths=azimuths,
                            ele_var=ele_var, tb_var=tb_var, azi_var=azi_var,\
                            scan_bnds=scan_bnds)

    ds_bl = create_BL_ds(ds_old, time_array_bl, tbs_bl, flag_outputs_bl, rate_outputs_bl,
                         std10_before_bl, std10_after_bl, irt_bl, cloudbases_bl,
                         elevations=elevations,
                         ele_var=ele_var,
                         tb_var=tb_var,
                         out_file=None)

    return ds_new, ds_bl

###############################################################################

def drop_allnan_time(ds, tb_var="tb"):
    """Remove timesteps where the TB variable is entirely NaN."""
    dims_to_check = [d for d in ds[tb_var].dims if d != "time"]
    has_data = ~ds[tb_var].isnull().all(dim=dims_to_check)
    n_before = ds.sizes["time"]
    ds = ds.isel(time=has_data.values)
    n_after = ds.sizes["time"]
    print(f"  Dropped {n_before - n_after} all-NaN timesteps "
          f"({n_before} → {n_after})")
    return ds

###############################################################################

def derive_azimuth_coords(azimuths):

    print(np.unique(azimuths))
    print("sorted unique: ", np.sort(np.unique(azimuths)))
    return np.sort(np.unique(azimuths))

##############################################################################
# 5th Main code:
##############################################################################

if __name__ == "__main__":
    args = parse_arguments()
    files = sorted(glob.glob(args.in_pattern))
    n = len(files)
    tmp_files    = []
    tmp_files_bl = []

    for i, file in enumerate(files):
        print(f"Read file {i} of {n}")
        ds = xr.open_dataset(file)
        ##################
        #ds_clean, excluded = exclude_flagged(ds)                                   # streng: alles mit Flag /= 0
        #ds_clean, excluded = exclude_flagged(ds, mode="rain")                      # nur Regen
        #ds_clean, excluded = exclude_flagged(ds, mode=["rain_detected", "sun_moon_in_beam"])
        ds_clean, excluded = exclude_flagged(ds, drop=True)                        # Zeitschritte ganz entfernen
        ##################
        ds_resamp, ds_bl = resample_mwr_ds_on_scan_freq(ds_clean)

        # ── Azimuth scan dataset ──────────────────────────────────────────────
        if ds_resamp.sizes["time"] == 0:
            print(f"  → no valid azimuth scans in file {i} — skipping")
        else:
            ds_resamp = ds_resamp.assign_coords(
                time=ds_resamp["time"].astype("datetime64[ns]"))
            tmp_path = args.outfile + f".tmp_{i:04d}.nc"
            ds_resamp.to_netcdf(tmp_path)
            tmp_files.append(tmp_path)
            ds_resamp.close()

        # ── BL scan dataset ───────────────────────────────────────────────────
        if ds_bl is None or ds_bl.sizes["time"] == 0:
            print(f"  → no valid BL scans in file {i} — skipping")
        else:
            ds_bl = ds_bl.assign_coords(
                time=ds_bl["time"].astype("datetime64[ns]"))
            tmp_path_bl = args.outfile + f".tmp_bl_{i:04d}.nc"
            ds_bl.to_netcdf(tmp_path_bl)
            tmp_files_bl.append(tmp_path_bl)
            ds_bl.close()

        ds.close()

    # ── Concatenate azimuth scans ─────────────────────────────────────────────
    if tmp_files:
        print("Concatenating azimuth scans...")
        ds_final = xr.open_mfdataset(tmp_files, combine="nested", concat_dim="time")
        ds_final = drop_allnan_time(ds_final, tb_var="tb")   # ← neu
        ds_final.to_netcdf(args.outfile)
        ds_final.close()
        for tmp in tmp_files:
            os.remove(tmp)
        print("Done:", args.outfile)
    else:
        print("No azimuth scan data to write.")

    # ── Concatenate BL scans ──────────────────────────────────────────────────
    if tmp_files_bl:
        outfile_bl = args.outfile.replace(".nc", "_BL.nc")
        print("Concatenating BL scans...")
        ds_final_bl = xr.open_mfdataset(tmp_files_bl, combine="nested", concat_dim="time")
        ds_final_bl = drop_allnan_time(ds_final_bl, tb_var="tb")   # ← neu
        ds_final_bl.to_netcdf(outfile_bl)
        ds_final_bl.close()
        for tmp in tmp_files_bl:
            os.remove(tmp)
        print("Done:", outfile_bl)
    else:
        print("No BL scan data to write.")

###################################################

