#!/usr/bin/env python3
"""
add_scan_flags_to_raw.py

Bring the obstacle mask and the tilt correction derived on the resampled
azimuth-scan dataset (output of preproc_resample2scan_freq.py + follow-up
processing) back onto the original daily MWR L1 files.

For every raw time step the script
  1. finds the azimuth scan it belongs to via `scan_bnds` (start/end time of each scan),
  2. finds the nearest (elevation, azimuth) cell of the scan grid,
  3. copies `obs_flag` and `tilt_corr` of that cell to the raw time step,
and writes the original file plus the new variables into an output folder.

Supported raw formats (detected automatically):
  * ACTRIS / E-PROFILE (mwrpy):  tb(time, frequency), elevation_angle, azimuth_angle
  * HDCP2 / RPG:                 tb(time, n_freq),    ele, azi

New variables in the output files:
  obstacle_flag    (time)            1 = obstacle, 0 = clear, NaN = not evaluated
  tilt_correction  (time, channel)   correction in K, NaN = not available
  tb_tilt_corr     (time, channel)   tb + sign * tilt_correction
  in_azimuth_scan  (time)            1 = sample belongs to an azimuth scan in the scan file
  scan_index       (time)            index of that scan in the scan file (-1 = none)
  scan_<var>       (time)            optional, time-only scan variables (see --time-vars)

Examples:
  # one month, pattern (quote it, so the script expands it):
  ./add_scan_flags_to_raw.py -r "/data/vettweiss/MWR_1C01_vettweiss_202605*.nc" \
      -s ~/PhD_data/scans/MWR_scans_vettweiss_may26_processed.nc -o ~/PhD_data/qc_out/

  # explicit list of files:
  ./add_scan_flags_to_raw.py -r day1.nc day2.nc day3.nc -s scans.nc -o out/

  # additionally map the scan cloud flag back:
  ./add_scan_flags_to_raw.py -r "raw/*.nc" -s scans.nc -o out/ --time-vars comb_flag
"""

import argparse
import glob
import os
import sys

import numpy as np
import xarray as xr

ELE_CANDIDATES = ["elevation_angle", "ele", "elevation"]
AZI_CANDIDATES = ["azimuth_angle", "azi", "azimuth"]


##############################################################################
# Arguments
##############################################################################

def parse_arguments():
    p = argparse.ArgumentParser(
        description="Map obstacle mask and tilt correction from a resampled scan file "
                    "back onto the original daily MWR L1 files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Examples:")[1] if "Examples:" in __doc__ else None,
    )
    p.add_argument("-r", "--raw", nargs="+",
                   help="Original L1 files: one or more paths and/or glob patterns "
                        "(quote patterns, e.g. \"MWR_1C01_*_202605*.nc\").",
                    default=["/home/aki/PhD_data/vitII_data/MWR/sinthern/MWR_1C01_sinthern_20260729.nc"])
    p.add_argument("-s", "--scan",
                   help="Processed scan file containing scan_bnds, obs_flag and/or tilt_corr.",
                   default="../temp/MWR_scans_resamp_temp_tiltcorr.nc")
    p.add_argument("-o", "--outdir",
                   help="Output folder for the original files plus new variables.",
                   default="../output/")
    p.add_argument("--suffix", default="_qc",
                   help="Appended to the original file name (default: '_qc'). "
                        "Use '' to keep the original name.")
    p.add_argument("--ele-tol", type=float, default=0.3,
                   help="Max. elevation difference [deg] to the scan grid (default: 0.3).")
    p.add_argument("--azi-tol", type=float, default=2.5,
                   help="Max. azimuth difference [deg] to the scan grid (default: 2.5).")
    p.add_argument("--all-matching", action="store_true",
                   help="Apply obstacle flag / tilt correction to ALL raw samples whose angles "
                        "match the scan grid, not only to samples inside a scan interval.")
    p.add_argument("--tilt-sign", type=float, choices=[1.0, -1.0], default=None,
                   help="Sign in tb_tilt_corr = tb + sign * tilt_correction. "
                        "Default: derived from tb_tilt_corr and tb in the scan file.")
    p.add_argument("--fill-uncorrected", action="store_true",
                   help="Where no tilt correction is available, copy the original tb into "
                        "tb_tilt_corr instead of NaN.")
    p.add_argument("--time-vars", nargs="*", default=[],
                   help="Time-only variables of the scan file to map back as well "
                        "(e.g. comb_flag std10_before). Written as scan_<name>.")
    p.add_argument("--overwrite", action="store_true",
                   help="Allow overwriting existing output files (never overwrites inputs).")
    return p.parse_args()


##############################################################################
# Helpers
##############################################################################

def expand_inputs(items):
    """Expand paths and glob patterns into a sorted, unique list of files."""
    files = []
    for item in items:
        item = os.path.expanduser(item)
        hits = glob.glob(item)
        if not hits and os.path.isfile(item):
            hits = [item]
        if not hits:
            print(f"WARNING: no file matches '{item}'")
        files.extend(hits)
    files = sorted({os.path.abspath(f) for f in files})
    if not files:
        sys.exit("ERROR: no raw input files found.")
    return files


def find_var(ds, candidates, what):
    for c in candidates:
        if c in ds.variables:
            return c
    raise KeyError(f"No {what} variable found (tried {candidates}).")


def nearest_on_grid(values, grid, circular=False):
    """Index of the nearest grid value and the absolute distance (inf for NaN input)."""
    values = np.asarray(values, dtype=float)
    diff = values[:, None] - np.asarray(grid, dtype=float)[None, :]
    if circular:
        diff = (diff + 180.0) % 360.0 - 180.0
    dist = np.abs(diff)
    dist[~np.isfinite(values)] = np.inf
    k = np.argmin(dist, axis=1)
    return k, dist[np.arange(len(values)), k]


def assign_scans(t, start, end):
    """For each time t, the position of the scan interval [start, end] containing it (-1 = none).
    start/end must be sorted by start."""
    i = np.searchsorted(start, t, side="right") - 1
    inside = i >= 0
    inside[inside] &= t[inside] <= end[i[inside]]
    i[~inside] = -1
    return i


##############################################################################
# Scan file
##############################################################################

def load_scan_info(path, tilt_sign=None, time_vars=()):
    """Read everything needed from the processed scan file into memory."""
    info = {}
    with xr.open_dataset(path) as ds:
        if "scan_bnds" not in ds:
            raise KeyError(f"'{path}' has no 'scan_bnds' – rerun the resampling with scan bounds.")
        for dim in ("elevation", "azimuth"):
            if dim not in ds.coords:
                raise KeyError(f"'{path}' has no '{dim}' coordinate.")

        bnds = ds["scan_bnds"].values.astype("datetime64[ns]")
        ok = ~np.isnat(bnds).any(axis=1)
        order = np.argsort(bnds[ok, 0])
        info["start"] = bnds[ok][order, 0]
        info["end"] = bnds[ok][order, 1]
        info["scan_time_index"] = np.flatnonzero(ok)[order]     # position on the scan time axis
        info["n_scans"] = int(ok.sum())
        info["period"] = (info["start"].min(), info["end"].max()) if ok.any() else (None, None)

        info["ele"] = ds["elevation"].values.astype(float)
        info["azi"] = ds["azimuth"].values.astype(float)

        info["obs_flag"] = None
        if "obs_flag" in ds:
            info["obs_flag"] = ds["obs_flag"].transpose("elevation", "azimuth").values.astype("float32")

        info["tilt_corr"], info["tilt_sign"] = None, None
        if "tilt_corr" in ds:
            tc = ds["tilt_corr"].transpose("elevation", "azimuth", ...).values.astype("float32")
            info["tilt_corr"] = tc
            if tilt_sign is None and "tb_tilt_corr" in ds and "tb" in ds:
                d = (ds["tb_tilt_corr"] - ds["tb"]).median("time", skipna=True)
                d = d.transpose("elevation", "azimuth", ...).values
                m = np.isfinite(d) & np.isfinite(tc) & (np.abs(tc) > 1e-6)
                if m.any():
                    plus = np.nanmedian(np.abs(d[m] - tc[m]))
                    minus = np.nanmedian(np.abs(d[m] + tc[m]))
                    tilt_sign = 1.0 if plus <= minus else -1.0
                    print(f"  tilt sign derived from scan file: tb_tilt_corr = tb {'+' if tilt_sign > 0 else '-'} tilt_corr")
            if tilt_sign is None:
                tilt_sign = 1.0
                print("  WARNING: tilt sign could not be derived – assuming tb_tilt_corr = tb + tilt_corr "
                      "(use --tilt-sign to set it explicitly).")
            info["tilt_sign"] = float(tilt_sign)

        info["time_vars"] = {}
        for v in time_vars:
            if v in ds and ds[v].dims == ("time",):
                info["time_vars"][v] = (ds[v].values, dict(ds[v].attrs))
            else:
                print(f"  WARNING: time variable '{v}' not found in scan file (or not 1-D in time) – skipped.")

    if info["obs_flag"] is None and info["tilt_corr"] is None:
        raise KeyError(f"'{path}' contains neither 'obs_flag' nor 'tilt_corr'.")
    return info


##############################################################################
# Raw files
##############################################################################

def process_file(path, info, args):
    base, ext = os.path.splitext(os.path.basename(path))
    out_path = os.path.join(args.outdir, f"{base}{args.suffix}{ext}")
    if os.path.abspath(out_path) == os.path.abspath(path):
        raise ValueError(f"Output would overwrite the input file '{path}'. "
                         f"Choose another --outdir or a non-empty --suffix.")
    if os.path.exists(out_path) and not args.overwrite:
        print(f"  skip (exists, use --overwrite): {out_path}")
        return None

    with xr.open_dataset(path) as ds_in:
        ds = ds_in.load()

    ele_var = find_var(ds, ELE_CANDIDATES, "elevation")
    azi_var = find_var(ds, AZI_CANDIDATES, "azimuth")
    if "tb" not in ds:
        raise KeyError(f"'{path}' has no 'tb' variable.")
    chan_dim = [d for d in ds["tb"].dims if d != "time"][0]
    n_t, n_ch = ds.sizes["time"], ds.sizes[chan_dim]

    t = ds["time"].values.astype("datetime64[ns]")
    scan_pos = assign_scans(t, info["start"], info["end"])
    in_scan = scan_pos >= 0

    ke, de = nearest_on_grid(ds[ele_var].values, info["ele"])
    ka, da = nearest_on_grid(ds[azi_var].values, info["azi"], circular=True)
    angle_match = (de <= args.ele_tol) & (da <= args.azi_tol)
    use = angle_match if args.all_matching else (angle_match & in_scan)

    comp = dict(zlib=True, complevel=4)
    encoding = {}

    # ── Obstacle flag ─────────────────────────────────────────────────────────
    if info["obs_flag"] is not None:
        obs = np.full(n_t, np.nan, dtype=np.float32)
        obs[use] = info["obs_flag"][ke[use], ka[use]]
        ds["obstacle_flag"] = xr.DataArray(obs, dims=("time",), attrs={
            "long_name": "Obstacle flag mapped from azimuth-scan analysis",
            "units": "1",
            "comment": "1 = obstacle, 0 = clear, NaN = not evaluated (sample outside the scan grid"
                       + ("" if args.all_matching else " or outside an azimuth scan") + ").",
            "source_file": os.path.basename(args.scan),
        })
        encoding["obstacle_flag"] = comp

    # ── Tilt correction ───────────────────────────────────────────────────────
    if info["tilt_corr"] is not None:
        tc = info["tilt_corr"]
        if tc.shape[-1] != n_ch:
            raise ValueError(f"tilt_corr has {tc.shape[-1]} channels, '{path}' has {n_ch}.")
        corr = np.full((n_t, n_ch), np.nan, dtype=np.float32)
        corr[use] = tc[ke[use], ka[use], :]
        sign = info["tilt_sign"]
        tb = ds["tb"].transpose("time", chan_dim).values
        tbc = tb + sign * corr
        if args.fill_uncorrected:
            tbc = np.where(np.isnan(corr), tb, tbc)

        ds["tilt_correction"] = xr.DataArray(corr, dims=("time", chan_dim), attrs={
            "long_name": "Tilt correction mapped from azimuth-scan analysis",
            "units": "K",
            "comment": f"tb_tilt_corr = tb {'+' if sign > 0 else '-'} tilt_correction; "
                       "NaN = no correction available for this sample.",
            "source_file": os.path.basename(args.scan),
        })

        '''
        ds["tb_tilt_corr"] = xr.DataArray(tbc.astype(np.float32), dims=("time", chan_dim), attrs={
            "long_name": "Tilt-corrected brightness temperature",
            "units": ds["tb"].attrs.get("units", "K"),
            "comment": ("Original tb where no correction is available."
                        if args.fill_uncorrected else "NaN where no correction is available."),
        })
        encoding["tb_tilt_corr"] = comp
        '''
        encoding["tilt_correction"] = comp
        

    '''
    # ── Scan membership ───────────────────────────────────────────────────────
    scan_idx = np.full(n_t, -1, dtype=np.int32)
    scan_idx[in_scan] = info["scan_time_index"][scan_pos[in_scan]]
    ds["in_azimuth_scan"] = xr.DataArray(in_scan.astype(np.int8), dims=("time",), attrs={
        "long_name": "Sample belongs to an azimuth scan of the scan file",
        "units": "1", "flag_values": np.array([0, 1], dtype=np.int8),
        "flag_meanings": "outside_scan inside_scan"})
    ds["scan_index"] = xr.DataArray(scan_idx, dims=("time",), attrs={
        "long_name": "Index of the azimuth scan on the time axis of the scan file",
        "units": "1", "comment": "-1 = sample not part of any scan.",
        "source_file": os.path.basename(args.scan)})
    '''

    # ── Optional time-only scan variables ─────────────────────────────────────
    for v, (vals, attrs) in info["time_vars"].items():
        out = np.full(n_t, np.nan, dtype=np.float32)
        out[in_scan] = np.asarray(vals, dtype=float)[scan_idx[in_scan]]
        name = f"scan_{v}"
        ds[name] = xr.DataArray(out, dims=("time",), attrs={
            **{k: a for k, a in attrs.items() if k != "_FillValue"},
            "comment": f"Value of '{v}' of the azimuth scan containing this sample; NaN outside scans.",
            "source_file": os.path.basename(args.scan)})
        encoding[name] = comp

    hist = ds.attrs.get("history", "")
    ds.attrs["history"] = (hist + "\n" if hist else "") + \
        f"{np.datetime64('now')}: obstacle flag / tilt correction added by add_scan_flags_to_raw.py " \
        f"from {os.path.basename(args.scan)}"

    tmp = out_path + ".tmp"
    ds.to_netcdf(tmp, format="NETCDF4_CLASSIC",encoding=encoding)
    os.replace(tmp, out_path)

    n_use = int(use.sum())
    obs_frac = (100 * np.nanmean(ds["obstacle_flag"].values[use])
                if "obstacle_flag" in ds and n_use else np.nan)
    print(f"  {os.path.basename(path)}: {n_t:,} samples, {int(in_scan.sum()):,} in scans, "
          f"{n_use:,} mapped, obstacle {obs_frac:.1f} % of mapped -> {out_path}")
    ds.close()
    return out_path


##############################################################################
# Main
##############################################################################

def main():
    args = parse_arguments()
    files = expand_inputs(args.raw)
    os.makedirs(args.outdir, exist_ok=True)

    print(f"Scan file: {args.scan}")
    info = load_scan_info(args.scan, tilt_sign=args.tilt_sign, time_vars=args.time_vars)
    t0, t1 = info["period"]
    print(f"  {info['n_scans']} scans from {t0} to {t1}; grid: {len(info['ele'])} elevations "
          f"{np.round(info['ele'], 1).tolist()}, {len(info['azi'])} azimuths")
    print(f"  obs_flag: {'yes' if info['obs_flag'] is not None else 'no'} | "
          f"tilt_corr: {'yes' if info['tilt_corr'] is not None else 'no'}")
    print(f"Raw files: {len(files)}  ->  {os.path.abspath(args.outdir)}")

    written, failed = [], []
    for f in files:
        try:
            out = process_file(f, info, args)
            if out:
                written.append(out)
        except Exception as e:                       # keep going with the other files
            print(f"  ERROR in {os.path.basename(f)}: {e}")
            failed.append(f)

    print(f"\nDone: {len(written)} written, {len(failed)} failed.")
    if failed:
        print("Failed files:\n  " + "\n  ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
