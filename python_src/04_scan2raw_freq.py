#!/usr/bin/env python3
"""
04_scan2raw_freq.py

Transfer the obstacle mask and the tilt correction derived on the resampled
scan dataset (output of 01 -> 02 -> 03) back onto the original daily MWR L1 files.

Obstacle mask and tilt correction have no time dimension: they are static for
the processed chunk and are defined on an (elevation, azimuth) grid. Therefore
every raw time step is matched by its pointing angles only, not by scan times:

  * zenith samples (elevation >= --zenith-min):  obstacle_flag = 0, tilt_correction = 0
  * off-zenith samples: the nearest (elevation, azimuth) cell of the scan grid
    within --ele-tol / --azi-tol is looked up
        - obstacle_flag   = 1 if the cell has an obstacle value (finite and != 0), else 0
        - tilt_correction = value of the cell, 0 if the cell has none
  * samples that match no grid cell: obstacle_flag = 0, tilt_correction = 0

The original brightness temperatures are corrected in place:
    tb = tb_original + sign * tilt_correction
`tilt_correction` is kept in the file, so the original tb can always be restored
(tb_original = tb - sign * tilt_correction; sign is stated in the attributes).

Variables added to the output files:
  obstacle_flag    (time)             int8, 1 = obstacle, 0 = no obstacle / unknown / zenith
  tilt_correction  (time, frequency)  float32 [K], 0 = no correction available / zenith
  tilt_angle       (time_t)           copied from the scan file (see --copy-vars)
  tilt_azimuth     (time_t, tilt_side) copied from the scan file (see --copy-vars)
Modified:
  tb               (time, frequency)  tilt-corrected (see above)

Examples:
  ./04_scan2raw_freq.py -r "/data/sinthern/MWR_1C01_sinthern_202606*.nc" \\
      -s ../temp/MWR_scans_resamp_temp_tiltcorr.nc -o ../output/

  ./04_scan2raw_freq.py -r day1.nc day2.nc -s scans.nc -o out/ --tilt-sign 1
"""

import argparse
import glob
import os
import sys

import numpy as np
import xarray as xr

ELE_CANDIDATES = ["elevation_angle", "ele", "elevation"]
AZI_CANDIDATES = ["azimuth_angle", "azi", "azimuth"]
SCRIPT = os.path.basename(__file__)


##############################################################################
# Arguments
##############################################################################

def parse_arguments():
    p = argparse.ArgumentParser(
        description="Apply obstacle mask and tilt correction from a processed scan file "
                    "to the original daily MWR L1 files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:" + __doc__.split("Examples:")[1],
    )
    p.add_argument("-r", "--raw", nargs="+",
                   default=["/home/aki/PhD_data/vitII_data/MWR/sinthern/MWR_1C01_sinthern_20260729.nc"],
                   help="Original L1 files: paths, glob patterns (quoted) and/or folders.")
    p.add_argument("-s", "--scan", default="../temp/MWR_scans_resamp_temp_tiltcorr.nc",
                   help="Processed scan file with obs_flag and/or tilt_corr on (elevation, azimuth).")
    p.add_argument("-o", "--outdir", default="../output/",
                   help="Output folder.")
    p.add_argument("--suffix", default="_qc",
                   help="Appended to the original file name (default: '_qc').")
    p.add_argument("--ele-tol", type=float, default=0.3,
                   help="Max. elevation difference [deg] to the scan grid (default: 0.3).")
    p.add_argument("--azi-tol", type=float, default=2.5,
                   help="Max. azimuth difference [deg] to the scan grid (default: 2.5).")
    p.add_argument("--zenith-min", type=float, default=89.0,
                   help="Samples with elevation >= this value count as zenith (default: 89).")
    p.add_argument("--tilt-sign", type=float, choices=[1.0, -1.0], default=None,
                   help="Sign in tb = tb_original + sign * tilt_correction. "
                        "Default: derived from tb_tilt_corr and tb in the scan file, else +1.")
    p.add_argument("--copy-vars", nargs="*", default=["tilt_angle", "tilt_azimuth"],
                   help="Variables of the scan file copied unchanged into every output file "
                        "(default: tilt_angle tilt_azimuth).")
    p.add_argument("--format", default="same",
                   choices=["same", "NETCDF4", "NETCDF4_CLASSIC", "NETCDF3_64BIT", "NETCDF3_CLASSIC"],
                   help="NetCDF format of the output (default: same as the input file).")
    p.add_argument("--overwrite", action="store_true",
                   help="Allow overwriting existing output files (inputs are never overwritten).")
    args = p.parse_args()
    if isinstance(args.raw, str):
        args.raw = [args.raw]
    return args


##############################################################################
# Helpers
##############################################################################

def expand_inputs(items):
    """Expand paths, glob patterns and folders into a sorted, unique list of .nc files."""
    files = []
    for item in items:
        item = os.path.expanduser(item)
        hits = glob.glob(os.path.join(item, "*.nc")) if os.path.isdir(item) else glob.glob(item)
        if not hits:
            print(f"WARNING: no file matches '{item}'")
        for h in hits:
            if h.endswith(".nc"):
                files.append(h)
            else:
                print(f"WARNING: skipping non-NetCDF file '{h}'")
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


def input_format(path):
    try:
        import netCDF4
        with netCDF4.Dataset(path) as nc:
            return nc.data_model
    except Exception:
        return "NETCDF4"


##############################################################################
# Scan file
##############################################################################

def load_scan_info(path, tilt_sign=None, copy_vars=()):
    """Read everything needed from the processed scan file into memory."""
    info = {}
    with xr.open_dataset(path) as ds:
        for dim in ("elevation", "azimuth"):
            if dim not in ds.coords:
                raise KeyError(f"'{path}' has no '{dim}' coordinate.")
        info["ele"] = ds["elevation"].values.astype(float)
        info["azi"] = ds["azimuth"].values.astype(float)

        # period covered by the scan file (only used for a plausibility warning)
        if "scan_bnds" in ds:
            b = ds["scan_bnds"].values.astype("datetime64[ns]")
            info["period"] = (np.nanmin(b), np.nanmax(b)) if (~np.isnat(b)).any() else (None, None)
        elif "time" in ds.coords and np.issubdtype(ds["time"].dtype, np.datetime64):
            t = ds["time"].values.ravel()
            info["period"] = (np.nanmin(t), np.nanmax(t))
        else:
            info["period"] = (None, None)

        # obstacle mask: 1 where the cell has an obstacle value (finite and != 0), else 0
        info["obs"] = None
        if "obs_flag" in ds:
            o = ds["obs_flag"]
            extra = [d for d in o.dims if d not in ("elevation", "azimuth")]
            obs = (o.fillna(0) != 0)
            if extra:
                obs = obs.any(extra)
            info["obs"] = obs.transpose("elevation", "azimuth").values.astype(np.int8)

        # tilt correction on (elevation, azimuth, channel), NaN -> 0
        info["tc"], info["tilt_sign"] = None, None
        if "tilt_corr" in ds:
            tc = ds["tilt_corr"].transpose("elevation", "azimuth", ...).values.astype("float32")
            if tc.ndim != 3:
                raise ValueError(f"tilt_corr must have dims (elevation, azimuth, channel), got {ds['tilt_corr'].dims}")
            info["tc_available"] = np.isfinite(tc).any(axis=-1)
            info["tc"] = np.nan_to_num(tc, nan=0.0)
            info["tc_attrs"] = dict(ds["tilt_corr"].attrs)

            if tilt_sign is None and "tb_tilt_corr" in ds and "tb" in ds:
                d = (ds["tb_tilt_corr"] - ds["tb"])
                if "time" in d.dims:
                    d = d.median("time", skipna=True)
                d = d.transpose("elevation", "azimuth", ...).values
                m = np.isfinite(d) & np.isfinite(tc) & (np.abs(tc) > 1e-6)
                if m.any():
                    plus = np.nanmedian(np.abs(d[m] - tc[m]))
                    minus = np.nanmedian(np.abs(d[m] + tc[m]))
                    tilt_sign = 1.0 if plus <= minus else -1.0
                    print(f"  tilt sign derived from scan file: tb = tb_original "
                          f"{'+' if tilt_sign > 0 else '-'} tilt_correction")
            if tilt_sign is None:
                tilt_sign = 1.0
                print("  WARNING: tilt sign could not be derived from the scan file – assuming "
                      "tb = tb_original + tilt_correction (set --tilt-sign to be explicit).")
            info["tilt_sign"] = float(tilt_sign)

        # variables copied unchanged (tilt_angle, tilt_azimuth, ...)
        info["copy"] = {}
        for v in copy_vars:
            if v not in ds:
                print(f"  WARNING: '{v}' not found in scan file – not copied.")
                continue
            if any(d in ("elevation", "azimuth", "time") for d in ds[v].dims):
                print(f"  WARNING: '{v}' has dims {ds[v].dims} (grid/time dims are not allowed) – not copied.")
                continue
            da = ds[v].load().copy()
            da.encoding = {}
            info["copy"][v] = da

    if info["obs"] is None and info["tc"] is None:
        raise KeyError(f"'{path}' contains neither 'obs_flag' nor 'tilt_corr'.")
    return info


##############################################################################
# Raw files
##############################################################################

def process_file(path, info, args):
    base, ext = os.path.splitext(os.path.basename(path))
    out_path = os.path.join(args.outdir, f"{base}{args.suffix}{ext}")
    if os.path.abspath(out_path) == os.path.abspath(path):
        raise ValueError("Output would overwrite the input file. Use another --outdir or a non-empty --suffix.")
    if os.path.exists(out_path) and not args.overwrite:
        print(f"  skip (exists, use --overwrite): {out_path}")
        return None

    with xr.open_dataset(path) as ds_in:
        ds = ds_in.load()

    if "tilt_correction" in ds or ds["tb"].attrs.get("tilt_corrected") == "yes":
        raise ValueError("input is already tilt-corrected (would correct twice).")
    for v in info["copy"]:
        if v in ds:
            raise ValueError(f"input already contains '{v}'.")

    ele_var = find_var(ds, ELE_CANDIDATES, "elevation")
    azi_var = find_var(ds, AZI_CANDIDATES, "azimuth")
    if "tb" not in ds:
        raise KeyError("no 'tb' variable.")
    chan_dim = [d for d in ds["tb"].dims if d != "time"][0]
    n_t, n_ch = ds.sizes["time"], ds.sizes[chan_dim]

    # plausibility: raw file should lie inside the period of the scan file
    t = ds["time"].values.astype("datetime64[ns]")
    p0, p1 = info["period"]
    if p0 is not None and (t.max() < p0 or t.min() > p1):
        print(f"  WARNING: {os.path.basename(path)} ({t.min()} – {t.max()}) lies outside the scan file "
              f"period ({p0} – {p1}); masks are applied anyway.")

    # ── angle matching (off-zenith only) ──────────────────────────────────────
    ele = ds[ele_var].values.astype(float)
    azi = ds[azi_var].values.astype(float)
    zenith = ele >= args.zenith_min
    ke, de = nearest_on_grid(ele, info["ele"])
    ka, da = nearest_on_grid(azi, info["azi"], circular=True)
    match = (~zenith) & (de <= args.ele_tol) & (da <= args.azi_tol)

    comp = {"zlib": True, "complevel": 4}
    encoding = {}
    stats = {"off-zenith": int((~zenith & np.isfinite(ele)).sum()), "matched": int(match.sum())}

    # ── obstacle flag ─────────────────────────────────────────────────────────
    if info["obs"] is not None:
        obs = np.zeros(n_t, dtype=np.int8)
        obs[match] = info["obs"][ke[match], ka[match]]
        ds["obstacle_flag"] = xr.DataArray(obs, dims=("time",), attrs={
            "long_name": "obstacle flag from azimuth-scan analysis",
            "units": "1",
            "flag_values": np.array([0, 1], dtype=np.int8),
            "flag_meanings": "no_obstacle_or_unknown obstacle",
            "comment": "Assigned by pointing angle (nearest elevation/azimuth of the scan grid within "
                       f"{args.ele_tol} deg / {args.azi_tol} deg). 0 also for zenith samples and for "
                       "angles not covered by the scan grid.",
            "source_file": os.path.basename(args.scan),
        })
        encoding["obstacle_flag"] = {**comp, "_FillValue": None}
        stats["obstacle"] = int(obs.sum())

    # ── tilt correction, applied in place to tb ──────────────────────────────
    if info["tc"] is not None:
        tc = info["tc"]
        if tc.shape[-1] != n_ch:
            raise ValueError(f"tilt_corr has {tc.shape[-1]} channels, the raw file has {n_ch}.")
        corr = np.zeros((n_t, n_ch), dtype=np.float32)
        corr[match] = tc[ke[match], ka[match], :]
        sign = info["tilt_sign"]
        sgn = "+" if sign > 0 else "-"

        tb_da = ds["tb"]
        tb_dims = tb_da.dims
        tb = tb_da.transpose("time", chan_dim).values
        tb_new = (tb + sign * corr).astype(tb.dtype, copy=False)
        attrs = dict(tb_da.attrs)
        attrs["tilt_corrected"] = "yes"
        attrs["comment"] = ((attrs["comment"] + " ") if attrs.get("comment") else "") + \
            f"Tilt-corrected: tb = tb_original {sgn} tilt_correction ({SCRIPT})."
        ds["tb"] = tb_da.copy(data=xr.DataArray(tb_new, dims=("time", chan_dim))
                              .transpose(*tb_dims).values)
        ds["tb"].attrs = attrs

        ds["tilt_correction"] = xr.DataArray(corr, dims=("time", chan_dim), attrs={
            "long_name": "tilt correction applied to tb",
            "units": "K",
            "comment": f"tb = tb_original {sgn} tilt_correction, i.e. tb_original = tb "
                       f"{'-' if sign > 0 else '+'} tilt_correction. Assigned by pointing angle "
                       f"(nearest elevation/azimuth of the scan grid within {args.ele_tol} deg / "
                       f"{args.azi_tol} deg). 0 for zenith samples and for angles without a correction.",
            "source_file": os.path.basename(args.scan),
        })
        encoding["tilt_correction"] = {**comp, "_FillValue": None}
        nz = np.abs(corr).max(axis=1) > 0
        stats["corrected"] = int(nz.sum())
        stats["max_abs_corr"] = float(np.abs(corr).max()) if n_t else 0.0

    # ── copied scan variables (tilt_angle, tilt_azimuth) ─────────────────────
    for v, da in info["copy"].items():
        ds[v] = da
        encoding[v] = {"_FillValue": None}
        for c in da.coords:
            ds[c].encoding = {}
            if np.issubdtype(ds[c].dtype, np.datetime64):
                encoding[c] = {"units": "seconds since 1970-01-01 00:00:00", "dtype": "float64",
                               "calendar": "standard"}

    hist = ds.attrs.get("history", "")
    ds.attrs["history"] = (hist + "\n" if hist else "") + \
        f"{np.datetime64('now')}: obstacle flag and tilt correction (applied to tb) added by " \
        f"{SCRIPT} from {os.path.basename(args.scan)}"

    fmt = input_format(path) if args.format == "same" else args.format
    tmp = out_path + ".tmp"
    try:
        ds.to_netcdf(tmp, format=fmt, encoding=encoding)
        os.replace(tmp, out_path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

    msg = (f"  {os.path.basename(path)}: {n_t:,} samples, {stats['off-zenith']:,} off-zenith, "
           f"{stats['matched']:,} on scan grid")
    if "obstacle" in stats:
        msg += f", obstacle {stats['obstacle']:,}"
    if "corrected" in stats:
        msg += f", tilt-corrected {stats['corrected']:,} (max |corr| {stats['max_abs_corr']:.2f} K)"
    print(msg + f"  [{fmt}] -> {out_path}")
    return out_path


##############################################################################
# Main
##############################################################################

def main():
    args = parse_arguments()
    files = expand_inputs(args.raw)
    os.makedirs(args.outdir, exist_ok=True)

    print(f"Scan file: {args.scan}")
    info = load_scan_info(args.scan, tilt_sign=args.tilt_sign, copy_vars=args.copy_vars)
    print(f"  grid: {len(info['ele'])} elevations {np.round(info['ele'], 1).tolist()}, "
          f"{len(info['azi'])} azimuths")
    if info["obs"] is not None:
        print(f"  obs_flag: {int(info['obs'].sum())} of {info['obs'].size} grid cells flagged")
    else:
        print("  obs_flag: not in scan file")
    if info["tc"] is not None:
        print(f"  tilt_corr: available for {int(info['tc_available'].sum())} of "
              f"{info['tc_available'].size} grid cells")
    else:
        print("  tilt_corr: not in scan file")
    print(f"  copied variables: {list(info['copy']) or '–'}")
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
