#!/usr/bin/env python3
"""
05_process_single_day.py

Per-day processing step after 04_scan2raw_freq.py.

Loads the quality-controlled day file (output of 04) and the matching original
raw day file, applies the modifications in `modify_dataset()` and writes the
result next to the QC file with an additional suffix:

    MWR_1C01_<site>_<YYYYMMDD>_qc.nc  ->  MWR_1C01_<site>_<YYYYMMDD>_qc.nc

Examples:
  ./05_process_single_day.py -r raw/MWR_1C01_vettweiss_20260610.nc \\
                             -q output/MWR_1C01_vettweiss_20260610_qc.nc
  ./05_process_single_day.py -r raw.nc -q qc.nc -o other_folder/ --overwrite
"""

import argparse
import os
import sys

import numpy as np
import xarray as xr

SCRIPT = os.path.basename(__file__)


##############################################################################
# Modifications – put the per-day processing here
##############################################################################

def modify_dataset(ds_qc, ds_raw, day):
    """
    Modify the QC dataset of one day.

    ds_qc   : quality-controlled day dataset (output of 04, tb already tilt-corrected)
    ds_raw  : original raw day dataset (unchanged input, read-only reference)
    day     : "YYYYMMDD" string

    Must return the dataset that is written to *_dayproc.nc.
    Both datasets are fully loaded into memory; the files are already closed.
    """
    # ── ADD YOUR MODIFICATIONS HERE ──────────────────────────────────────
    # Examples:
    #   ds_qc["tb_original"] = ds_raw["tb"]                       # keep original TBs
    #   ds_qc["tb"] = ds_qc["tb"].where(ds_qc["obstacle_flag"] == 0)   # mask obstacles
    #   ds_qc["my_var"] = xr.DataArray(..., dims=("time",), attrs={"long_name": "...", "units": "..."})
    # ─────────────────────────────────────────────────────────────────────

    return ds_qc


##############################################################################
# Helpers
##############################################################################

def parse_arguments():
    p = argparse.ArgumentParser(
        description="Per-day processing of a QC file together with its raw file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:" + __doc__.split("Examples:")[1],
    )
    p.add_argument("-r", "--raw", required=True, help="Original raw day file.")
    p.add_argument("-q", "--qc", required=True, help="Quality-controlled day file (output of 04).")
    p.add_argument("-o", "--outdir", default=None,
                   help="Output folder (default: folder of the QC file).")
    p.add_argument("--suffix", default="",
                   help="Appended to the QC file name (default: '' = update the QC file in place).")
    p.add_argument("--no-overwrite", action="store_true",
                   help="Do not overwrite an existing output file.")
    p.add_argument("--force", action="store_true",
                   help="Process again even if the file was already processed by this script.")
    return p.parse_args()


def day_of(path):
    import re
    m = re.search(r"(\d{8})", os.path.basename(path))
    return m[1] if m else "unknown"


def input_format(path):
    try:
        import netCDF4
        with netCDF4.Dataset(path) as nc:
            return nc.data_model
    except Exception:
        return "NETCDF4"


def load(path):
    with xr.open_dataset(path) as ds:
        return ds.load()


##############################################################################
# Main
##############################################################################

def main():
    args = parse_arguments()
    for f in (args.raw, args.qc):
        if not os.path.isfile(f):
            sys.exit(f"ERROR: file not found: {f}")

    outdir = args.outdir or os.path.dirname(os.path.abspath(args.qc))
    os.makedirs(outdir, exist_ok=True)
    base, ext = os.path.splitext(os.path.basename(args.qc))
    out_path = os.path.join(outdir, f"{base}{args.suffix}{ext}")
    if os.path.abspath(out_path) == os.path.abspath(args.raw):
        sys.exit("ERROR: output would overwrite the raw input file.")
    if os.path.exists(out_path) and args.no_overwrite:
        print(f"  skip (exists, --no-overwrite): {out_path}")
        return

    day = day_of(args.qc)
    if day != day_of(args.raw):
        print(f"  WARNING: dates differ – raw {day_of(args.raw)}, qc {day}")

    ds_qc, ds_raw = load(args.qc), load(args.raw)
    if ds_qc.attrs.get("dayproc") == "done" and not args.force:
        print(f"  [day {day_of(args.qc)}] already processed by {SCRIPT} – skipped (use --force).")
        return
    if ds_qc.sizes.get("time") != ds_raw.sizes.get("time") or \
            not np.array_equal(ds_qc["time"].values, ds_raw["time"].values):
        print("  WARNING: time axes of raw and QC file differ.")

    ds_out = modify_dataset(ds_qc, ds_raw, day)
    if not isinstance(ds_out, xr.Dataset):
        sys.exit("ERROR: modify_dataset() must return an xarray.Dataset.")

    hist = ds_out.attrs.get("history", "")
    ds_out.attrs["history"] = (hist + "\n" if hist else "") + \
        f"{np.datetime64('now')}: per-day processing by {SCRIPT} (raw: {os.path.basename(args.raw)})"

    ds_out.attrs["dayproc"] = "done"
    tmp = out_path + ".tmp"
    try:
        ds_out.to_netcdf(tmp, format=input_format(args.qc))
        os.replace(tmp, out_path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    print(f"  [day {day}] -> {out_path}")


if __name__ == "__main__":
    main()
