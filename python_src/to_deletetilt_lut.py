#! /usr/bin/env python3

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
# Approximation of the tilt signal from RTTOV-gb samples (lookup table)
##############################################################################
#
# Opposite-azimuth difference for an elevation offset delta = tilt * cos(phi - phi0):
#     F(theta, delta) = TB(theta + delta) - TB(theta - delta)
# F is odd in delta, so per elevation and channel:
#     F(theta, delta) ~ p1(theta) * delta + p3(theta) * delta**3
# p1 = 2 dTB/dtheta (linear part), p3 = nonlinear correction (small for tilts < 1 deg).
# Amplitude of the cos curve: A(theta, tilt) = |F(theta, tilt)|.
##############################################################################

TILT_LUT_FILE = os.path.expanduser("~/PhD_data/tilt_lut_rttovgb.npz")


def build_tilt_lut(args, eles=None, taus=None, min_ang=1.0, chunk=400,
                   outfile=TILT_LUT_FILE, plot=True):
    """Sample TB(theta +- tau) with RTTOV-gb for elevations 3-88 deg and tilts `taus`,
    fit F = p1*tau + p3*tau**3 per elevation and channel and save the table."""
    if eles is None:
        eles = np.unique(np.round(np.r_[np.arange(3.0, 10.0, 0.2), np.arange(10.0, 30.0, 0.5),
                                        np.arange(30.0, 88.01, 2.0),
                                        [30.0, 19.2, 15.0, 14.4, 11.4, 10.0, 8.4, 6.6,
                                         5.4, 5.0, 4.8, 4.2]], 2))
    if taus is None:
        taus = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0])
    eles, taus = np.asarray(eles, float), np.asarray(taus, float)

    E, T = np.meshgrid(eles, taus, indexing="ij")              # (n_ele, n_tau)
    ok = (E - T >= min_ang) & (E + T <= 90.0)
    angs = np.r_[(E + T)[ok], (E - T)[ok]]
    print(f"RTTOV-gb: {len(angs)} profiles ({len(eles)} elevations x {len(taus)} tilts x 2)")

    tbs = np.vstack([calc_TBs4_72_cases(args, angs=angs[i:i + chunk])
                     for i in range(0, len(angs), chunk)])
    n, n_ch = int(ok.sum()), tbs.shape[1]
    F = np.full(E.shape + (n_ch,), np.nan)
    F[ok] = tbs[:n] - tbs[n:]                                   # TB(theta+tau) - TB(theta-tau)

    p1, p3 = np.full((len(eles), n_ch), np.nan), np.full((len(eles), n_ch), np.nan)
    err_lin, err_cub = np.full((len(eles), n_ch), np.nan), np.full((len(eles), n_ch), np.nan)
    for i in range(len(eles)):
        m = ok[i]
        if m.sum() < 3:
            continue
        t, y = taus[m], F[i, m, :]
        (p1[i], p3[i]), *_ = np.linalg.lstsq(np.column_stack([t, t ** 3]), y, rcond=None)
        lin = np.linalg.lstsq(t[:, None], y, rcond=None)[0][0]            # linear-only fit
        scale = np.maximum(np.abs(y).max(axis=0), 1e-6)
        err_cub[i] = np.abs(y - (np.outer(t, p1[i]) + np.outer(t ** 3, p3[i]))).max(axis=0) / scale
        err_lin[i] = np.abs(y - np.outer(t, lin)).max(axis=0) / scale

    np.savez(os.path.expanduser(outfile), eles=eles, taus=taus, F=F, p1=p1, p3=p3,
             err_lin=err_lin, err_cub=err_cub)
    print(f"Saved: {outfile}")
    print(f"max. relative error  linear fit: {100 * np.nanmax(err_lin[:, :9]):.2f} %  |  "
          f"linear+cubic fit: {100 * np.nanmax(err_cub[:, :9]):.2f} %  (channels 0-8)")

    if plot:
        plot_tilt_lut(outfile)
    return eles, p1, p3


class TiltLUT:
    """Fast replacement of RTTOV-gb for the tilt signal (interpolates p1, p3 in elevation)."""

    def __init__(self, path=TILT_LUT_FILE):
        d = np.load(os.path.expanduser(path))
        self.eles, self.p1, self.p3 = d["eles"], d["p1"], d["p3"]

    def coeffs(self, ele):
        e = np.clip(float(ele), self.eles[0], self.eles[-1])
        p1 = np.array([np.interp(e, self.eles, self.p1[:, c]) for c in range(self.p1.shape[1])])
        p3 = np.array([np.interp(e, self.eles, self.p3[:, c]) for c in range(self.p3.shape[1])])
        return p1, p3

    def dtb(self, ele, delta):
        """F(ele, delta) = TB(ele + delta) - TB(ele - delta) -> (len(delta), n_chan)."""
        p1, p3 = self.coeffs(ele)
        d = np.atleast_1d(np.asarray(delta, float))[:, None]
        return d * p1[None, :] + d ** 3 * p3[None, :]

    def amplitude(self, ele, tilt):
        """Amplitude A of dTB = A cos(phi - phi0) for a given tilt [K], per channel."""
        return np.abs(self.dtb(ele, [tilt])[0])

    def dtb_dele(self, ele):
        """dTB/d(elevation) [K/deg] per channel (linear part)."""
        return self.coeffs(ele)[0] / 2.0


def plot_tilt_lut(path=TILT_LUT_FILE, chans=(0, 3, 6, 7, 8)):
    d = np.load(os.path.expanduser(path))
    eles, taus, F, p1, p3 = d["eles"], d["taus"], d["F"], d["p1"], d["p3"]
    cols = ["#000000", "#E69F00", "#009E73", "#CC79A7", "#0072B2"]
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
    for c, col in zip(chans, cols):
        axs[0].plot(eles, -p1[:, c] / 2, color=col, label=f" GHz")
        axs[1].plot(eles, 100 * d["err_lin"][:, c], color=col, ls="--")
        axs[1].plot(eles, 100 * d["err_cub"][:, c], color=col)
    axs[0].set(xscale="log", yscale="log", xlabel="Elevation [°]", ylabel="−dTB/dθ [K/°]",
               title="Sensitivity to elevation offset")
    axs[0].legend(fontsize=8)
    axs[1].set(xscale="log", xlabel="Elevation [°]", ylabel="max. relative error [%]",
               title="Fit error: linear (dashed) vs. linear + cubic (solid)")
    c = 6
    for e, col in zip([4.2, 5.0, 10.0, 15.0, 30.0], cols):
        i = int(np.argmin(np.abs(eles - e)))
        t = np.linspace(0, taus.max(), 100)
        axs[2].plot(taus, np.abs(F[i, :, c]), "o", color=col, ms=4)
        axs[2].plot(t, np.abs(p1[i, c] * t + p3[i, c] * t ** 3), color=col, label=f"{eles[i]:g}°")
    axs[2].set(xlabel="Tilt angle [°]", ylabel="Amplitude A [K]",
               title=f"A(tilt) at  GHz: RTTOV (points) vs. fit")
    axs[2].legend(fontsize=8)
    fname = os.path.expanduser(path).replace(".npz", ".png")
    fig.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fname}")
