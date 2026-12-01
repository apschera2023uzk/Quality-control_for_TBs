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

def clear_dataset(ds_in):
    
    n_time = ds_in.sizes["time"]
    clear_mask = np.ones(n_time, dtype=bool)  # alle True = behalten

    if "liquid_cloud_flag" in ds_in:
        cf = ds_in["liquid_cloud_flag"].values
        clear_mask &= (cf == 0)
    else:
        print("Info: liquid_cloud_flag nicht im Dataset — kein Cloud-Filter.")

    if "rainfall_rate" in ds_in:
        rr = ds_in["rainfall_rate"].values
        fill = 9.96921e+36
        rr_clean = np.where(np.abs(rr) >= fill, 0.0, rr)  # FillValue als 0 behandeln
        clear_mask &= (rr_clean == 0)
    else:
        print("Info: rainfall_rate nicht im Dataset — kein Regen-Filter.")

    n_clear = np.sum(clear_mask)
    print(f"Zeitschritte gesamt: {n_time} | nach Filter: {n_clear} "
          f"({100*n_clear/n_time:.1f}% behalten)")

    ds_out = ds_in.isel(time=clear_mask)
    return ds_out

##############################################################################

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

##############################################################################

def determine_obstacle_probability(ds, i_elev,
        tbs_mod=np.array([54.83,53.18,46.26,33.72,29.82,25.41,23.36,
                          121.3,166.14,263.94,287.9,291.96,292.31,292.48])):

    # Exclude clouds by combined flag!
    clear = ~ds["comb_flag"].values          # True where the combined flag is False
    ds_clear = ds.isel(time=clear)
    print(f"{clear.sum()} of {ds.sizes['time']} time steps kept (comb_flag == False)")
    # tb = ds_clear["tb"].isel(elevation=i_elev).isel(N_Channels=6).values  
    # working with ch 1 so far but 6 or 7 could also work (less opaque!)
    tb = ds_clear["tb"].isel(elevation=i_elev).values

    ########################

    print("elevation:", float(ds_clear["elevation"][i_elev]), "| tb shape:", tb.shape)
    valid = ~np.isnan(tb[..., 4:7]).all(axis=2)        # (time, azimuth): any of ch 5–7 present
    print("time steps with data:", valid.any(axis=1).sum(),
      "| azimuths with data:", valid.any(axis=0).sum(), "of", tb.shape[1])

    # reference minimum is derived as: mean over time 15th percentile over azimuth:
    ref_min46 = np.nanpercentile(np.nanmean(np.nanmean(tb, axis=0)[:,4:7], axis=1), 10.,axis=0)
    #/home/aki/Quality-control_for_TBs/python_src/./02_find_obstacles.py:242: RuntimeWarning: Mean of empty slice
    #ref_min46 = np.nanpercentile(np.nanmean(np.nanmean(tb, axis=0)[:,4:7], axis=1), 10.,axis=0)
 
    ########################


    # Averaged over time (azi x chan == 36 x 14 for HATPRO):
    tb_mean = np.nanmean(tb, axis=0)   
    tb_std  = np.nanstd(tb,  axis=0)

    overmin_azi_obs = tb_mean - ref_min46          
    overmin_azi_rfi = tb_mean - np.nanpercentile(np.nanmean(tb, axis=0), 10.,axis=0) # 36 x14 remains
    # print("RFI refrence: should be 14", np.shape(np.nanpercentile(np.nanmean(tb, axis=0), 10.,axis=0)))
    azi_stds    = tb_std                                     

    return overmin_azi_obs, overmin_azi_rfi, azi_stds

##############################################################################
'''
def plot_obstacle_overview(overmin_ele_azi, overmod_ele_azi, std_ele_azi,
                           obstacle_flag,rfi_flag, azimuth, elevations,
                           outpath="/home/aki/PhD_plots/", tag=""):
    """
    4-panel colorplot: x=azimuth, y=elevation, color=mean over K-band (Ch 1-7)
    One single plot covering all elevations and azimuths.
    """
    # Mean over K-band channels (index 0-6):
    overmin_2d  = np.nanmean(overmin_ele_azi[:, :, 0:7],  axis=2)  # (elev, azi)
    overmod_2d  = np.nanmean(overmod_ele_azi[:, :, 0:7],  axis=2)
    std_2d      = np.nanmean(std_ele_azi[:,    :, 0:7],   axis=2)
    rfi_flag_2d = np.nanmean(rfi_flag[:,    :, :],   axis=2)

    # Anzahl der Kanäle:
    n_flag = np.ma.masked_equal(rfi_flag.sum(axis=-1), 0)   # 0 -> transparent
    n_chan = rfi_flag.shape[-1]
    # in deiner Liste:
    

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Obstacle detection — all elevations — K-band mean (Ch 1–7)  [{tag}]",
                 fontsize=14, fontweight="bold")

    plots = [
        (axes[0, 0], overmin_2d,        "Deviation from min TB mean [K]",   "RdYlGn_r", 0, 100),
        (axes[0, 1], overmod_2d,        "Deviation from RTTOV model [K]",   "bwr", -80, 80),
        (axes[1, 0], std_2d,            "Temporal std of TB [K] max: "+str(np.nanmax(std_2d)),            "viridis",   0,    40),
        (axes[1, 1], obstacle_flag.astype(float), "Obstacle flag (1=obstacle)",    "Reds",      0,    1),
        (axes[1, 2], n_flag, "RFI: # betroffene Kanäle", plt.get_cmap("viridis_r", n_chan), 0.5, n_chan + 0.5),

    ]

    ######################
    ax = axes[0, 2]
    # Anzahl geflaggter Elevationen pro (Azimut, Kanal) -> Form (n_azi, n_chan)
    n_ele = rfi_flag.shape[0]
    n_blocked = np.ma.masked_equal(rfi_flag.sum(axis=0), 0)    # 0 -> transparent

    pm = ax.pcolormesh(azimuth, np.arange(14)+1, n_blocked.T,
                       cmap=plt.get_cmap("plasma", n_ele), vmin=0.5, vmax=n_ele + 0.5,
                       shading="nearest")
    ax.set_yticks(np.arange(14))
    ax.axhline(6.5, color="k", lw=0.8)                         # Trennlinie K-/V-Band
    ax.set(xlabel="Azimut [°]", ylabel="Frequenz [GHz]", title="RFI: Anzahl geflaggter Elevationen")
    cb = fig.colorbar(pm, ax=ax, label="# Elevationen")
    cb.locator = mpl.ticker.MaxNLocator(integer=True)
    cb.update_ticks()
    ######################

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
    plt.savefig(outpath+f"obstacle_rfi/obstacle_plot_{tag}.png", dpi=200, bbox_inches="tight")
    plt.close()
'''
##############################################################################

def plot_obstacle_overview(overmin_ele_azi, overmod_ele_azi, std_ele_azi,
                           obstacle_flag,rfi_flag, azimuth, elevations,
                           outpath="/home/aki/PhD_plots/", tag=""):
    """
    4-panel colorplot: x=azimuth, y=elevation, color=mean over K-band (Ch 1-7)
    One single plot covering all elevations and azimuths.
    """
    # Mean over K-band channels (index 0-6):
    overmin_2d  = np.nanmean(overmin_ele_azi[:, :, 0:7],  axis=2)  # (elev, azi)
    overmod_2d  = np.nanmean(overmod_ele_azi[:, :, 0:7],  axis=2)
    std_2d      = np.nanmean(std_ele_azi[:,    :, 0:7],   axis=2)
    rfi_flag_2d = np.nanmean(rfi_flag[:,    :, :],   axis=2)

    # Anzahl der Kanäle:
    n_flag = np.ma.masked_equal(rfi_flag.sum(axis=-1), 0)   # 0 -> transparent
    n_chan = rfi_flag.shape[-1]
    # in deiner Liste:
    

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
        overmod_ele_azi = np.full((len(ds["elevation"]), len(ds["azimuth"]),14), np.nan)
        std_ele_azi = np.full((len(ds["elevation"]), len(ds["azimuth"]),14), np.nan)
        obstacle_flag = np.full((len(ds["elevation"]), len(ds["azimuth"])), np.nan) 
        rfi_flag = np.full((len(ds["elevation"]), len(ds["azimuth"]),14), np.nan)

        ################
        # LOOP BY ELEVS STARTS:
        for i_elev, ele in enumerate(ds["elevation"].values):
            print("*****")
            print(i_elev, ele)

            # tbs_mod = tbs_mod_cache[ele]
            overmin_azi_obs, overmin_azi_rfi, azi_stds =\
                determine_obstacle_probability(\
                    ds, i_elev) # excluding model: , tbs_mod=tbs_mod

            # Save results:
            overmin_ele_azi[i_elev, :,:] = overmin_azi_obs
            # overmod_ele_azi[i_elev, :, :] = overmod_azi
            std_ele_azi[i_elev, :, :] = azi_stds

            obstacle_flag[i_elev, :] = np.where(
                (np.nanmean(overmin_azi_obs[:,4:7],axis=1) > 5.),
                 1, 0
            )
            '''
            # RFI flag:
            # Should probably keep time dimension...
            rfi_flag[i_elev, :, :] = np.where(
                (overmin_azi_rfi <  -15) |
                (overmin_azi_rfi >  25),
                # (overmin_azi <  -25) |
                # (azi_stds >  40), 
                1, 0
            )
            '''
        ####
        # 2nd create colorplots of stds; overshots and flag
        plot_obstacle_overview(
            overmin_ele_azi, overmod_ele_azi, std_ele_azi,
            obstacle_flag,rfi_flag,\
            azimuth=ds["azimuth"].values,
            elevations=ds["elevation"].values,
            tag=os.path.basename(site_file).split(".")[0]
        )  

        '''
        ####
        # Add RFI plots:
        plot_rfi_overview(
            overmin_ele_azi, overmod_ele_azi, std_ele_azi,
            obstacle_flag,rfi_flag,\
            azimuth=ds["azimuth"].values,
            elevations=ds["elevation"].values,
            tag=os.path.basename(site_file).split(".")[0]
        )       
        '''
        ###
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
        '''
        ds["rfi_flag"] = xr.DataArray(
            rfi_flag,
            dims=["elevation", "azimuth", "N_Channels"],
            coords={
                "elevation":  ds["elevation"],
                "azimuth":    ds["azimuth"],
            },
            attrs={"long_name": "Radio Frequency Interference flag", "units": "1",
                   "comment": "1=interference detected, 0=clean"}
        )
        '''
        ds.to_netcdf(site_file.replace(".nc", "_obs.nc"))
        ds.close()
        del ds
        del overmin_ele_azi, overmod_ele_azi, std_ele_azi, obstacle_flag
        gc.collect()

        #############
        # Optional:
        # Checke aussortierenden Algorithmus für Liquid und cloud....
        # Kommt bei Tophat shcon aus resample script nicht mit...
        # Zunächst prozentuale Wahrscheinlichkeit...



















