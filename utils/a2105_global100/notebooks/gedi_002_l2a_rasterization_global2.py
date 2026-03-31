# import modules
import glob
import os
import random
import subprocess
import sys
import time

import dask
import numpy as np
import pandas as pd
import dask.dataframe as dd
import requests as r
import rasterio
import urllib3
from joblib import Parallel, delayed
from tqdm import tqdm
from dask.distributed import Client, LocalCluster

sys.path.append('/data4/a2105_global100')
from a2105_global100.gedi_functions import field_lidar_overlap
from a2105_global100.ml_functions import reorganize_block_data

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)



def ltln2rc(df, da0):
    row1, col1 = da0.index(df['lon'], df['lat'])
    df.loc[:, 'row'] = row1
    df.loc[:, 'col'] = col1
    return df


def footprint_to_grids_power(ij1, ij2, path_tif, df2_path, dist, out_name):
    """
    Check granules from daac
    :param path_tif:
    :param df2_path:
    :param out_name:
    :return:
    """
    data_ref = rasterio.open(path_tif)
    miny = ij1[1] - dist
    maxy = ij2[1] + dist
    minx = ij1[0] - dist
    maxx = ij2[0] + dist

    df2b = dd.read_parquet(df2_path)
    df2b = df2b[(df2b['lon'] >= minx) & (df2b['lon'] < maxx) &
                (df2b['lat'] >= miny) & (df2b['lat'] < maxy) &
                (df2b.modis_vcf >= 0) &
                (df2b.beam >= 5)].compute()
    print(df2b.shape)
    # df2b = df2b.map_partitions(ltln2rc, data_ref, meta={
    #     'lat': 'f8', 'lon': 'f8', 'rh2': 'f8', 'rh5': 'f8', 'rh10': 'f8', 'rh25': 'f8', 'rh50': 'f8', 'rh75': 'f8', 'rh90': 'f8',
    #     'rh95': 'f8', 'rh98': 'f8', 'elev_lowest': 'f8', 'elev_tandem': 'f8', 'elev_srtm': 'f8', 'elev_bias': 'f8',
    #     'num_modes': 'f8', 'sensitivity': 'f8', 'solar_elev': 'f8', 'beam': 'f8', 'channel': 'f8',
    #     'delta_time': 'f8', 'shot_number': 'f8', 'degrade_flag': 'f8', 'surface_flag': 'f8',
    #     'landsat_vcf': 'f8', 'modis_vcf': 'f8', 'pft_class': 'f8', 'region_class': 'f8',
    #     'urban_fraction': 'f8', 'water_persistence': 'f8', 'energy_total': 'f8',
    #     'energy_lowest_mean': 'f8', 'energy_lowest_std': 'f8', 'rh98_mean': 'f8', 'rh98_std': 'f8',
    #     'selected_algo': 'f8', 'row': 'i8', 'col': 'i8',
    # })
    if df2b.shape[0] > 0:
        row1, col1 = data_ref.index(df2b['lon'], df2b['lat'])
        df2b.loc[:, 'row'] = row1
        df2b.loc[:, 'col'] = col1

        gb = df2b.groupby(['row', 'col'])
        df2b = gb.agg({
            "lat": "mean",
            "lon": "mean",
            "rh2": ["mean", "max"],
            "rh5": ["mean", "max"],
            "rh10": ["mean", "max"],
            "rh25": ["mean", "max"],
            "rh50": ["mean", "max"],
            "rh75": ["mean", "max"],
            "rh90": ["mean", "max"],
            "rh95": ["mean", "max"],
            "rh98": ["mean", "max"],
            "elev_lowest": ["mean", "max"],
            "elev_tandem": "mean",
            "elev_srtm": "mean",
            "elev_bias": "mean",
            "num_modes": "mean",
            "sensitivity": "mean",
            "solar_elev": "mean",
            "beam": "mean",
            "channel": "mean",
            "delta_time": "mean",
            "shot_number": "mean",
            "degrade_flag": "mean",
            "surface_flag": "mean",
            "landsat_vcf": "mean",
            "modis_vcf": "mean",
            "pft_class": "mean",
            "region_class": "mean",
            "urban_fraction": "mean",
            "water_persistence": "mean",
            "energy_total": "mean",
            "energy_lowest_mean": "mean",
            "energy_lowest_std": "mean",
            "rh98_mean": "mean",
            "rh98_std": "mean",
            "selected_algo": 'count'}
        )
        df2b.columns = ['_'.join(col).strip('_') for col in df2b.columns]
        # df2b = df2b.repartition(partition_size="200MB")
        df2b.to_parquet(f"{out_name}_x{ij1[0]:.2f}_y{ij1[1]:.2f}.pqt")


if __name__ == "__main__":
    cluster = LocalCluster()
    # cluster = LocalCluster(n_workers=71, threads_per_worker=1, processes=True, memory_limit='450GB')
    # cluster = LocalCluster(n_workers=1, threads_per_worker=71, processes=False, memory_limit='450GB')
    client = Client(cluster)
    client

    start = time.time()
    dask.config.set({'temporary_directory': '/data5/tmp'})
    # dask.config.set({'temporary_directory': 'F:\Projects\\a1902alostexture\global'})
    os.chdir("/data7/global_100m")
    # os.chdir("F:\Projects\\a1902alostexture\global")
    gedi_path = [
        "/data5/gedi_l2a_filtered/Filtered_GEDI02_A_*.pqt"
        # "gedi_filtered/Filtered_GEDI02_A_*.pqt"
    ]

    ref_file = [
        "/data6/global_100m/output/global_004_agb_lgbbc_masked_mosaic.tif",
        # "global_004_agb_lgbbc_masked_mosaic.tif",
        # "../input/mask_250m_congo.tif",
        # "../input/mask_250m_all.tif",
    ]

    res_lst = ['100m']
    dist_lst = [0.0004492, ]
    n_chunks = 500
    k = 0
    data_ref = rasterio.open(ref_file[k])
    miny = data_ref.bounds.bottom
    maxy = data_ref.bounds.top
    minx = data_ref.bounds.left
    maxx = data_ref.bounds.right
    xy_lst = [(x, y) for x in np.linspace(minx, maxx, n_chunks) for y in np.linspace(miny, maxy, n_chunks)]

    # random.shuffle(xy_lst)

    out_prefix = f"output/gedi_grids/global2_power_100m/gedi_002_l2av2_{res_lst[k]}_global"
    Parallel(n_jobs=-1)(
        delayed(footprint_to_grids_power)(
            xy_lst[i_xy], xy_lst[i_xy+1], ref_file[k], gedi_path[k], dist_lst[k], out_prefix
        ) for i_xy in tqdm(range(len(xy_lst)-1), desc='Main'))

    footprint_to_grids_power(ref_file[k], gedi_path[k], out_prefix)


    client.close()

    print(time.time() - start)

