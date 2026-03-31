# import modules
import glob
import os
import sys
import time

import dask.dataframe as dd
import numpy as np
import rioxarray
import urllib3
from joblib import Parallel, delayed
import dask
import pandas as pd
from dask.distributed import Client, LocalCluster

# cluster = LocalCluster(n_workers=1, processes=False,
#                        threads_per_worker=12,
#                        memory_limit='81GB')
# client = Client(cluster)

# sys.path.append('/home/ubuntu/a2105_global100')
# from a2105_global100.gedi_functions import field_lidar_overlap
# from a2105_global100.ml_functions import reorganize_block_data

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def reset_index_pqt(i):
    df2c = pd.read_parquet(f'gedi_l2a_selcol/gedi_l2a_global_selcol_pqt_900/part.{i}.parquet')
    df4 = df2c.set_index('lon')
    df4.to_parquet(f'gedi_l2a_selcol/gedi_l2a_global_selcol_lonidx_pqt_900/part.{i}.parquet', compression='snappy')


def select_cols_pqt(in_file):
    base_name = os.path.basename(in_file)
    filt_name = base_name.replace('Default_', 'Filtered_')
    df2b = pd.read_parquet(in_file)
    df2b = df2b[['lat', 'lon', 'rh2', 'rh5', 'rh10', 'rh25', 'rh50', 'rh75', 'rh90', 'rh95', 'rh98',
                 'elev_lowest', 'elev_tandem', 'elev_srtm', 'elev_bias', 'num_modes', 'sensitivity', 'solar_elev',
                 'beam', 'channel', 'delta_time', 'shot_number',
                 'degrade_flag', 'surface_flag', 'landsat_vcf', 'modis_vcf', 'pft_class', 'region_class',
                 'urban_fraction', 'water_persistence', 'energy_total', 'energy_lowest_mean', 'energy_lowest_std',
                 'rh98_mean', 'rh98_std', 'selected_algo']]
    df2b = df2b[df2b.modis_vcf >= 0]
    df2b.to_parquet(f'/data5/gedi_l2a_filtered/{filt_name}', compression='snappy')



if __name__ == "__main__":
    # client = Client(n_workers=1,  processes=False,
    #                 threads_per_worker=6,
    #                 memory_limit='80GB')
    # client = Client(n_workers=6, processes=True,
    #                 threads_per_worker=2,
    #                 memory_limit='81GB')
    # client = Client(memory_limit='81GB')
    # client

    start = time.time()
    # os.chdir("/gedi1")
    os.chdir("/data3")
    gedi_path = [
        "gedi_l2a_default/Default_GEDI02_A_*.pqt"
    ]
    with dask.config.set({'temporary_directory': '/data5/tmp'}):
        # df2 = dd.read_parquet(gedi_path[0])
        # df2c = df2[['lat', 'lon', 'rh2', 'rh5', 'rh10', 'rh25', 'rh50', 'rh75', 'rh90', 'rh95', 'rh98',
        #              'elev_lowest', 'elev_tandem', 'elev_srtm','elev_bias', 'num_modes', 'sensitivity', 'solar_elev',
        #              'beam', 'channel', 'delta_time', 'shot_number',
        #              'degrade_flag', 'surface_flag', 'landsat_vcf', 'modis_vcf', 'pft_class', 'region_class',
        #              'urban_fraction', 'water_persistence', 'energy_total', 'energy_lowest_mean', 'energy_lowest_std',
        #              'rh98_mean', 'rh98_std', 'selected_algo']]
        # df3 = df2c.repartition(npartitions=5000)
        # df3.to_parquet('gedi_l2a_selcol/gedi_l2a_global_selcol_pqt_5000', compression='snappy', schema='infer')

        # df2c = dd.read_parquet('gedi_l2a_selcol/gedi_l2a_global_selcol_pqt')
        # df2c.to_hdf('gedi_l2a_selcol/gedi_l2a_global_selcol_900.h5', '/data')

        # df2c = dd.read_parquet('gedi_l2a_selcol/gedi_l2a_global_selcol_pqt')
        # df4 = df2c.repartition(npartitions=900)
        # df4.to_parquet('gedi_l2a_selcol/gedi_l2a_global_selcol_pqt_900', compression='snappy')
        # df2c = dd.read_parquet('gedi_l2a_selcol/gedi_l2a_global_selcol_pqt_5000/part.4*.parquet')
        # df4 = df2c.set_index('lon')
        # df4.to_parquet('gedi_l2a_selcol/gedi_l2a_global_selcol_lonidx_pqt_4x', compression='snappy')
        # Parallel(n_jobs=-1)(
        #     delayed(reset_index_pqt)(
        #         ij,
        #     ) for ij in range(900))

        files = glob.glob(gedi_path[0])
        Parallel(n_jobs=-1)(
            delayed(select_cols_pqt)(
                in_file,
            ) for in_file in files)

    # client.close()
    # cluster.close()
    print(time.time() - start)
