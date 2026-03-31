# import modules
import glob
import os
import time

import geopandas
import pandas as pd
import urllib3
from joblib import Parallel, delayed
from tqdm import tqdm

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
    gdf = geopandas.GeoDataFrame(
        df2b, geometry=geopandas.points_from_xy(df2b.lon, df2b.lat))
    gdf.to_parquet(f'/data5/gedi_l2a_filtered_geo/{filt_name}', compression='snappy')



if __name__ == "__main__":

    start = time.time()
    os.chdir("/data3")
    gedi_path = [
        "gedi_l2a_default/Default_GEDI02_A_*.pqt"
    ]

    files = glob.glob(gedi_path[0])
    Parallel(n_jobs=-1)(
        delayed(select_cols_pqt)(
            in_file,
        ) for in_file in tqdm(files))

    print(time.time() - start)
