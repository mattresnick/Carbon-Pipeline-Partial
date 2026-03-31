# import modules
import glob
import os
import sys
from rasterio.crs import CRS

import dask.dataframe as dd
import dask
import dask_geopandas as dg
import geopandas as gpd
import learn2map.raster_tools as rt
import numpy as np
import xarray as xr
import rioxarray
from dask.diagnostics import ProgressBar

sys.path.append('/work/yy/code/a2105_global100')
from a2105_global100.utils import (
    MapMosaic, raster_create_from_ddf_nochip,
    raster_to_file, raster_to_points_nochip,
)
ProgressBar().register()


def build_vrt_mosaic(in_file, out_file):
    in_fname = 'merge_list.txt'
    with open(in_fname, 'w') as f:
        f.writelines("%s\n" % i for i in in_file)
    command = f'gdalbuildvrt -overwrite -input_file_list {in_fname} {out_file}'
    print(command)
    output = os.system(command)
    print(output)


os.chdir("/work/yy")  # input folder

# %% get training csv

bands = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
path_tif = '/work/x_layers/all_x_layers.vrt'
# bands = list(range(1))
# path_tif = '/work/x_layers/globe_srtm_100m.tif'

path_tfrecord_prefix = f"output/tfrecords_gedi100m/gedi013_training"
pix_size = 0.000898315284120
offsets = 0.00005 + pix_size * 0
width = 1

gedi_path = '/work/gedi_grids/global_power_100m'
# df_path = glob.glob(f"{gedi_path}/gedi_*.pqt")
# print(len(df_path))

print('start reading parquet')
gedi_path_rep = '/work/gedi_grids/global_power_100m_reptt'
os.makedirs(gedi_path_rep, exist_ok=True)
gedi_path_new = '/work/gedi_grids/global_power_100m_geopd'
os.makedirs(gedi_path_new, exist_ok=True)

# ddf = dd.read_parquet(f"{gedi_path}/gedi_*.pqt", engine='pyarrow')
# ddf = ddf.repartition(partition_size='100MB')
# ddf.to_parquet(f"{gedi_path_rep}/gedi_power_100m_repartitioned", engine='pyarrow')

print('start reading repartitioned')
# ddf_name = f"{gedi_path_rep}/gedi_power_100m_repartitioned"
# ddf = dd.read_parquet(ddf_name, engine='pyarrow')
# # ddf = dd.read_parquet(ddf_name, engine='fastparquet')
#
#
# def save_geopandas(df, df_name="/tmp", partition_info=None):
#     gdf = df.set_geometry(
#         gpd.points_from_xy(df['x'], df['y'], crs="EPSG:4326")
#     )
#     gdf.to_parquet(f'{df_name}/parquet_{partition_info["number"]}.parquet')
#     return 0
#
#
# res = ddf.map_partitions(save_geopandas, df_name=f'{gedi_path_new}/gedi_power_100m_gpd_pqt', meta=(None, 'f4'))
# res.compute()

# # gdf = ddf.set_geometry(
# #     dg.points_from_xy(ddf, x='x', y='y')
# # )
# # gdf.to_parquet(f'{gedi_path_new}/gedi_power_100m_gpd_pqt/', overwrite=True, engine='pyarrow')

with dask.config.set({'temporary_directory': '/work/tmp'}):
    print('start reading geopd')
    # gdf = dg.read_parquet(f"{gedi_path_new}/gedi_power_100m_gpd_pqt/")
    # gdf = gdf.spatial_shuffle(by='geohash', npartitions=20000)
    #
    # # ddf = dd.read_parquet(f"{gedi_path}/gedi_*.pqt")
    # # gdf = ddf.set_geometry(
    # #     dg.points_from_xy(ddf, x='x', y='y', crs="EPSG:4326")
    # # )
    # # gdf = gdf.spatial_shuffle(npartitions=20000)
    out_path = f'{gedi_path_new}/gedi_power_100m_gpd_shuffled_pqt/'
    # gdf.to_parquet(out_path)
    gdf = dg.read_parquet(out_path)

    tiles = gdf.to_delayed()
    results = []

# ddf = ddf.dropna()
# geometry = dg.points_from_xy(ddf, x='x', y='y', crs="EPSG:4326")
# gdf = dg.from_dask_dataframe(ddf, geometry=geometry)
# # gdf = ddf.set_geometry(
# #     dg.points_from_xy(ddf, x='x', y='y', crs="EPSG:4326")
# # )
# gdf.to_parquet(f'{gedi_path_new}/gedi_power_100m_gpd_pqt', overwrite=True, engine='pyarrow')




# print('start reading geopd')
# gdf = dg.read_parquet(f"{gedi_path_new}/gedi_power_100m_gpd_pqt", engine='pyarrow')
# gdf = gdf.spatial_shuffle()
# out_path = f'{gedi_path_new}/gedi_power_100m_gpd_shuffled_pqt'
# gdf.to_parquet(out_path, overwrite=True, engine='pyarrow')
# print('save geopandas parquet')
#
# gdf = dg.read_parquet(f"{gedi_path_new}/gedi_power_100m_gpd_shuffled_pqt", engine='pyarrow')
