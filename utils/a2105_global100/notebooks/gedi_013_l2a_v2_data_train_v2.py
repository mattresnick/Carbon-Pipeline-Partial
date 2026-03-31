# import modules
import glob
import os
import sys
from rasterio.crs import CRS

import dask.dataframe as dd
import dask_geopandas as dg
import geopandas as gpd
import learn2map.raster_tools as rt
import numpy as np
import threading
# import multiprocessing.popen_spawn_posix

from dask.distributed import Client, LocalCluster, Lock
from dask.utils import SerializableLock
import xarray as xr
import rioxarray
from dask.diagnostics import ProgressBar

sys.path.append('/work/yy/code/a2105_global100')
from a2105_global100.utils import (
    MapMosaic, raster_create_from_ddf_nochip,
    raster_to_file, raster_to_points_nochip,
    map_gdf_to_raster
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
# ddf = ddf.dropna()
# geometry = dg.points_from_xy(ddf, x='x', y='y', crs="EPSG:4326")
# gdf = dg.from_dask_dataframe(ddf, geometry=geometry)
# # gdf = ddf.set_geometry(
# #     dg.points_from_xy(ddf, x='x', y='y', crs="EPSG:4326")
# # )
# gdf.to_parquet(f'{gedi_path_new}/gedi_power_100m_gpd_pqt', overwrite=True, engine='pyarrow')
#
# print('start reading geopd')
# gdf = dg.read_parquet(f"{gedi_path_new}/gedi_power_100m_gpd_pqt", engine='pyarrow')
# gdf = gdf.spatial_shuffle()
# out_path = f'{gedi_path_new}/gedi_power_100m_gpd_shuffled_pqt'
# gdf.to_parquet(out_path, overwrite=True, engine='pyarrow')
# print('save geopandas parquet')

# ddf_name = f"{gedi_path_new}/gedi_power_100m_gpd_shuffled_pqt"
# ddf = dg.read_parquet(f"{gedi_path_new}/gedi_power_100m_gpd_shuffled_pqt")
# da0 = rioxarray.open_rasterio(path_tif)
# geotransform = da0.rio.transform()
# meta = (None, 'string')
# col_names = ['shot_count', 'rh50_mean', 'rh75_mean', 'rh90_mean', 'rh95_mean', 'rh98_mean']
# res = ddf.map_partitions(map_gdf_to_raster,
#                          f'{gedi_path_new}/gedi_power_100m_tile',
#                          geotransform,
#                          col_names=col_names, col_location=["y", "x"],
#                          meta=meta)
# res.compute()
#
#
# in_file = glob.glob(f'{gedi_path_new}/gedi_power_100m_tile*.tif')
# out_file = f'{gedi_path_new}/gedi_power_100m_mosaic.vrt'
# # build_vrt_mosaic(in_file, out_file)
#
# # out_tif = f'{gedi_path_new}/gedi_power_100m_mosaic.tif'
# # cmmd = f'gdal_translate -of COG -co "BIGTIFF=YES" -a_nodata 0 {out_file} {out_tif} -co NUM_THREADS=ALL_CPUS'
# # os.system(cmmd)
#
# # out_tif = f'{gedi_path_new}/gedi_power_100m_mosaic_cog.tif'
# # cmmd = f"rio cogeo create --nodata 0 --threads ALL_CPUS {out_file} {out_tif}"
# # os.system(cmmd)
#
# # xarr = rioxarray.open_rasterio(out_file, chunks=True, lock=False)
# # raster_to_file(
# #     xarr,
# #     out_path='/work/x_layers/gedi_power_100m_mosaic.tif',
# #     dtype="float32",
# #     driver="GTiff",
# #     crs="EPSG:4326",
# #     nodata=np.nan)
#
# # xds = rioxarray.open_rasterio(
# #     out_file,
# #     chunks=True,
# #     lock=False,
# #     # lock=threading.Lock(), # when too many file handles open
# # )
# # xds.rio.write_nodata(np.nan, encoded=True, inplace=True)
# # xds.rio.to_raster(
# #     '/work/x_layers/gedi_power_100m_mosaic.tif',
# #     tiled=True,
# #     compress="lzw",
# #     predictor=2,
# #     BIGTIFF="YES",
# #     num_threads=32,
# #     lock=threading.Lock(),
# # )
#
# # xarr0 = rioxarray.open_rasterio(
# #     '/work/x_layers/gedi_power_100m_mosaic.tif',
# #     chunks=True,
# #     lock=False,
# # )
# # print(xarr0.shape)
# # n = len(list(range(0, xarr0.shape[2], 20000)))
# # ij = [[i, j]
# #       for i in list(range(0, xarr0.shape[1], 20000))
# #       for j in list(range(0, xarr0.shape[2], 20000))
# #       ]
# # ij1 = [[i, j]
# #        for i in list(range(20000, xarr0.shape[1], 20000)) + [xarr0.shape[1]]
# #        for j in list(range(20000, xarr0.shape[2], 20000)) + [xarr0.shape[2]]
# #        ]
# #
# # print(ij)
# # for k in range(len(ij)-n):
# #     raster_to_file(
# #         xarr0[:, ij[k][0]:ij1[k][0], ij[k][1]:ij1[k][1]],
# #         out_path=f'/work/x_layers/gedi_power_100m_mosaic_y{ij[k][0]}_x{ij[k][1]}.tif',
# #         nodata=np.nan,
# #         driver='GTiff',
# #     )


icesat_path_new = '/work/yy/output/icesat_calibration100m'
# ddf_name = f"{icesat_path_new}/icesat_RH_class*.csv"
# ddf = dd.read_csv(ddf_name)
# ddf = ddf.repartition(partition_size='500MB')
# ddf.to_parquet(f"{icesat_path_new}/icesat_RH_100m_repartitioned")
print('repartition done.')
# ddf = dd.read_parquet(f"{icesat_path_new}/icesat_RH_100m_repartitioned", engine='pyarrow')
lon_bins = np.arange(-180, 181, 30)
# for i in range(len(lon_bins)-1):
#     df = ddf[(ddf.lon>=lon_bins[i]) & (ddf.lon<lon_bins[i+1])].compute()
#     gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat))
#     gdf.to_parquet(f"{icesat_path_new}/icesat_100m_gpd_lon{i}_pqt")
#
# # geometry = dg.points_from_xy(ddf, x='lon', y='lat', crs="EPSG:4326")
# # gdf = dg.from_dask_dataframe(ddf, geometry=geometry)
# # # gdf = ddf.set_geometry(
# # #     dg.points_from_xy(ddf, x='x', y='y', crs="EPSG:4326")
# # # )
# # gdf.to_parquet(f'{gedi_path_new}/icesat_100m_gpd_pqt', overwrite=True, engine='pyarrow')
# # print('geopandas done.')
# #
# # gdf = dg.read_parquet(f"{gedi_path_new}/icesat_100m_gpd_pqt", engine='pyarrow')
# # gdf = gdf.spatial_shuffle()
# # out_path = f'{icesat_path_new}/icesat_100m_gpd_shuffled_pqt'
# # gdf.to_parquet(out_path, overwrite=True, engine='pyarrow')
print('save spatial-shuffle parquet')

# # ddf = dg.read_parquet(f"{icesat_path_new}/icesat_100m_gpd_shuffled_pqt", engine='pyarrow')
# ddf = dg.read_parquet(f"{icesat_path_new}/icesat_100m_gpd_lon*_pqt")
# print(ddf)
# path_north = '/work/x_layers/globe_lc_52_90_6class.tif'
# da0 = rioxarray.open_rasterio(path_north)
# geotransform = da0.rio.transform()
# meta = (None, 'string')
# col_names = ['RH50','RH75','RH90','RH95','RH98']
# res = ddf.map_partitions(map_gdf_to_raster,
#                          f'{gedi_path_new}/icesat2_100m_tile',
#                          geotransform,
#                          col_names=col_names, col_location=["lat", "lon"],
#                          meta=meta)
# res.compute()

# for i in range(len(lon_bins)-1):
#     print(i)
#     partition_info = {'number': i}
#     gdf = dg.read_parquet(f"{icesat_path_new}/icesat_100m_gpd_lon{i}_pqt")
#     map_gdf_to_raster(
#         gdf,
#         f'{icesat_path_new}/icesat2_100m_tile',
#         geotransform,
#         col_names=col_names,
#         col_location=["lat", "lon"],
#         partition_info=partition_info,
#     )


in_file = glob.glob(f'{icesat_path_new}/icesat2_100m_tile*.tif')
out_file = f'{gedi_path_new}/icesat2_100m_mosaic.vrt'
# build_vrt_mosaic(in_file, out_file)

# out_tif = f'{gedi_path_new}/gedi_power_100m_mosaic.tif'
# cmmd = f'gdal_translate -of COG -co "BIGTIFF=YES" -a_nodata 0 {out_file} {out_tif} -co NUM_THREADS=ALL_CPUS'
# os.system(cmmd)

# out_tif = f'{gedi_path_new}/gedi_power_100m_mosaic_cog.tif'
# cmmd = f"rio cogeo create --nodata 0 --threads ALL_CPUS {out_file} {out_tif}"
# os.system(cmmd)

# xarr = rioxarray.open_rasterio(out_file, chunks=True, lock=False)
# raster_to_file(
#     xarr,
#     out_path='/work/x_layers/gedi_power_100m_mosaic.tif',
#     dtype="float32",
#     driver="GTiff",
#     crs="EPSG:4326",
#     nodata=np.nan)

# xds = rioxarray.open_rasterio(
#     out_file,
#     chunks=True,
#     lock=False,
#     # lock=threading.Lock(), # when too many file handles open
# )
# xds.rio.write_nodata(np.nan, encoded=True, inplace=True)
# xds.rio.to_raster(
#     '/work/x_layers/gedi_power_100m_mosaic.tif',
#     tiled=True,
#     compress="lzw",
#     predictor=2,
#     BIGTIFF="YES",
#     num_threads=32,
#     lock=threading.Lock(),
# )

xarr0 = rioxarray.open_rasterio(
    out_file,
    chunks=True,
    lock=False,
)
print(xarr0.shape)
n = len(list(range(0, xarr0.shape[2], 20000)))
ij = [[i, j]
      for i in list(range(0, xarr0.shape[1], 20000))
      for j in list(range(0, xarr0.shape[2], 20000))
      ]
ij1 = [[i, j]
       for i in list(range(20000, xarr0.shape[1], 20000)) + [xarr0.shape[1]]
       for j in list(range(20000, xarr0.shape[2], 20000)) + [xarr0.shape[2]]
       ]

print(ij)
for k in range(len(ij)):
    raster_to_file(
        xarr0[:, ij[k][0]:ij1[k][0], ij[k][1]:ij1[k][1]],
        out_path=f'/work/x_layers/icesat2_100m_mosaic_y{ij[k][0]}_x{ij[k][1]}.tif',
        nodata=np.nan,
        driver='GTiff',
    )



# with LocalCluster() as cluster, Client(cluster) as client:
#     xds = rioxarray.open_rasterio(
#         out_file,
#         chunks=True,
#         lock=False,
#         # lock=Lock("rio-read", client=client), # when too many file handles open
#     )
#     xds.rio.write_nodata(np.nan, encoded=True, inplace=True)
#     xds.rio.to_raster(
#         '/work/x_layers/gedi_power_100m_mosaic.tif',
#         tiled=True,
#         compress="lzw",
#         predictor=2,
#         BIGTIFF="YES",
#         num_threads=2,
#         lock=Lock("rio", client=client),
#     )

# ddf_name = f"{gedi_path_new}/gedi_power_100m_gpd_pqt"
chunk_size = 3000
# da_X = rioxarray.open_rasterio(path_tif, chunks=(1, chunk_size, chunk_size), lock=False)
# m1 = MapMosaic(da_X, keep_ltln=True, chip_size=0, chunk_size=chunk_size)
# ds1 = xr.Dataset({'da': m1.xarr})
# ds1.to_zarr('/work/gedi_grids/global_power_100m_yx.zarr', mode='w')

# da_X = xr.open_zarr('/work/gedi_grids/global_power_100m_yx.zarr')['da']
# da_X.rio.write_crs(CRS.from_epsg(4326), inplace=True)
# m1 = MapMosaic(da_X, keep_ltln=False, chip_size=0, chunk_size=chunk_size)
#
# print('rasterization')
# out_file = "/work/x_layers/gedi_power_100m_mosaic.tif"
# col_names = ['shot_count', 'rh50_mean', 'rh75_mean', 'rh90_mean', 'rh95_mean', 'rh98_mean']
# new_coords = [
#     ('band', col_names),
#     ('y', m1.xarr.y.values),
#     ('x', m1.xarr.x.values),
# ]
# # ddf = dd.read_parquet(ddf_name, engine='pyarrow', columns=col_names+['y','x'])
# da_rh = m1.raster_to_raster(
#     raster_create_from_ddf_nochip, ddf_name, drop_axis=[0], new_axis=[0],
#     col_names=col_names,
#     col_location=['y', 'x'],
#     chunks=(6, m1.xarr.chunks[1], m1.xarr.chunks[2]),
#     coords=new_coords,
# )
# raster_to_file(da_rh, out_path=out_file, nodata=np.nan)
# print('save gedi raster')


# os.chdir("/work/x_layers")
# x_files = [
#     "gedi_power_100m_mosaic.tif",
#     "all_x_layers.vrt",
#     "gedi_agb100m_kmeans_240_float.tif",
# ]
# in_fname = 'merge_list.txt'
# with open(in_fname, 'w') as f:
#     f.writelines("%s\n" % i for i in x_files)
# rt.build_stack_vrt(in_fname, 'all_gedi_x_layers.vrt')
# os.chdir("/work/yy")  # input folder
# print('combine rasters to vrt')
#
# da_all = rioxarray.open_rasterio("/work/x_layers/all_gedi_x_layers.vrt", chunks=3000, lock=False)
# da_all['band'] = ('band', ['count', 'rh50', 'rh75', 'rh90', 'rh95', 'rh98',
#                            'hh', 'hv',
#                            'srtm',
#                            'ls1', 'ls2', 'ls3', 'ls4',
#                            'ndvi',
#                            'ls1_25', 'ls1_75',
#                            'ls2_25', 'ls2_75',
#                            'ls3_25', 'ls3_75',
#                            'ls4_25', 'ls4_75',
#                            'cluster',
#                            ])
#
# chip = 0
# target_bands = [0, 1, 2, 3, 4, 5]
# mosaic0 = MapMosaic(da_all, keep_ltln=True, chip_size=chip, chunk_size=3000)
# col_names = mosaic0.get_default_col_names(target_cols=target_bands)
#
# ddf = mosaic0.raster_to_ddf(
#     raster_to_points_nochip,
#     col_names=col_names,
#     valid_range=(2.999, 1000),
#     mask_band=0,
#     target_bands=target_bands,
# )
# out_path = f'input/train_gedi100m_rh_global/gedi_training_1920_100m_pqt'
# ddf.to_parquet(out_path, overwrite=True, engine='pyarrow')
