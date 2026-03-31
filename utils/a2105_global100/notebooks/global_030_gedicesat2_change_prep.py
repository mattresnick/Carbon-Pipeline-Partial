# import modules
import os
import pickle
import sys
import time
import glob

import dask.dataframe as dd
import pandas as pd
import numpy as np
import xarray as xr
import rioxarray
import tensorflow as tf
import urllib3
import learn2map.raster_tools as rt
from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler, PowerTransformer, QuantileTransformer
)
from sklearn.model_selection import (
    train_test_split,
)
from joblib import Parallel, delayed
from tqdm import tqdm
import warnings

sys.path.append('/work/yy/code/a2105_global100')
from a2105_global100 import gedi_functions
from a2105_global100.ml_functions import (
    regression_tfrecord_from_df,
    get_layers,
    write_tfdata_change,
    write_tfdata_nochange,
    load_tf,
    data_catest_prediction,
    data_train_lgbbc,
    data_train_lgb,
    data_train_rfbc,
    density_scatter_plot,
    residual_box_plot,
    residual2_box_plot,
    StackRegressor
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    # code that produces a warning

AUTOTUNE = tf.data.experimental.AUTOTUNE


def build_vrt_mosaic(in_file, out_file):
    in_fname = 'merge_list.txt'
    with open(in_fname, 'w') as f:
        f.writelines("%s\n" % i for i in in_file)
    command = f'gdalbuildvrt -overwrite -input_file_list {in_fname} {out_file}'
    print(command)
    output = os.system(command)
    print(output)


start = time.time()


#%% prep training

os.chdir("/work/yy/gedi_1km/new_dataset/xlayers")

# ndvi_file = 'ndvi_2020_2015.vrt'
# in_file = []
# yrs = list(range(2020, 2014, -1))
# for iyr in yrs:
#     in_file.append(f'NBAR_NDVI_1km_{iyr}.tif')
# in_fname = 'merge_list.txt'
# with open(in_fname, 'w') as f:
#     f.writelines("%s\n" % i for i in in_file)
# rt.build_stack_vrt(in_fname, ndvi_file)
#
# qvi_file = 'qvi_2020_2015.vrt'
# in_file = []
# yrs = list(range(2020, 2014, -1))
# for iyr in yrs:
#     in_file.append(f'ALOS_pct_{iyr}_idx.tif')
# in_fname = 'merge_list.txt'
# with open(in_fname, 'w') as f:
#     f.writelines("%s\n" % i for i in in_file)
# rt.build_stack_vrt(in_fname, qvi_file)
#
# da0 = rioxarray.open_rasterio(ndvi_file)
# da1 = xr.zeros_like(da0[:1, :, :], dtype='uint8')
# da1 = da1.where(da0.std(dim='band')/da0.mean(dim='band') > 0.1, 1)
# da1.rio.to_raster('mask_10pct_ndvi_2020_2015.tif')
#
# da0 = rioxarray.open_rasterio(qvi_file)
# da1 = xr.zeros_like(da0[:1, :, :], dtype='uint8')
# da1 = da1.where(da0.std(dim='band')/da0.mean(dim='band') > 0.1, 1)
# da1.rio.to_raster('mask_10pct_qvi_2020_2015.tif')

# da0 = rioxarray.open_rasterio('mask_df1_fire1_dg1.tif')
# da1 = rioxarray.open_rasterio('mask_10pct_ndvi_2020_2015.tif')
# da2 = rioxarray.open_rasterio('mask_10pct_qvi_2020_2015.tif')
# da_lc = rioxarray.open_rasterio('../globe_lc_3class_rs_flt.tif')
# da1['y'] = da0.y.values
# da1['x'] = da0.x.values
# da2['y'] = da0.y.values
# da2['x'] = da0.x.values
# da_lc['y'] = da0.y.values
# da_lc['x'] = da0.x.values
# da3 = xr.where((da0>0) & (da1>0) & (da2>0) & (da_lc>0), 1, 0).astype('uint8')
# print(da3)
# da3.rio.to_raster('mask_lc_df1_fire1_dg1_10pct_ndvi_qvi.tif')
print(1)

os.chdir("/work/yy/gedi_1km/new_dataset")
out_prefix = "output/global_030_gedi_rs_agb_training_0909"
os.makedirs(out_prefix, exist_ok=True)

# lat0 = [-59, 80]
# lon0 = [-176, 180]
lat0 = [
    [-59, 80],
    [-15, 10], [-5, 6], [-12, 7],
    [-2, 6], [-5, 3], [26, 43], [47, 60],
    [33, 54], [29, 51], [62, 71],
    [52, 70], [47, 60], [54, 72],
]
lon0 = [
    [-176, 180],
    [-80, -45], [8, 30], [95, 163],
    [-50, -58], [8.5, 16], [70, 99], [106, 138],
    [-130, -104], [-88, -73], [0, 37],
    [-165, -128], [-96, -70], [72, 128],
]
responses = ['z1']
sample_n = [
    2000000,
    520000, 520000, 520000, 520000, 520000, 520000, 520000,
    520000, 520000, 520000, 520000, 520000, 520000,
]
mask_file = "xlayers/mask_lc_df1_fire1_dg1_10pct_ndvi_qvi.tif"
# z0_file = "output/global_029_kmeans_gedicesat2_noyx_0626_model_0_prediction_mosaic.tif"
z0_file = "output/global_029_kmeans_gedicesat2_noyx_0909_model_0_prediction_mosaic_reg_mskd.tif"
da0 = rioxarray.open_rasterio(z0_file)
da_lc = rioxarray.open_rasterio(mask_file)
da_lc['y'] = da0.y.values
da_lc['x'] = da0.x.values
da1 = da0.where(da_lc > 0, -9999)
z1_file = "output/global_029_kmeans_gedicesat2_noyx_0909_model_0_prediction_mosaic_reg_mskd_mask.tif"
da1.rio.to_raster(z1_file)

df1_lst = []
for k in range(len(sample_n)):
    df1 = gedi_functions.get_random_loc(lat0[k], lon0[k], z1_file, n1=sample_n[k])
    print(df1.shape)
    df1_lst.append(df1)
df1 = pd.concat(df1_lst, ignore_index=True)
df1.to_csv(f"{out_prefix}/training_location_xyz2.csv")

df1 = pd.read_csv(f"{out_prefix}/training_location_xyz2.csv", index_col=0)
print(len(df1))

pix_size = 0.009  # ~1km resolution
offsets = 0.0000 + pix_size * np.array([0.01])
width = np.array([1])

bands1 = np.arange(1, 47)
bands2 = np.arange(44)
yrs = list(range(2020, 2014, -1))
for iyr in yrs:
    os.chdir("/work/yy/gedi_1km/new_dataset/xlayers")

    out_file = f'X_data_{iyr}.vrt'
    # in_file = [
    #     f'ALOS_pct_{iyr}.tif',
    #     f'ALOS_pct_{iyr}_idx.tif',
    #     f'landsat8_1km_medi_{iyr}.tif',
    #     f'landsat8_1km_q1q3_{iyr}.tif',
    #     f'NBAR_1km_sw_b1_{iyr}.tif',
    #     f'NBAR_1km_sw_b2_{iyr}.tif',
    #     f'NBAR_1km_sw_b5_{iyr}.tif',
    #     # f'NBAR_1km_sw_b6_{iyr}.tif',
    #     f'NBAR_1km_sw_b7_{iyr}.tif',
    #     f'NBAR_b1_1km_meanstd{iyr}.tif',
    #     f'NBAR_b2_1km_meanstd{iyr}.tif',
    #     f'NBAR_b5_1km_meanstd{iyr}.tif',
    #     # f'NBAR_b6_1km_meanstd{iyr}.tif',
    #     f'NBAR_b7_1km_meanstd{iyr}.tif',
    #     f'NBAR_NDVI_1km_{iyr}.tif',
    #     f'LST_Night_1kmsw{iyr}.tif',
    #     f'LST_Night_1km_meanstd{iyr}.tif',
    #     f'LST_Day_1km_sw{iyr}.tif',
    #     f'LST_Day_1km_meanstd{iyr}.tif',
    # ]
    # in_fname = 'merge_list.txt'
    # with open(in_fname, 'w') as f:
    #     f.writelines("%s\n" % i for i in in_file)
    # rt.build_stack_vrt(in_fname, out_file)

# bands1 = np.arange(1, 47)
# bands2 = np.arange(37)
# yrs = [2014, 2021]
# for iyr in yrs:
#     # os.chdir("/work/yy/gedi_1km/new_dataset/xlayers")
#     #
#     # out_file = f'X_data_{iyr}.vrt'
#     # in_file = [
#     #     f'landsat8_1km_medi_{iyr}.tif',
#     #     f'landsat8_1km_q1q3_{iyr}.tif',
#     #     f'NBAR_1km_sw_b1_{iyr}.tif',
#     #     f'NBAR_1km_sw_b2_{iyr}.tif',
#     #     f'NBAR_1km_sw_b5_{iyr}.tif',
#     #     # f'NBAR_1km_sw_b6_{iyr}.tif',
#     #     f'NBAR_1km_sw_b7_{iyr}.tif',
#     #     f'NBAR_b1_1km_meanstd{iyr}.tif',
#     #     f'NBAR_b2_1km_meanstd{iyr}.tif',
#     #     f'NBAR_b5_1km_meanstd{iyr}.tif',
#     #     # f'NBAR_b6_1km_meanstd{iyr}.tif',
#     #     f'NBAR_b7_1km_meanstd{iyr}.tif',
#     #     f'NBAR_NDVI_1km_{iyr}.tif',
#     #     f'LST_Night_1kmsw{iyr}.tif',
#     #     f'LST_Night_1km_meanstd{iyr}.tif',
#     #     f'LST_Day_1km_sw{iyr}.tif',
#     #     f'LST_Day_1km_meanstd{iyr}.tif',
#     # ]
#     # in_fname = 'merge_list.txt'
#     # with open(in_fname, 'w') as f:
#     #     f.writelines("%s\n" % i for i in in_file)
#     # rt.build_stack_vrt(in_fname, out_file)
#     print(1)


    #%% get training
    os.chdir("/work/yy/gedi_1km/new_dataset")

    path_tif_15 = "global_026_icesat2gedi_xlayers_kmeans121_senth.vrt"
    X_15, y_15 = get_layers(path_tif_15, '', df1,
                            width[0], offsets[0], pix_size, bands1, responses,
                            locations=('y1', 'x1'), batch_size=50000, n_jobs=-32)

    path_tif_20 = f"xlayers/X_data_{iyr}.vrt"
    path_tfrecord_20 = f"{out_prefix}/training_obj_x{iyr}"
    X_20, _ = get_layers(path_tif_20, '', df1,
                            width[0], offsets[0], pix_size, bands2, responses,
                            locations=('y1', 'x1'), batch_size=50000, n_jobs=-32)

    n1 = np.sqrt(X_15.shape[0]).astype(int) // 1
    n2 = np.sqrt(X_15.shape[0]).astype(int) // 3
    print(f"Change N = {n1 * n2}")
    id1 = np.random.choice(X_15.shape[0], n1, replace=False)
    Parallel(n_jobs=-32, timeout=999999)(
        delayed(write_tfdata_change)(
            X_15, X_20[:,:,:,:-2], y_15, i_change,
            np.random.choice(X_15.shape[0], n2, replace=False),
            f"{out_prefix}/training_XrefXobjYref_y{iyr}",
        ) for i_change in tqdm(id1[:n1], desc='store change tfrecords')
    )
    print(f"No Change N = {X_15.shape[0]}")
    write_tfdata_nochange(X_15, X_20[:,:,:,:-2], y_15, f"{out_prefix}/training_XrefXobjYref_y{iyr}")






