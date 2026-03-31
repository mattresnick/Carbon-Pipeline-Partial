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

# os.chdir("/work/yy/gedi_1km/new_dataset/xlayers")


os.chdir("/work/yy/gedi_1km/new_dataset")
out_prefix = "output/global_037__agb_training_1004"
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
    [-180, 180],
    [-80, -45], [8, 30], [95, 163],
    [-50, -58], [8.5, 16], [70, 99], [106, 138],
    [-130, -104], [-88, -73], [0, 37],
    [-165, -128], [-96, -70], [72, 128],
]
responses = ['z1']
sample_n = [
    1000000,
    10000, 10000, 10000, 10000, 10000, 10000, 10000,
    10000, 10000, 10000, 10000, 10000, 10000,
]
mask_file = "xlayers/xlayer_10km/mask_10km.tif"
# z0_file = "output/global_029_kmeans_gedicesat2_noyx_0626_model_0_prediction_mosaic.tif"
z0_file = "xlayers/xlayer_10km/global_cd_2019.tif"
da0 = rioxarray.open_rasterio(z0_file)
da_lc = rioxarray.open_rasterio(mask_file)
da_lc['y'] = da0.y.values
da_lc['x'] = da0.x.values
da1 = da0.where(da_lc > 0, -9999)
z1_file = "output/global_cd_2019_mask.tif"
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

pix_size = 0.1  # ~1km resolution
offsets = 0.0000 + pix_size * np.array([0.01])
width = np.array([1])

iyr=2019
out_file = f'xlayers/xlayer_10km/X_data_{iyr}.vrt'
in_file = [
    f'xlayers/xlayer_10km/landsat8_10km_medi_{iyr}.tif',
    f'xlayers/xlayer_10km/landsat8_10km_q1q3_{iyr}.tif',
    f'xlayers/xlayer_10km/NBAR_10km_sw_b1_{iyr}.tif',
    f'xlayers/xlayer_10km/NBAR_10km_sw_b2_{iyr}.tif',
    f'xlayers/xlayer_10km/NBAR_10km_sw_b5_{iyr}.tif',
    # f'NBAR_1km_sw_b6_{iyr}.tif',
    f'xlayers/xlayer_10km/NBAR_10km_sw_b7_{iyr}.tif',
    f'xlayers/xlayer_10km/NBAR_b1_10km_meanstd{iyr}.tif',
    f'xlayers/xlayer_10km/NBAR_b2_10km_meanstd{iyr}.tif',
    f'xlayers/xlayer_10km/NBAR_b5_10km_meanstd{iyr}.tif',
    # f'NBAR_b6_1km_meanstd{iyr}.tif',
    f'xlayers/xlayer_10km/NBAR_b7_10km_meanstd{iyr}.tif',
    f'xlayers/xlayer_10km/NBAR_NDVI_10km_{iyr}.tif',
    f'xlayers/xlayer_10km/LST_Night_10kmsw{iyr}.tif',
    f'xlayers/xlayer_10km/LST_Night_10km_meanstd{iyr}.tif',
    f'xlayers/xlayer_10km/LST_Day_10km_sw{iyr}.tif',
    f'xlayers/xlayer_10km/LST_Day_10km_meanstd{iyr}.tif',
]
in_fname = 'merge_list.txt'
with open(in_fname, 'w') as f:
    f.writelines("%s\n" % i for i in in_file)
rt.build_stack_vrt(in_fname, out_file)

bands1 = np.arange(1, 33)
bands2 = np.arange(33)
yrs = list(range(2020, 2022, 1))
for iyr in yrs:
    # os.chdir("/work/yy/gedi_1km/new_dataset/xlayers/xlayer_10km")

    out_file = f'xlayers/xlayer_10km/X_data_{iyr}.vrt'
    in_file = [
        f'xlayers/xlayer_10km/landsat8_10km_medi_{iyr}.tif',
        f'xlayers/xlayer_10km/landsat8_10km_q1q3_{iyr}.tif',
        f'xlayers/xlayer_10km/NBAR_10km_sw_b1_{iyr}.tif',
        f'xlayers/xlayer_10km/NBAR_10km_sw_b2_{iyr}.tif',
        f'xlayers/xlayer_10km/NBAR_10km_sw_b5_{iyr}.tif',
        # f'NBAR_1km_sw_b6_{iyr}.tif',
        f'xlayers/xlayer_10km/NBAR_10km_sw_b7_{iyr}.tif',
        f'xlayers/xlayer_10km/NBAR_b1_10km_meanstd{iyr}.tif',
        f'xlayers/xlayer_10km/NBAR_b2_10km_meanstd{iyr}.tif',
        f'xlayers/xlayer_10km/NBAR_b5_10km_meanstd{iyr}.tif',
        # f'NBAR_b6_1km_meanstd{iyr}.tif',
        f'xlayers/xlayer_10km/NBAR_b7_10km_meanstd{iyr}.tif',
        f'xlayers/xlayer_10km/NBAR_NDVI_10km_{iyr}.tif',
        f'xlayers/xlayer_10km/LST_Night_10kmsw{iyr}.tif',
        f'xlayers/xlayer_10km/LST_Night_10km_meanstd{iyr}.tif',
        f'xlayers/xlayer_10km/LST_Day_10km_sw{iyr}.tif',
        f'xlayers/xlayer_10km/LST_Day_10km_meanstd{iyr}.tif',
    ]
    in_fname = 'merge_list.txt'
    with open(in_fname, 'w') as f:
        f.writelines("%s\n" % i for i in in_file)
    rt.build_stack_vrt(in_fname, out_file)


    #%% get training
    os.chdir("/work/yy/gedi_1km/new_dataset")

    path_tif_15 = "xlayers/xlayer_10km/X_data_2019.vrt"
    X_15, y_15 = get_layers(path_tif_15, '', df1,
                            width[0], offsets[0], pix_size, bands1, responses,
                            locations=('y1', 'x1'), batch_size=50000, n_jobs=-32)

    path_tif_20 = f"xlayers/xlayer_10km/X_data_{iyr}.vrt"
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






