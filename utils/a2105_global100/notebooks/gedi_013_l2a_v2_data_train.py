# import modules
import os
import sys
import glob
import time
import rioxarray
import xarray as xr
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dask.dataframe as dd
import scipy.ndimage as ndimage
import tensorflow as tf
from tensorflow.python.keras import backend as K
from sklearn.neighbors import NearestNeighbors
from skimage.util.shape import view_as_blocks
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import (
    PolynomialFeatures,
    StandardScaler,
    RobustScaler,
    PowerTransformer,
    QuantileTransformer,
)
import learn2map.raster_tools as rt
from sklearn.model_selection import (
    train_test_split,
)
import urllib3
from joblib import Parallel, delayed
from tqdm import tqdm
from tensorflow.python.keras import backend as K

sys.path.append('/work/yy/code/a2105_global100')
from a2105_global100.ml_functions import load_tf, reorganize_block_data, data_cnn_prediction, \
    density_scatter_plot, residual_box_plot, residual2_box_plot, \
    unet_encode, unet_decode, DecodeBlock, \
    regression_tfrecord_from_df, StackRegressor, extract_block_data
import a2105_global100.gedi_functions as gf


urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE
BATCH_SIZE = 256


def build_vrt_mosaic(in_file, out_file):
    in_fname = 'merge_list.txt'
    with open(in_fname, 'w') as f:
        f.writelines("%s\n" % i for i in in_file)
    command = f'gdalbuildvrt -overwrite -input_file_list {in_fname} {out_file}'
    print(command)
    output = os.system(command)
    print(output)


os.chdir("/work/yy")   # input folder

#%% get training csv

bands = [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
path_tif = '/work/x_layers/all_x_layers.vrt'
# bands = list(range(1))
# path_tif = '/work/x_layers/globe_srtm_100m.tif'

path_tfrecord_prefix = f"output/tfrecords_gedi100m/gedi013_training"
pix_size = 0.000898315284120
offsets = 0.00005 + pix_size * 0
width = 1

gedi_path = '/work/gedi_grids/global_power_100m'

# df_path = glob.glob(f"{gedi_path}/gedi_*.pqt")
#
# def print_file(df_file):
#     print(df_file)
#     pd.read_parquet(df_file)
#
# Parallel(n_jobs=-1)(
#     delayed(print_file)(
#         df_file
#     ) for df_file in df_path
# )

# os.chdir('/work/x_layers')
# x_paths = [
#     'alos_2020',
#     'srtm',
#     'L8new',
#     'L8_new_idx',
#     'L8new25_75',
# ]
# x_outfile = [
#     'alos_2020_globe.vrt',
#     'srtm_globe.vrt',
#     'L8new_globe.vrt',
#     'L8_new_idx_globe.vrt',
#     'L8new25_75_globe.vrt',
# ]
# for i in range(len(x_paths)):
#     df_path = glob.glob(f"{x_paths[i]}/*.tif")
#     build_vrt_mosaic(df_path, x_outfile[i])
#
# in_fname = 'merge_list.txt'
# with open(in_fname, 'w') as f:
#     f.writelines("%s\n" % i for i in x_outfile)
# rt.build_stack_vrt(in_fname, 'all_x_layers.vrt')
# os.system('gdalinfo all_x_layers.vrt')
# os.chdir("/work/yy")   # input folder


df_train = dd.read_parquet(f"{gedi_path}/gedi_*.pqt", engine='pyarrow')
df_new = df_train.repartition(partition_size="33MB")

res = df_new.map_partitions(
    regression_tfrecord_from_df,
    path_tif,
    path_tfrecord=f"{path_tfrecord_prefix}",
    bands=bands,
    x_cols="xvar",
    y_cols="yvar",
    response=['rh50_mean', 'rh75_mean', 'rh90_mean', 'rh95_mean', 'rh98_mean'],
    loc=("y", "x"),
    offset=(-offsets, offsets),
    blocksize=(width, width),
    meta=(None, int),
)
res.compute()

# n = 900000
# list_df = [df_train[i:i+n] for i in range(0, len(df_train), n)]
# Parallel(n_jobs=-1)(
#     delayed(regression_tfrecord_from_df)(
#         list_df[i].persist(),
#         path_tif,
#         f"{path_tfrecord_prefix}_train_{i}.tfrecord",
#         bands=bands,
#         x_cols="xvar",
#         y_cols="yvar",
#         response=['sample'],
#         loc=("y", "x"),
#         offset=(-offsets, offsets),
#         blocksize=(width, width)
#     ) for i in tqdm(range(len(list_df)))
# )



