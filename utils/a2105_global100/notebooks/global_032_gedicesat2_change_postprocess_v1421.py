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

sys.path.append('/work/yy/code/a2105_global100')
from a2105_global100 import gedi_functions
from a2105_global100.ml_functions import (
    regression_tfrecord_from_df,
    get_layers,
    write_tfdata_change,
    write_tfdata_nochange,
    load_tf,
    load_tf_xxy,
    data_change_prediction,
    data_train_lgbbc,
    data_train_lgb,
    data_train_rfbc,
    density_scatter_plot,
    residual_box_plot,
    residual2_box_plot,
    StackRegressor
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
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


#%% training
os.chdir("/work/yy/gedi_1km/new_dataset/output")
z0_file = "global_029_kmeans_gedicesat2_noyx_0626_model_0_prediction_mosaic.tif"
da0 = rioxarray.open_rasterio(z0_file)

# # in_file = []
# yrs = [2014, 2021]
# for iyr in yrs:
#     cog_file = f"global_031_y{iyr}_agb_model_prediction_mosaic.tif"
#     da1 = rioxarray.open_rasterio(cog_file)
#     da1['y'] = da0.y
#     da1['x'] = da0.x
#     da2 = xr.where(da0>-999, da0+da1/10, -9999)
#     da2 = da2.where((da2>0) | (da2==-9999), 0)
#     out_file = f"global_032_y{iyr}_agb_estimated_mosaic.tif"
#     da2.rio.write_crs("EPSG:4326", inplace=True)
#     da2.rio.write_nodata(-9999, encoded=True, inplace=True)
#     da2.rio.to_raster(out_file,
#                       driver='COG', dtype='float32',
#                       num_threads='all_cpus', BIGTIFF='IF_SAFER')
#     # in_file.append(out_file)
#
# in_file = []
# yrs = list(range(2014, 2022))
# for iyr in yrs:
#     out_file = f"global_032_y{iyr}_agb_estimated_mosaic.tif"
#     in_file.append(out_file)
#
# in_fname = 'merge_list.txt'
# with open(in_fname, 'w') as f:
#     f.writelines("%s\n" % i for i in in_file)
# rt.build_stack_vrt(in_fname, "global_032_agb_estimated_2014_2021.vrt")

yrs = np.arange(2018, 2020)
for iyr in range(len(yrs)):
    out1 = f"global_032_y{yrs[iyr-1]}_agb_estimated_mosaic.tif"
    out2 = f"global_032_y{yrs[iyr]}_agb_estimated_mosaic.tif"
    da1 = rioxarray.open_rasterio(out1)
    da2 = rioxarray.open_rasterio(out2)
    da2['y'] = da1.y
    da2['x'] = da1.x
    da3 = da2 - da1
    da3.rio.write_crs("EPSG:4326", inplace=True)
    da3.rio.write_nodata(-9999, encoded=True, inplace=True)
    da3.rio.to_raster(f"global_032_agb_change_y{yrs[iyr]}-y{yrs[iyr-1]}.tif",
                      driver='COG', dtype='float32',
                      num_threads='all_cpus', BIGTIFF='IF_SAFER')

