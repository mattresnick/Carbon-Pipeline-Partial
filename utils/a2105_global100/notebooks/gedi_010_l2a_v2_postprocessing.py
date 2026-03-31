import glob
import os
import pickle
import sys
import time

import dask.dataframe as dd
import learn2map.raster_tools as rt
import numpy as np
import pandas as pd
import rioxarray
import tensorflow as tf
import urllib3
import xarray as xr
from joblib import Parallel, delayed
from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
)
from tqdm import tqdm

sys.path.append('/access-jpl-xu-sagemaker-01/codes/a2105_global100')
from a2105_global100.ml_functions import (
    regression_tfrecord_from_df,
    get_layers,
    write_tfdata_change, write_tfdata_nochange,
    load_tf,
    load_tf_xxy,
    data_change_prediction,
    data_train_lgbbc,
    StackRegressor,
)
from a2105_global100 import gedi_functions


def mask_fun2(da_lst):
    da0 = da_lst[0]
    print(da0.shape)
    da1 = da0[1:2,:,:].where(da0[1:2,:,:]>-970, -970)
    da1 = da1.where(da0[0,:,:]>=0, 0)
    da2 = da0[0:1,:,:] + da1.values
    da2 = da2.where((da2>0) | (da0[0:1,:,:]==-9999), 0)
    return da2


def raster_opts(file_lst, exec_fun, n_block, out_prefix, n_jobs=4):
    da0 = rioxarray.open_rasterio(file_lst[0], chunks=(-1, 3000, 3000))
    y_lst = np.linspace(0, da0.shape[1], n_block).astype(int)
    x_lst = np.linspace(0, da0.shape[2], n_block).astype(int)
    dim_y_lst = [(y_lst[i], y_lst[i+1]) for i in range(len(y_lst) - 1)]
    dim_x_lst = [(x_lst[i], x_lst[i+1]) for i in range(len(x_lst) - 1)]
    dim_y_arr = [dim_y_lst[i] for i in range(len(dim_y_lst)) for j in range(len(dim_x_lst))]
    dim_x_arr = [dim_x_lst[j] for i in range(len(dim_y_lst)) for j in range(len(dim_x_lst))]
    out_lst = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(gedi_functions.block_process)(
            dim_y_arr[i_dim],
            dim_x_arr[i_dim],
            file_lst,
            exec_fun,
            out_name=out_prefix
        ) for i_dim in tqdm(range(len(dim_x_arr))))
    out_file = f"{out_prefix}.vrt"
    gedi_functions.build_vrt_mosaic(out_lst, out_file)
    return out_file


#%% make agb maps

os.chdir('F:\Projects\\a1902alostexture\output')

out_prefix = "gedi009_agb_prediction_powern5_change2010/gedi009_2010_agb_prediction"
raster_opts([
    "agb_20_10.vrt",
], mask_fun2, 40, out_prefix)
cmmd = f"gdal_translate {out_prefix}.vrt {out_prefix}.tif -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
       f"-co PREDICTOR=2 -co NUM_THREADS=12 -ot Int16"
os.system(cmmd)


out_prefix = "gedi009_agb_prediction_powern5_change2015/gedi009_2015_agb_prediction"
raster_opts([
    "agb_20_15.vrt",
], mask_fun2, 40, out_prefix)
cmmd = f"gdal_translate {out_prefix}.vrt {out_prefix}.tif -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
       f"-co PREDICTOR=2 -co NUM_THREADS=12 -ot Int16"
os.system(cmmd)




#%% diff
os.chdir('F:\Projects\\a1902alostexture\output')

def mask_fun3(da_lst):
    da0 = da_lst[0]
    for i in range(1, len(da_lst)):
        da_lst[i]['y'] = da0.y.values
        da_lst[i]['x'] = da0.x.values
    da2 = da_lst[1].where((da0[0,:,:]!=60) & (da0[0,:,:]!=70) & (da0[0,:,:]!=80) & (da0[0,:,:]!=50), 0)
    return da2


def mask_fun4(da_lst):
    da0 = da_lst[0]
    for i in range(1, len(da_lst)):
        da_lst[i]['y'] = da0.y.values
        da_lst[i]['x'] = da0.x.values
    da2 = da_lst[1] - da0.values
    return da2


files = [
    "gedi009_agb_prediction_powern5_change2010/gedi009_2010_agb_prediction.tif",
    "gedi009_agb_prediction_powern5_change2015/gedi009_2015_agb_prediction.tif",
    "cnn50m_africa_power_alos19new_n5/gedi006_2019_prediction_agb_v3_mosaic.tif",
]
yr = [2010, 2015, 2020]
for i in range(3):
    out_prefix = f"gedi009_{yr[i]}_agb_prediction"
    raster_opts([
        "../input/lc/cgls_discrete_2015_250m_output.tif",
        files[i],
    ], mask_fun3, 40, out_prefix)
    cmmd = f"gdal_translate {out_prefix}.vrt {out_prefix}.tif -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
           f"-co PREDICTOR=2 -co NUM_THREADS=12 -ot Int16"
    os.system(cmmd)



files = [
    ["gedi009_2010_agb_prediction.tif","gedi009_2015_agb_prediction.tif",],
    ["gedi009_2010_agb_prediction.tif","gedi009_2020_agb_prediction.tif",],
    ["gedi009_2015_agb_prediction.tif","gedi009_2020_agb_prediction.tif",],
]
diffyr = ["2015-2010", "2020-2010", "2020-2015"]
for i in range(3):
    out_prefix = f"gedi009_{diffyr[i]}_agb_diff"
    raster_opts(
        files[i], mask_fun4, 40, out_prefix)
    cmmd = f"gdal_translate {out_prefix}.vrt {out_prefix}.tif -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
           f"-co PREDICTOR=2 -co NUM_THREADS=6 -ot Int16"
    os.system(cmmd)

