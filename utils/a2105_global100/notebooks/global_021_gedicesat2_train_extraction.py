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
from sklearn.impute import SimpleImputer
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
from a2105_global100.ml_functions import (
    regression_tfrecord_from_df,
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
os.chdir("/work/yy/gedi_1km/new_dataset")
# os.chdir("F:\Projects\\a1902alostexture\global\gedi_1km\\input/new_dataset")

print(0)

#%% get cluster number

path_tfrecord_prefix = f"output/tfrecords/training_agblc"
csv_files = glob.glob(f"{path_tfrecord_prefix}__i*.csv")

lc0 = rioxarray.open_rasterio("gedi_1km_kmeans_120_flt.tif",
                              lock=False,
                              chunks=(1, 3000, 3000))[0,:,:]

for i in range(len(csv_files)):
    df = pd.read_csv(csv_files[i], index_col=0)
    lat = df.loc[:, 'X47'].values
    lon = df.loc[:, 'X48'].values
    lc = lc0.sel(y=xr.DataArray(lat, dims='z'), x=xr.DataArray(lon, dims='z'), method="nearest").values
    df['cluster'] = lc
    df.to_csv(f"{path_tfrecord_prefix}_kmeans_i{i}.csv")

