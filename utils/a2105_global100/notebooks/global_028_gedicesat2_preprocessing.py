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



#%% pre-processing
print(0)
# da0 = rioxarray.open_rasterio("gedi_1km/gedi_np_50_xu.tif")
# da1 = rioxarray.open_rasterio("gedi_1km/agb_1km_wd_correct_af_include_asia.tif")
#
# da2 = da1.where(da0>0.5, np.nan)
# da2.rio.write_crs('EPSG:4326', inplace=True)
# da2.rio.to_raster("gedi_1km/gedi_agb_20220626.tif")
print(1)

#%% get training
print(0)
# out_name = "output/global_028_gedi_rs_agb_training"
# # da0 = rioxarray.open_rasterio(
# #     "gedi_1km/gedi_agb_20220626.tif",
# #     lock=False, chunks=(1, 3000, 3000))[0:1, :, :]
# # da_sample = da0.stack(sample=("y", "x")).transpose("sample", "band")
# # da_valid = da_sample.where(da_sample[:, 0] > -999, drop=True)
# # df = da_valid.to_pandas()
# # df.reset_index(inplace=True)
# # df.columns = ['y', 'x', 'target']
# # df.to_parquet(f'{out_name}_samples.pqt')
#
# fname = f'{out_name}_samples.pqt'
# df0 = pd.read_parquet(fname).astype(float)
# df0a = df0[df0.y < 51]
#
# df1 = pd.read_csv("gedi_1km/lidar_biomass_tropic.csv")
# df1.columns = ['y', 'x', 'np', 'target']
# df1a = df1[df1.np > 50]
# df1b = pd.concat([df1a] * 3)
#
# df2 = pd.concat([df0a, df1b[['y','x','target']]])
#
# path_tif = "gedi_final_agb_20220611.tif"  # old agb file with icesat2 data in it
# da0 = rioxarray.open_rasterio(path_tif, lock=False, chunks=(1, 3000, 3000))[0:1, :, :]
# da_sample = da0.stack(sample=("y", "x")).transpose("sample", "band")
# da_valid = da_sample.where((da_sample[:, 0] > -999) & (da_sample.y > 52), drop=True)
# df = da_valid.to_pandas()
# df.reset_index(inplace=True)
# df.columns = ['y', 'x', 'target']
#
# df3 = pd.concat([df2, df])
# out_name = "output/global_028_global_rs_agb_training"
# df3.to_parquet(f'{out_name}_samples.pqt')
print(1)

#%% extract training
fname = f'output/global_028_global_rs_agb_training_samples.pqt'
df0 = pd.read_parquet(fname).astype(float)

path_tif = "global_026_icesat2gedi_xlayers_kmeans121_senth.vrt"
dim0 = df0.shape[0]
print(df0.shape)
out_name = "output/global_028_global_rs_agb_training"
path_tfrecord_prefix = f"{out_name}/tfrecords_training"
os.makedirs(out_name, exist_ok=True)

pix_size = 0.009  # ~1000m resolution
offsets = 0.0000 + pix_size * np.array([0.01])
width = np.array([1])
bands = np.arange(47)

print(f"number of records: {dim0}")
nchunks = 250

k = 0
i_lst = np.linspace(0, dim0, nchunks, dtype=int).tolist()
Parallel(n_jobs=-1)(
    delayed(regression_tfrecord_from_df)(
        df0.iloc[i_lst[i]:i_lst[i + 1], :],
        path_tif,
        f"{path_tfrecord_prefix}_i{i_lst[i]}",
        bands=bands,
        x_cols="xvar",
        y_cols="yvar",
        response=['target',],
        loc=("y", "x"),
        offset=(-offsets[k], offsets[k]),
        blocksize=(width[k], width[k]),
        pix_size=pix_size,
        partition_info={'number': i},
    ) for i in tqdm(range(len(i_lst) - 1)))

print(time.time() - start)

path_tfrecord = f"{path_tfrecord_prefix}_i*.tfrecord"


def tf_to_csv(j, element, outname):
    arr = np.concatenate([element[1], element[0].reshape(element[1].shape[0], -1)], axis=1)
    col_names = ['target', ] + \
                [f'X{i}' for i in range(len(bands) + 2)]
    df1 = pd.DataFrame(arr, columns=col_names)
    df1.to_csv(f"{outname}_i{j}.csv")


k = 0
ds = load_tf(
    path_tfrecord,
    x_features="xvar",
    y_feature="yvar",
    x_width=(width[k], width[k], len(bands) + 2),
    y_width=(1,),
    # compression="ZLIB",
    compression="",
    n_jobs=-1
)
# list_n = Parallel(n_jobs=-1, prefer="threads")(
#     delayed(int)(1) for _ in tqdm(ds))
# print(f'number of records: {sum(list_n)}')

ds1 = ds.batch(177000).prefetch(AUTOTUNE)

Parallel(n_jobs=-1)(
    delayed(tf_to_csv)(
        ituple[0],
        ituple[1],
        f'{path_tfrecord_prefix}',
    ) for ituple in tqdm(enumerate(ds1.as_numpy_iterator()))
)


