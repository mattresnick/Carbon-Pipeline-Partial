# extract icesat2 calibrated using gedi agb (corrected version)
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

#%% setup project

start = time.time()
# os.chdir("/work/yy/gedi_1km/new_dataset")
os.chdir("F:\Projects\\a1902alostexture\global\gedi_1km\\input\\new_dataset")

# in_file = [
#     "icesat_1km_2019_2021_flt.tif",
#     "globe_lc_3class_rs_flt.tif",
#     "gedi_final_agb_20220608.tif",
#     "global_rs_xlayers_flt32_kmeans.vrt"
# ]
path_tif = "global_icesat2lc_gediagb_xlayers_kmeans.vrt"  # manually remove the last band in the 1st layer
# in_fname = 'merge_list.txt'
# with open(in_fname, 'w') as f:
#     f.writelines("%s\n" % i for i in in_file)
# rt.build_stack_vrt(in_fname, path_tif)
print(1)

#%% extract training

out_name = "output/globe_023_gedicesat2_agb_sampling"

# # da0 = rioxarray.open_rasterio(path_tif, lock=False, chunks=(1, 3000, 3000))[20:21, :, :]
# # da_sample = da0.stack(sample=("y", "x")).transpose("sample", "band")
# # da_valid = da_sample.where(da_sample[:, 0] > -999, drop=True)
# # df = da_valid.to_pandas()
# # df.reset_index(inplace=True)
# # df.columns = ['y', 'x', 'target']
# # df.to_parquet(f'{out_name}_yxz.pqt')
#
# df0 = pd.read_parquet(f'{out_name}_yxz.pqt').astype(float)
# df0 = df0[df0.target > 20]
# dim0 = df0.shape[0]
# print(df0.shape)
# os.makedirs(f"{out_name}/tfrecords", exist_ok=True)
path_tfrecord_prefix = f"{out_name}/tfrecords/training_agblc"

# pix_size = 0.009  # ~1000m resolution
# offsets = 0.0000 + pix_size * np.array([0.01])
# width = np.array([1])
# bands = np.arange(70)
# nchunks = 200
#
# k = 0
# i_lst = np.linspace(0, dim0, nchunks, dtype=int).tolist()
# Parallel(n_jobs=-1)(
#     delayed(regression_tfrecord_from_df)(
#         df0.iloc[i_lst[i]:i_lst[i + 1], :],
#         path_tif,
#         f"{path_tfrecord_prefix}_i{i_lst[i]}.tfrecord",
#         bands=bands,
#         x_cols="xvar",
#         y_cols="yvar",
#         response=['target', ],
#         loc=("y", "x"),
#         offset=(-offsets[k], offsets[k]),
#         blocksize=(width[k], width[k]),
#         pix_size=pix_size,
#         partition_info={'number': i},
#     ) for i in range(len(i_lst) - 1))
#
# print(time.time() - start)
#
#
# path_tfrecord = f"{path_tfrecord_prefix}_i*.tfrecord"
#
#
# def tf_to_csv(j, element, outname):
#     arr = np.concatenate([element[1], element[0].reshape(element[1].shape[0], -1)], axis=1)
#     col_names = ['target', ] + \
#                 [f'X{i}' for i in range(len(bands) + 2)]
#     df1 = pd.DataFrame(arr, columns=col_names)
#     df1.to_csv(f"{outname}_i{j}.csv")
#
#
# k = 0
# ds = load_tf(
#     path_tfrecord,
#     x_features="xvar",
#     y_feature="yvar",
#     x_width=(width[k], width[k], len(bands) + 2),
#     y_width=(1,),
#     # compression="ZLIB",
#     compression="",
#     n_jobs=-1
# )
# list_n = Parallel(n_jobs=-1, prefer="threads")(
#     delayed(int)(1) for _ in tqdm(ds))
# print(f'number of records: {sum(list_n)}')
# ds1 = ds.batch(77000).prefetch(AUTOTUNE)
# Parallel(n_jobs=-1)(
#     delayed(tf_to_csv)(
#         ituple[0],
#         ituple[1],
#         f'{path_tfrecord_prefix}_',
#     ) for ituple in enumerate(ds1.as_numpy_iterator())
# )
print(1)


#%% training X extraction

df = dd.read_csv(f"{path_tfrecord_prefix}__i*.csv").compute()
df = df[df.X22.values > 0]
print(df.shape)
print(df.columns)

X = pd.concat([df.loc[:, 'X0':'X19'], df.loc[:, 'X24':'X69']], axis=1).values
# X = df.loc[:, 'X24':'X69'].values
estimators = [
    ("scale", StandardScaler()),
    ("impute", KNNImputer()),
    # ("pca", MiniBatchSparsePCA(n_jobs=-1)),
]
pipe0 = Pipeline(estimators)
pipe0.fit(X)
pickle.dump([pipe0, ], open(f"{out_name}_x_preprocessing_mdl.pkl", "wb"))
x_prep_lst = pickle.load(open(f"{out_name}_x_preprocessing_mdl.pkl", "rb"))

X = X[df.X21.values > 0, :]
print(X.shape)
lc = df.loc[df.X21.values > 0, 'X21'].values
y = df.loc[df.X21.values > 0, ['X22']].values

y_thresh = [400, 400, 100]
rh98_thresh = [60, 60, 30]
cat_lst = np.arange(1, 4)
model_lst = []
y0_lst = []
yhat_lst = []
X_train_lst = []
X_test_lst = []
y_train_lst = []
k_lst = []
y_scale_lst = []
for k in cat_lst:
    X1 = X[lc==k, :]
    y1 = y[lc==k, :]
    X1 = X1[(y1[:,-1]<y_thresh[k-1]), :]
    y1 = y1[(y1[:,-1]<y_thresh[k-1]), :]
    y1 = y1[(X1[:,19]<rh98_thresh[k-1]), :]
    X1 = X1[(X1[:,19]<rh98_thresh[k-1]), :]

    X_new = x_prep_lst[0].transform(X1)

    # model_regress = StackRegressor(X_new, y)
    # model_regress.load_models("{}_training.pkl".format(f"{out_prefix}_cat{k}"))
    model_regress, y0, yhat, X_train, y_train, X_test = data_train_lgbbc(
        X_new, y1, outname=f"{out_name}_calibration_{k}", scale_y=None)

    y0_lst.append(y0)
    yhat_lst.append(yhat)
    X_train_lst.append(X_train)
    X_test_lst.append(X_test)
    y_train_lst.append(y_train)
    model_lst.append(model_regress)

print('training done')

y_test = np.concatenate(y0_lst, axis=0)
y_pred = np.concatenate(yhat_lst, axis=0)

for i in range(y_test.shape[1]):
    y0 = y_test[:, i]
    if isinstance(y0, pd.core.series.Series):
        y0 = y0.values
    r2, rmse = density_scatter_plot(
        y0[~np.isnan(y0)],
        y_pred[~np.isnan(y0), i],
        x_limit=[0, 300],
        y_limit=[0, 300],
        file_name=f"{out_name}_calibration_all_scatter_i{i}.png",
    )
    residual_box_plot(
        y0[~np.isnan(y0)],
        y_pred[~np.isnan(y0), i],
        outname=f"{out_name}_calibration_all_resid_i{i}.png",
        floating=False,
    )
    residual2_box_plot(
        y0[~np.isnan(y0)],
        y_pred[~np.isnan(y0), i],
        outname=f"{out_name}_calibration_all_resid2_i{i}.png",
        floating=False,
    )

print(k_lst)


#%%  predictions
chunk_size = 1000
mask_band = 19
lc_band = 21
bands = list(range(20)) + list(range(24, 70))
out_prefix = f"{out_name}_calibration_prediction"
os.makedirs(out_prefix, exist_ok=True)

da_mask = rioxarray.open_rasterio(path_tif, lock=False)
ij_lst = [(i, j) for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))
          for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))]
# ij_lst = [(1, 30), (8, 114)]
print(ij_lst)

Parallel(n_jobs=-1, prefer="threads")(
# Parallel(n_jobs=4, )(
    delayed(data_catest_prediction)(
        ij,
        chunk_size,
        path_tif,
        x_prep_lst,
        cat_lst,
        model_lst,
        bands=bands,
        mask_band=mask_band,
        lc_band=lc_band,
        nbands_out=1,
        patchsize=(1, 1),
        strides=(1, 1),
        yprep_model=None,
        scale=1,
        out_type=np.float32,
        out_name=f"{out_prefix}/tile"
    ) for ij in tqdm(ij_lst, desc='Main'))

out_file = f"{out_prefix}_mosaic.vrt"
flist = f'{out_prefix}/tile*.tif'
in_files = glob.glob(flist)
build_vrt_mosaic(in_files, out_file)

cog_file = out_file.replace(".vrt", ".tif")
cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
       f"-co PREDICTOR=2 -co NUM_THREADS=16"
os.system(cmmd)


#%% prediction post processing
os.chdir("F:\Projects\\a1902alostexture\global\gedi_1km\\input\\new_dataset")
path_tif = "global_icesat2lc_gediagb_xlayers_kmeans.vrt"  # manually remove the last band in the 1st layer

da0 = rioxarray.open_rasterio('output/globe_023_gedicesat2_agb_sampling_calibration_prediction_mosaic_flt.tif')
da1 = rioxarray.open_rasterio(path_tif)[20, :, :]
da1['x'] = da0.x.values
da1['y'] = da0.y.values
da2 = da0.where(da1 > 20, np.nan)
da2.rio.to_raster('globe_023_gedicesat2_agb_sampling_calibration_prediction_mosaic_gt20pts.tif')



file_lst = [
    'globe_023_gedicesat2_agb_sampling_calibration_prediction_mosaic_gt20pts.tif',
    'agb_1km_wd_correct.tif',
    "agb_1km_wd_correct_af.tif",
]
path_tif = 'tmp1.vrt'
in_fname = 'merge_list.txt'
with open(in_fname, 'w') as f:
    f.writelines("%s\n" % i for i in file_lst)
rt.build_stack_vrt(in_fname, path_tif)

da0 = rioxarray.open_rasterio(path_tif)
da1 = da0[0,:,:].drop('band')
da2 = da0[1,:,:].drop('band')
da3 = da0[2,:,:].drop('band')
da2a = xr.where(np.isnan(da2), da1, da2)
da3a = xr.where(np.isnan(da3), da1, da3)
# da2a = xr.where(da2>-999, da2, da1)
# da3a = xr.where(da3>-999, da3, da1)
da23 = xr.concat([da2a, da3a], dim='band')
da23.rio.write_crs('EPSG:4326', inplace=True)
da23.rio.to_raster("gedi_final_agb_20220611.tif")

