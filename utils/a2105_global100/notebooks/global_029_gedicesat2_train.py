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



#%% train
print(0)
y_cat = ['target', ]
out_name = "output/global_029_kmeans_gedicesat2_noyx_0909"
path_tfrecord_prefix = f"output/global_028_global_rs_agb_training/new_tfrecords_training"
train_prefix = "output/global_029_kmeans_gedicesat2_noyx_0909"
os.makedirs(f"{train_prefix}/", exist_ok=True)

# df = dd.read_csv(f"{path_tfrecord_prefix}_i*.csv").compute()
#
# idx = df.loc[:, 'X45'] >= 0  # kmeans cluster
#
# X = df.loc[:, 'X1':'X46'].values  # no yx locations
# estimators = [
#     ("scale", StandardScaler()),
#     ("impute", SimpleImputer()),
#     # ("pca", MiniBatchSparsePCA(n_jobs=-1)),
# ]
# pipe0 = Pipeline(estimators)
# pipe0.fit(X)
# pickle.dump([pipe0, ], open(f"{train_prefix}_x_preprocessing_mdl.pkl", "wb"))
# x_prep_lst = pickle.load(open(f"{train_prefix}_x_preprocessing_mdl.pkl", "rb"))
# pipe0 = x_prep_lst[0]
# X_new0 = pipe0.transform(X)
# print(X.shape)

chunk_size = 1500
mask_band = 45
lc_band = 45
bands = np.arange(1, 47)

path_tif = "global_026_icesat2gedi_xlayers_kmeans121_senth.vrt"

# cases = [0, ]
# for icase in cases[:1]:
#     start = time.time()
#     y = df.loc[:, [y_cat[icase]]].values
#
#     X_new = X_new0[idx, :]
#     y = y[idx, :]
#     cluster = df.loc[:, 'X45'].values
#     cluster = cluster[idx]
#
#     model_lst = []
#     k_lst = []
#     y0_lst = []
#     yhat_lst = []
#     for k in range(121):
#         out_prefix = f"{train_prefix}_model_{icase}_kmeans{k}"
#         idx1 = cluster==k
#         if np.sum(idx1) > 2000:
#             print(f"cluster: {k}")
#             model_regress, y0, yhat, X_train, y_train, X_test = \
#                 data_train_lgbbc(X_new[idx1,:], y[idx1,:], outname=f"{out_prefix}_{icase}",
#                                  show_plot=False,
#                                  )
#             y0_lst.append(y0)
#             yhat_lst.append(yhat)
#             model_lst.append(model_regress)
#             k_lst.append(k)
#     y_test = np.concatenate(y0_lst, axis=0)
#     y_pred = np.concatenate(yhat_lst, axis=0)
#
#     for i in range(y_test.shape[1]):
#         y0 = y_test[:, i]
#         if isinstance(y0, pd.core.series.Series):
#             y0 = y0.values
#         r2, rmse = density_scatter_plot(
#             y0[~np.isnan(y0)],
#             y_pred[~np.isnan(y0), i],
#             file_name=f"{train_prefix}_model_{icase}_kmeans_all_scatter_i{i}.png",
#         )
#         residual_box_plot(
#             y0[~np.isnan(y0)],
#             y_pred[~np.isnan(y0), i],
#             outname=f"{train_prefix}_model_{icase}_kmeans_all_resid_i{i}.png",
#             floating=False,
#         )
#         residual2_box_plot(
#             y0[~np.isnan(y0)],
#             y_pred[~np.isnan(y0), i],
#             outname=f"{train_prefix}_model_{icase}_kmeans_all_resid2_i{i}.png",
#             floating=False,
#         )
#     print(f'training done. time ({time.time()-start})')
#
#
#     # predictions
#     start = time.time()
#
#     da_mask = rioxarray.open_rasterio(path_tif, lock=False)
#     ij_lst = [(i, j) for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))
#               for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))]
#     print(ij_lst)
#
#     out_prefix = f"{train_prefix}_model_{icase}/model_prediction"
#     os.makedirs(f"{train_prefix}_model_{icase}", exist_ok=True)
#
#     Parallel(n_jobs=-1, )(
#         delayed(data_catest_prediction)(
#             ij,
#             chunk_size,
#             path_tif,
#             x_prep_lst,
#             k_lst,
#             model_lst,
#             bands=bands,
#             mask_band=mask_band,
#             lc_band=lc_band,
#             nbands_out=1,
#             patchsize=(1, 1),
#             strides=(1, 1),
#             yprep_model=None,
#             withxy=False,
#             # withxy=True,
#             scale=1,
#             out_type=np.float32,
#             out_name=f"{out_prefix}"
#         ) for ij in tqdm(ij_lst, desc='Main'))
#
#     out_file = f"{train_prefix}_model_{icase}_prediction_mosaic.vrt"
#     flist = f'{out_prefix}*.tif'
#     in_files = glob.glob(flist)
#     build_vrt_mosaic(in_files, out_file)
#
#     cog_file = out_file.replace(".vrt", ".tif")
#     cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
#            f"-co PREDICTOR=2 -co NUM_THREADS=16"
#     os.system(cmmd)
#
#     print(f'prediction done. time ({time.time()-start})')


in_file = f"{train_prefix}_model_0_prediction_mosaic.tif"
out_file = f"{train_prefix}_model_0_prediction_mosaic_reg.tif"
mask_file = f"/work/yy/gedi_1km/new_dataset/xlayers/new_mask0908.tif"
rt.raster_clip(mask_file, in_file, out_file)

da0 = rioxarray.open_rasterio(out_file)
da1 = rioxarray.open_rasterio(mask_file)
da1['y'] = da0.y
da1['x'] = da0.x
carbon = da0.where(da0>0, 0)
carbon = carbon.where((da1==1), 0)
carbon = carbon.where((da1>-1), -9999)
carbon.rio.write_crs("EPSG:4326", inplace=True)
carbon.rio.write_nodata(-9999, encoded=True, inplace=True)
out_file = f"{train_prefix}_model_0_prediction_mosaic_reg_mskd.tif"
carbon.rio.to_raster(out_file,
                     driver='COG', dtype='float32',
                     num_threads='all_cpus', BIGTIFF='IF_SAFER')
