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
import matplotlib.pyplot as plt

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
from scipy.optimize import curve_fit
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.append('/work/yy/code/a2105_global100')
from a2105_global100.ml_functions import (
    regression_tfrecord_from_df,
    load_tf,
    data_catest_prediction,
    data_xgb_prediction,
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
print(1)


#%% train
print(0)
y_cat = ['target', ]
out_name = "output/global_029_kmeans_gedicesat2_noyx_0909"
path_tfrecord_prefix = f"output/global_028_global_rs_agb_training/tfrecords_training"
train_prefix = "output/global_029_kmeans_gedicesat2_noyx_0909_err"
os.makedirs(f"{train_prefix}/", exist_ok=True)

df = dd.read_csv(f"{path_tfrecord_prefix}_i*.csv").compute()

idx = df.loc[:, 'X45'] >= 0  # kmeans cluster

X = df.loc[:, 'X1':'X46'].values  # no yx locations
estimators = [
    ("scale", StandardScaler()),
    ("impute", SimpleImputer()),
    # ("pca", MiniBatchSparsePCA(n_jobs=-1)),
]
pipe0 = Pipeline(estimators)
pipe0.fit(X)
pickle.dump([pipe0, ], open(f"{train_prefix}_x_preprocessing_mdl.pkl", "wb"))
x_prep_lst = pickle.load(open(f"{train_prefix}_x_preprocessing_mdl.pkl", "rb"))
pipe0 = x_prep_lst[0]
X_new0 = pipe0.transform(X)
print(X.shape)

cases = [0, ]

# for icase in cases[:1]:
icase = 0
start = time.time()
y = df.loc[:, [y_cat[icase]]].values

X_new = X_new0[idx, :]
y = y[idx, :]
cluster = df.loc[:, 'X45'].values
cluster = cluster[idx]

model_lst = []
k_lst = []
y0_lst = []
yhat_lst = []
for k in range(121):
    out_prefix = f"{train_prefix}_model_{icase}_kmeans{k}"
    idx1 = cluster==k
    if np.sum(idx1) > 2000:
        print(f"cluster: {k}")
        model_regress, y0, yhat, X_train, y_train, X_test = \
            data_train_lgbbc(X_new[idx1,:], y[idx1,:], outname=f"{out_prefix}_{icase}",
                             show_plot=False,
                             )
        y0_lst.append(y0)
        yhat_lst.append(yhat)
        model_lst.append(model_regress)
        k_lst.append(k)
y_test = np.concatenate(y0_lst, axis=0)
y_pred = np.concatenate(yhat_lst, axis=0)

df = pd.DataFrame({'Measured': y_test.ravel(), 'Predicted': y_pred.ravel()})
df['Residual'] = df['Predicted'] - df['Measured']
ybins = pd.qcut(df['Predicted'], 10)
df['y_bins'] = ybins
df2 = df[df.isnull().sum(axis=1) < 1]
df_group = df2.groupby('y_bins').agg({'Residual': np.var, 'Predicted': np.mean})
y0 = df_group["Residual"]
x0 = df_group["Predicted"]


def func(x, a, b, c):
    return a * x ** b + c


popt, pcov = curve_fit(func, x0, y0, p0=[1, 1, 10], bounds=(0, [25, 5, 200]))
fig, ax = plt.subplots(figsize=(8, 4))
plt.plot(x0, y0, 'o', label='data')
plt.plot(x0, func(x0, *popt), '--',
         label='fit: a=%5.3f, b=%5.3f, c=%5.3f' % tuple(popt))
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.savefig(f"{train_prefix}_model_{icase}_kmeans_all_mse_uncert1", dpi=300, bbox_inches='tight')
plt.close(fig)
print(f'pixel error est. done. time ({time.time() - start})')


class ModelUncert1:
    """
    Curve fitting with 1-D input data
    """
    def __init__(self, model, params):
        self.model = model
        self.params = params

    def meta_model_predict(self, X):
        X = X.ravel()
        X[X<0] = 0
        y_hat = self.model(X, *self.params)[:, None]
        y_hat = np.sqrt(y_hat)
        return y_hat


# predictions
start = time.time()

model1 = ModelUncert1(func, popt)

for iyr in range(2014, 2022):
    # path_tif = "output/global_029_kmeans_gedicesat2_noyx_0626_model_0_prediction_mosaic.tif"
    path_tif = f"output/global_032_y{iyr}_agb_estimated_mosaic.tif"
    da_mask = rioxarray.open_rasterio(path_tif, lock=False)

    chunk_size = 1500
    ij_lst = [(i, j) for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))
              for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))]
    print(ij_lst)

    out_prefix = f"{train_prefix}_model_{icase}/model_prediction_y{iyr}"
    os.makedirs(f"{train_prefix}_model_{icase}", exist_ok=True)

    mask_band = 0
    bands = [0]
    Parallel(n_jobs=-1, )(
        delayed(data_xgb_prediction)(
            ij,
            chunk_size,
            path_tif,
            model1,
            xprep_model=None,
            yprep_model=None,
            bands=bands,
            mask_band=mask_band,
            nbands_out=1,
            patchsize=(1, 1),
            strides=(1, 1),
            useXY=False,
            scale=1,
            out_type=np.float32,
            out_name=f"{out_prefix}"
        ) for ij in tqdm(ij_lst, desc='Main'))

    out_file = f"{train_prefix}_model_{icase}_pred_y{iyr}_uncert1_mosaic.vrt"
    flist = f'{out_prefix}*.tif'
    in_files = glob.glob(flist)
    build_vrt_mosaic(in_files, out_file)

    cog_file = out_file.replace(".vrt", ".tif")
    cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
           f"-co PREDICTOR=2 -co NUM_THREADS=16"
    os.system(cmmd)


