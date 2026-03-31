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



#%% train
print(0)
y_cat = ['X0', 'X1']
path_tfrecord_prefix = f"output/tfrecords/training_agblc"
train_prefix = "output/global_020_gedicesat2_noxy_n51"
df = dd.read_csv(f"{path_tfrecord_prefix}__i*.csv").compute()

# idx = (df.loc[:, 'X2'] > 10) | (df.loc[:, 'X47'] < 51)
idx = df.loc[:, 'X47'] < 51

# X = df.loc[:, 'X2':'X48'].values
X = df.loc[:, 'X2':'X46'].values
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
X_new = pipe0.transform(X)
print(X.shape)

cases = [1, 0]
for icase in cases[1:]:
    start = time.time()
    y = df.loc[:, [y_cat[icase]]].values

    X_new = X_new[idx, :]
    y = y[idx, :]

    out_prefix = f"{train_prefix}_model"
    data_train_lgbbc(X_new, y, outname=f"{out_prefix}_{icase}")

    print(f'training done. time ({time.time()-start})')


