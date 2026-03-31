import os
import pickle
import sys
import time

import dask.dataframe as dd
import tensorflow as tf
import urllib3
from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
)

sys.path.append('/work/yy/code/a2105_global100')
from a2105_global100.ml_functions import (
    data_train_xgbbc,
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE

if __name__ == "__main__":
    start = time.time()
    os.chdir("/work/yy")
    out_name = "output/globe100m_RH_withxy"

    df = dd.read_csv(f"input/train003/*.csv").compute()
    x_bands = [f'X{iX}' for iX in range(30)] + ['lat', 'lon']
    X = df.loc[:, x_bands].values
    y = df.loc[:, ['RH50','RH75','RH90','RH95','RH98']].values
    print(X.shape)

    estimators = [
        ("scale", StandardScaler()),
        ("impute", SimpleImputer()),
        ("pca", MiniBatchSparsePCA(n_jobs=-1)),
    ]
    pipe0 = Pipeline(estimators)
    pipe0.fit(X)
    pickle.dump(pipe0, open(f"{out_name}_x_preprocessing_mdl.pkl", "wb"))
    pipe0 = pickle.load(open(f"{out_name}_x_preprocessing_mdl.pkl", "rb"))
    X_new = pipe0.transform(X)
    scale_y = StandardScaler()
    y_new = scale_y.fit_transform(y)
    pickle.dump(scale_y, open(f"{out_name}_y_preprocessing_mdl.pkl", "wb"))
    model_regress, r2, rmse = data_train_xgbbc(X_new, y_new, outname=f"{out_name}_glas_xgbbc_model")
