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

sys.path.append('/work/codes/a2105_global100')
from a2105_global100.ml_functions import (
    data_train_xgbbc,
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE

if __name__ == "__main__":
    start = time.time()
    os.chdir("/work")
    out_name = "output/global_003"

    df = dd.read_csv(f"glas_lidar/csvs/training_yan106_*.csv").compute()
    X = df.loc[:, 'X0':'X8'].values
    y = df.loc[:, 'RH10':'RH100'].values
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
