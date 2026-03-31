import os
import pickle
import sys
import time

import dask.dataframe as dd
import matplotlib.pyplot as plt
import missingno as msno
import numpy as np
import tensorflow as tf
import urllib3
from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
)
from sklearn.model_selection import (
    train_test_split,
)
from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor

sys.path.append('/work/codes/a2105_global100')
from a2105_global100.ml_functions import (
    data_train_xgbbc,
    data_train_xgb,
    data_train_rfbc,
    data_train_rf,
    density_scatter_plot,
    residual_box_plot,
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE

if __name__ == "__main__":
    start = time.time()
    os.chdir("/work")

    bands = list(range(7))
    pix_size = 0.0009
    offsets = 0.00005 + pix_size * np.array([0.3])
    width = np.array([1])
    res = [100, ]

    path_tif = "x_layers/All_X_Layers.vrt"
    path_tfrecord = f"glas_lidar/tfrecords/training_yan106_i*.tfrecord"

    df = dd.read_csv(f"glas_lidar/csvs/training_yan106_*.csv").compute()

    # fig, ax = plt.subplots(figsize=[8, 3])
    # msno.matrix(df)
    # plt.savefig("output/global_003_glas_data_missing_info_plot.png", dpi=300, bbox_inches='tight')

    X = df.loc[:, 'X0':'X8'].values
    y = df.loc[:, 'RH10':'RH100'].values
    print(X.shape)

    # estimators = [
    #     ("scale", StandardScaler()),
    #     ("impute", SimpleImputer()),
    #     ("pca", MiniBatchSparsePCA(n_jobs=-1)),
    # ]
    # pipe0 = Pipeline(estimators)
    # pipe0.fit(X)
    # pickle.dump(pipe0, open("output/global_003_x_preprocessing_mdl.pkl", "wb"))
    pipe0 = pickle.load(open("output/global_003_x_preprocessing_mdl.pkl", "rb"))
    X_new = pipe0.transform(X)

    # scale_y = StandardScaler()
    # y_new = scale_y.fit_transform(y)
    # pickle.dump(scale_y, open("output/global_003_y_preprocessing_mdl.pkl", "wb"))
    scale_y = pickle.load(open("output/global_003_y_preprocessing_mdl.pkl", "rb"))
    y_new = scale_y.transform(y)

    # data_train_rfbc(X_new, y_new, outname=f"output/global_003_glas_xgbbc_model_rh")
    # data_train_rf(X_new, y_new, outname=f"output/global_003_glas_xgb_model_rh")
    # data_train_xgbbc(X_new, y_new, outname=f"output/global_003_glas_xgbbc_model_rh")
    # data_train_xgb(X_new, y_new, outname=f"output/global_003_glas_xgb_model_rh")

    outname = "output/global_003_glas_xgb_model_rh"
    X_train, X_test, y_train, y_test = train_test_split(
        X_new, y_new, test_size=30000, random_state=77
    )
    print("starting training")
    # mdl = MultiOutputRegressor(
    #     XGBRegressor(
    #         learning_rate=0.1,
    #         n_estimators=250,
    #         max_depth=9,
    #         colsample_bytree=0.6,
    #         ),n_jobs=-1
    # )
    # mdl.fit(X_train, y_train)
    # pickle.dump(
    #     mdl, open(f"{outname}_training.pkl", "wb")
    # )

    mdl = pickle.load(open(f"{outname}_training.pkl", "rb"))

    y_predn = mdl.predict(X_test)
    y_pred = scale_y.inverse_transform(y_predn)

    y_test = scale_y.inverse_transform(y_test)

    for i in range(y_test.shape[1]):
        y0 = y_test[:, i]
        r2, rmse = density_scatter_plot(
            y0[~np.isnan(y0)],
            y_pred[~np.isnan(y0), i],
            file_name=f"{outname}_val_i{i}.png",
        )
        residual_box_plot(
            y0[~np.isnan(y0)],
            y_pred[~np.isnan(y0), i],
            outname=f"{outname}_resid_i{i}.png",
        )
