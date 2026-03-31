import os
import pickle
import sys
import time

import dask.dataframe as dd
import matplotlib.pyplot as plt
import missingno as msno
import numpy as np
import pandas as pd
import tensorflow as tf
import urllib3
from joblib import Parallel, delayed
from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
)
from sklearn.model_selection import (
    train_test_split,
)

# sys.path.append('/access-jpl-xu-sagemaker-01/codes/a2105_global100')
sys.path.append('/data4/a2105_global100')
from a2105_global100.ml_functions import (
    data_train_lgbbc, load_tf, density_scatter_plot, residual_box_plot
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE

if __name__ == "__main__":
    start = time.time()
    # os.chdir("/work")
    os.chdir("/data6/global_100m")

    bands = list(range(7))
    pix_size = 0.0009
    offsets = 0.00005 + pix_size * np.array([0.3])
    width = np.array([1])
    res = [100, ]

    path_tif = "x_layers/All_X_Layers.vrt"
    path_tfrecord = f"glas_lidar/tfrecords/training_agb_i*.tfrecord"


    def tf_to_csv(j, element, outname):
        arr = np.concatenate([element[1], element[0].reshape(element[1].shape[0], -1)], axis=1)
        col_names = ['agb', 'weight'] + \
                    [f'X{i}' for i in range(len(bands) + 2)]
        df1 = pd.DataFrame(arr, columns=col_names)
        df1.to_csv(f"{outname}_i{j}.csv")


    k = 0
    # ds = load_tf(
    #     path_tfrecord,
    #     x_features="xvar",
    #     y_feature="yvar",
    #     x_width=(width[k], width[k], len(bands) + 2),
    #     y_width=(2,),
    #     compression="ZLIB",
    #     n_jobs=-1
    # )
    # records_n = tf.data.experimental.cardinality(ds).numpy()
    # print("records_n = {}".format(records_n))
    # ds1 = ds.batch(5000).prefetch(AUTOTUNE)
    #
    # Parallel(n_jobs=-1)(
    #     delayed(tf_to_csv)(
    #         ituple[0],
    #         ituple[1],
    #         'glas_lidar/csvs/training_agb_',
    #     ) for ituple in enumerate(ds1.as_numpy_iterator())
    # )

    df = dd.read_csv(f"glas_lidar/csvs/training_agb_*.csv").compute()

    # fig, ax = plt.subplots(figsize=[8, 3])
    # msno.matrix(df)
    # plt.savefig("output/global_003_glas_data_missing_info_plot.png", dpi=300, bbox_inches='tight')

    X = df.loc[:, 'X0':'X8'].values
    y = df.loc[:, ['agb']].values
    # wt = df.loc[:, ['weight']].values
    print(X.shape)
    X = X[y[:, 0]>0, :]
    y = y[y[:, 0]>0, :]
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

    model_regress = data_train_lgbbc(X_new, y_new, outname=f"output/global_003_plotalsglas_lgbbc_model_agb")

    X_train, X_test, y_train, y_test = train_test_split(
        X_new, y_new, test_size=10000, random_state=77
    )
    model_y_pred = model_regress.meta_model_predict_biascorr(X_test, y_test)
    model_y_pred = scale_y.inverse_transform(model_y_pred)
    y_test = scale_y.inverse_transform(y_test)
    for i in range(y.shape[1]):
        y0 = y_test[:, i]
        if isinstance(y0, pd.core.series.Series):
            y0 = y0.values
        r2, rmse = density_scatter_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            file_name=f"output/global_003_plotalsglas_lgbbc_model_agb_scatter_test_i{i}.png",
        )
        residual_box_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            outname=f"output/global_003_plotalsglas_lgbbc_model_agb_resid_test_i{i}.png",
        )
