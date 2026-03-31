import os
import pickle
import sys
import time
import pandas as pd
import numpy as np
import dask.dataframe as dd
import tensorflow as tf
from sklearn.model_selection import (
    train_test_split,
)
import urllib3
from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
)
sys.path.append('/work/yy/code/a2105_global100')
from a2105_global100.ml_functions import StackRegressor
from a2105_global100.ml_functions import density_scatter_plot
from a2105_global100.ml_functions import (
    data_train_xgbbc,
    data_train_lgbbc,
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE

if __name__ == "__main__":
    start = time.time()
    os.chdir("/work/yy")

    out_name = f"output/icesat_calibration100m/test"
    df = dd.read_csv(f"input/test/*_traning.csv").compute().iloc[:30, :]
    df_train, df_test = train_test_split(df, test_size=0.2)
    df_train.to_csv("input/test/test_training2.csv")
    df_test.to_csv("input/test/test_prediction2.csv")
    print(df_train)
    print(df_test)

    df = dd.read_csv(f"input/test/*_training2.csv").compute()
    print(df.info())
    X = df.loc[:, 'X0':'X1'].values
    y_cols = ['y1']
    y = df.loc[:, y_cols].values

    # X, pred_X, y, vali_Y = train_test_split(X, y, test_size=0.2)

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
    # scale_y = StandardScaler()
    # y_new = scale_y.fit_transform(y)
    # pickle.dump(scale_y, open(f"{out_name}_y_preprocessing_mdl.pkl", "wb"))
    X_new1 = X
    y_new1 = y
    print(X_new1)
    print(y_new1)
    # print(y_new.shape)
    # X_new1 = X_new[np.isfinite(np.mean(X_new, axis=1)) & np.isfinite(np.mean(y_new, axis=1)), :]
    # y_new1 = y_new[np.isfinite(np.mean(X_new, axis=1)) & np.isfinite(np.mean(y_new, axis=1)), :]
    # print(y_new1.shape)
    # print(X_new1.max())
    # print(X_new1.min())
    # print(y_new1.max())
    # print(y_new1.min())


    # if X_new1.shape[0] > 3000:
    #     _, X_cv, _, y_cv = train_test_split(
    #         X_new1, y_new1, test_size=3000, random_state=77
    #     )
    # else:
    X_cv = X_new1
    y_cv = y_new1
    model_regress = StackRegressor(X_cv, y_cv)
    print(X_cv.shape)
    model_pipe, params_grid = model_regress.setup_lgb_model(
        # param_grid={
        #     # "pca": [None],
        #     "learn__estimator__n_estimators": [100, 300, 500],
        #     "learn__estimator__num_leaves": [30, 100, 400],
        #     "learn__estimator__learning_rate": [0.001, 0.01, 0.1],
        #     # "learn__estimator__max_depth": [6, 9, 12, 15],
        #     # "learn__estimator__colsample_bytree": [0.3, 0.6, 0.9],
        # }
    )
    model_regress.grid_opts(model_pipe, params_grid, k=3, n_jobs=-1)
    # model_regress.meta_model_biascorr(X=X_new1, y=y_new1, k=3)
    model_regress.meta_model(X=X_new1, y=y_new1, k=3)
    model_regress.save_models(outname=f"{out_name}_training.pkl")

    df_X = dd.read_csv(f"input/test/*prediction2.csv").compute()
    # df_loc = df_X[['lat', 'lon']]
    df_loc=df_X[['y1']]
    pred_X = df_X.loc[:, 'X0':'X1'].values
    # pred_X = pipe0.transform(pred_X)
    vali_Y= df_X.loc[:, y_cols].values
    print(pred_X)
    print(vali_Y)
    # model_y_pred = model_regress.meta_model_predict_biascorr(pred_X)
    model_y_pred = model_regress.meta_model_predict(pred_X)
    # model_y_pred = scale_y.inverse_transform(model_y_pred)
    # for icol in range(1):
    #     col_name = y_cols[icol]
    #     df_loc[col_name] = model_y_pred[:, icol]
    # df_loc.to_csv(f'{out_name}_icesat_calibration.csv')

    print(model_y_pred.shape)
    for i in range(y.shape[1]):
        y0 = vali_Y[:, i]
        if isinstance(y0, pd.core.series.Series):
            y0 = y0.values
        r2, rmse = density_scatter_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            # model_y_pred[~np.isnan(y0)],
            file_name=f"{out_name}_scatter_i{i}.png",
        )

    # model_regress, r2, rmse = data_train_xgbbc(X_new, y_new, outname=f"{out_name}_glas_xgbbc_model")

    # df_X = dd.read_csv(f"input/train008/gdi_ice_prediction_xlays_{i}*.csv").compute()
    # df_loc = df_X[['lat', 'lon']]
    # pred_X = df_X.loc[:, 'X0':'X19'].values
    # pred_X = pipe0.transform(pred_X)
    # model_y_pred = model_regress.meta_model_predict_biascorr(pred_X)
    # model_y_pred = scale_y.inverse_transform(model_y_pred)
    # for icol in range(5):
    #     col_name = y_cols[icol]
    #     df_loc[col_name] = model_y_pred[:, icol]
    # df_loc.to_csv(f'{out_name}_icesat.csv')
