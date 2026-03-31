import os
import pickle
import sys
import time
import glob

import dask.dataframe as dd
import pandas as pd
import numpy as np
import rioxarray
import tensorflow as tf
import urllib3
import learn2map.raster_tools as rt
import matplotlib.pyplot as plt

from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
)
from sklearn.model_selection import (
    train_test_split,
)
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.append('/work/yy/code/a2105_global100')
from a2105_global100.ml_functions import (
    data_catest_prediction,
    data_train_lgbbc,
    density_scatter_plot,
    residual_box_plot,
    residual2_box_plot,
    StackRegressor
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE



start = time.time()
os.chdir('F:\Projects\\a1902alostexture\global\gedi_1km')


local_r2_lst = []
local_rmse_lst = []
local_bias_lst = []
global_r2_lst = []
global_rmse_lst = []
global_bias_lst = []
for icv in range(6):

    out_name = f"output/globe_RH_kmeans_cv_i{icv}"
    # df = pd.read_csv(f"iceat_training25_withxlays_kmean.csv")
    # df = df.append(pd.read_csv(f"gedi_training50_withxlays_kmean.csv"))
    # df = df[df.RH98 > 0].sample(5000000)
    # df.to_csv('gedicesat2_training_sample5M_kmeans.csv')

    df = pd.read_csv(f"gedicesat2_training_sample5M_kmeans.csv")
    df = df.sample(800000)
    x_grid = np.arange(-180, 181, 5)
    y_grid = np.arange(-90, 91, 5)
    N = 360
    id_x = np.random.RandomState(1234).choice(len(x_grid)-1, N)
    id_y = np.random.RandomState(1234).choice(len(y_grid)-1, N)
    id_all = df.index.values
    id_lst = []
    for i in range(N):
        print(i)
        idxy = (df['lat']>y_grid[id_y[i]]) & (df['lat']<y_grid[id_y[i]+1]) & \
             (df['lon'] > x_grid[id_x[i]]) & (df['lon'] < x_grid[id_x[i]+1])
        id_lst.append(id_all[idxy])
    id_select = np.concatenate(id_lst)
    id_unique = np.unique(id_select)
    df_test = df.loc[id_unique, :]
    df_train = df.drop(labels=id_unique, axis=0)

    # plt.figure(figsize=(8, 3.5))
    # plt.scatter(df_train.lon, df_train.lat, s=0.03, linewidths=0, marker='.')
    # plt.scatter(df_test.lon, df_test.lat, s=0.03, linewidths=0, marker='.')
    # plt.savefig('cv_map.png', dpi=300)
    # plt.close()

    x_bands = [f'X{iX}' for iX in range(31)] + ['lat', 'lon']
    y_bands = ['RH50','RH75','RH90','RH95','RH98']
    X_train = df_train.loc[:, x_bands].values
    y_train = df_train.loc[:, y_bands].values
    X_test = df_test.loc[:, x_bands].values
    y_test = df_test.loc[:, y_bands].values
    print(X_train.shape)
    print(X_test.shape)


    # training
    estimators = [
        ("scale", StandardScaler()),
        ("impute", SimpleImputer()),
        ("pca", MiniBatchSparsePCA(n_jobs=-1)),
    ]
    # pipe0 = Pipeline(estimators)
    # pipe0.fit(X_train)
    # pickle.dump([pipe0, ], open(f"{out_name}_x_preprocessing_mdl.pkl", "wb"))
    x_prep_lst = pickle.load(open(f"output/globe_RH_kmeans_cv_x_preprocessing_mdl.pkl", "rb"))
    X_new = x_prep_lst[0].transform(X_train)
    # scale_y = StandardScaler()
    # pickle.dump(scale_y, open(f"{out_name}_y_preprocessing_mdl.pkl", "wb"))
    scale_y = pickle.load(open(f"output/globe_RH_kmeans_cv_y_preprocessing_mdl.pkl", "rb"))
    y_new = scale_y.fit_transform(y_train)

    out_prefix = f"{out_name}_model"
    X_lc = df_train['X30'].values.astype(int)
    cat_lst = np.arange(120)
    model_lst = []
    y0_lst = []
    yhat_lst = []
    X_train_lst = []
    X_test_lst = []
    y_train_lst = []
    k_lst = []
    for k in cat_lst:
        X1 = X_new[X_lc == k, :]
        y1 = y_new[X_lc == k, :]
        if X1.shape[0] > 10:
            print(k)
            print(X1.shape[0])
            k_lst.append(k)
            model_regress, y0, yhat, X_train, y_train, X_test = data_train_lgbbc(X1, y1, outname=f"{out_prefix}_cat{k}", scale_y=scale_y, show_plot=False)
            y0_lst.append(y0)
            yhat_lst.append(yhat)
            X_train_lst.append(X_train)
            X_test_lst.append(X_test)
            y_train_lst.append(y_train)
            model_lst.append(model_regress)
    print('training done')


    # one model
    X_train = np.concatenate(X_train_lst, axis=0)
    y_train = np.concatenate(y_train_lst, axis=0)
    _, X_cv, _, y_cv = train_test_split(
        X_train, y_train, test_size=8000, random_state=77
    )
    mdl = StackRegressor(X_cv, y_cv)
    model_pipe, params_grid = mdl.setup_lgb_model(
        param_grid={
            "learn__estimator__n_estimators": [600],
            "learn__estimator__num_leaves": [60],
            "learn__estimator__learning_rate": [0.001],
        }
    )
    mdl.grid_opts(model_pipe, params_grid, k=3, n_jobs=-1)
    mdl.meta_model_biascorr(X=X_train, y=y_train, k=3)

    # validation one model
    X_test = df_test.loc[:, x_bands].values
    y_test = df_test.loc[:, y_bands].values
    X_new = x_prep_lst[0].transform(X_test)
    y_new = scale_y.fit_transform(y_test)
    model_y_pred = mdl.meta_model_predict_biascorr(X_new, y_new)
    model_y_pred = scale_y.inverse_transform(model_y_pred)
    id_sample = np.random.RandomState(77).choice(len(y_new), 25000, replace=False)
    y0_test = y_test[id_sample, :]
    model_y_pred = model_y_pred[id_sample, :]

    for i in range(y0_test.shape[1]):
        y0 = y0_test[:, i]
        if isinstance(y0, pd.core.series.Series):
            y0 = y0.values
        r2, rmse, bias = density_scatter_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            file_name=f"{out_prefix}_old_scatter_i{i}.png",
        )
        residual_box_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            outname=f"{out_prefix}_old_resid_i{i}.png",
            floating=True,
        )
        residual2_box_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            outname=f"{out_prefix}_old_resid2_i{i}.png",
            floating=True,
        )
    global_r2_lst.append(r2)
    global_rmse_lst.append(rmse)
    global_bias_lst.append(bias)


    # clustered model
    model_dict = dict(zip(k_lst, model_lst))
    X_new = x_prep_lst[0].transform(X_test)
    y_new = scale_y.fit_transform(y_test)
    X_lc = df_test['X30'].values.astype(int)
    y0_lst = []
    yh_lst = []
    for k in cat_lst:
        X1 = X_new[X_lc == k, :]
        y1 = y_new[X_lc == k, :]
        if (k in k_lst) & (X1.shape[0] > 0):
            model_regress = model_dict[k]
            model_y_pred = model_regress.meta_model_predict_biascorr(X1, y1)
            model_y_pred = scale_y.inverse_transform(model_y_pred)
            yh_lst.append(model_y_pred)
            y0_lst.append(scale_y.inverse_transform(y1))
    y_pred = np.concatenate(yh_lst, axis=0)
    y0_test = np.concatenate(y0_lst, axis=0)

    id_sample = np.random.RandomState(77).choice(len(y_pred), 25000, replace=False)
    y0_test = y0_test[id_sample, :]
    y_pred = y_pred[id_sample, :]

    for i in range(y0_test.shape[1]):
        y0 = y0_test[:, i]
        if isinstance(y0, pd.core.series.Series):
            y0 = y0.values
        r2, rmse, bias = density_scatter_plot(
            y0[~np.isnan(y0)],
            y_pred[~np.isnan(y0), i],
            file_name=f"{out_prefix}_all_scatter_i{i}.png",
        )
        residual_box_plot(
            y0[~np.isnan(y0)],
            y_pred[~np.isnan(y0), i],
            outname=f"{out_prefix}_all_resid_i{i}.png",
            floating=True,
        )
        residual2_box_plot(
            y0[~np.isnan(y0)],
            y_pred[~np.isnan(y0), i],
            outname=f"{out_prefix}_all_resid2_i{i}.png",
            floating=True,
        )
    local_r2_lst.append(r2)
    local_rmse_lst.append(rmse)
    local_bias_lst.append(bias)

    print(k_lst)
