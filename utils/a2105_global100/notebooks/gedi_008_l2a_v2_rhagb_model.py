# import modules
import os
import sys
import time
import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rioxarray
from joblib import Parallel, delayed
import seaborn as sns
import urllib3
import xarray as xr
from scipy.cluster import hierarchy
from scipy.stats import spearmanr
from collections import defaultdict
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import roc_auc_score, r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
from dtreeviz.trees import dtreeviz
from tqdm import tqdm
from sklearn.preprocessing import (
    QuantileTransformer,
)

sys.path.append('a2105_global100')
# sys.path.append('/data2/a2105_global100')
# sys.path.append('/work/codes/a2105_global100')
from a2105_global100.ml_functions import data_train_rfe, \
    density_scatter_plot, data_train_lgbbc, data_train_xgbbc, data_train_xgb, \
    data_train_rfbc, data_train_rf, data_train_ridge, extract_block_data, \
    data_train_ridgeClassifier, data_train_lgb, data_train_ensemble
from a2105_global100 import gedi_functions

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


#%% mch to agb

start = time.time()
os.chdir("F:\Projects\\a1902alostexture\input\lidar_data\gedi_lidar\\v2")
# os.chdir("/data2/output")

df2 = pd.read_parquet(f"gedi_002_l2av2_250m_als_overlapv0v1_power_df3.pqt").convert_dtypes()
print(df2.info())
print(df2.columns)
# df4 = pd.read_parquet(f"gedi_002_l2av2_250m_als_testv0_power_df3.pqt").convert_dtypes()

lc_file = "../../../lc/cgls_discrete_2015_250m_output_combined.tif"
da1 = rioxarray.open_rasterio(lc_file)
lc_train = da1.sel(y=xr.DataArray(df2.y.values, dims='z'),
                    x=xr.DataArray(df2.x.values, dims='z'),
                    method="nearest", tolerance=0.0015).values.ravel()

vcf_file = "../../../lc/cgls_vcf_2015_250m_output.tif"
da1 = rioxarray.open_rasterio(vcf_file)
vcf_train = da1.sel(y=xr.DataArray(df2.y.values, dims='z'),
                    x=xr.DataArray(df2.x.values, dims='z'),
                    method="nearest", tolerance=0.0015).values.ravel()

rh_file = "../../../../output/cnn50m_africa_power_alos19new_n5/gedi006_2019_prediction_rhsx10_mosaic.tif"
da1 = rioxarray.open_rasterio(rh_file)
rh_train = da1.sel(y=xr.DataArray(df2.y.values, dims='z'),
                    x=xr.DataArray(df2.x.values, dims='z'),
                    method="nearest", tolerance=0.0015).transpose().values

params = [[1.88, 1.55], [6.16, 1.17], [25.6, 6.1]]
lr_bound = [[1, 1], [2, 3], [0, 4]]
agb_out = np.full([df2.shape[0], ], np.nan)
vcf_out = np.full([df2.shape[0], ], np.nan)
lc_out = np.full([df2.shape[0], ], 0)
for k in range(3):
    idx = (lc_train>=lr_bound[k][0]) & (lc_train>=lr_bound[k][1])
    agb1 = params[k][0] * df2['target_0'][idx] ** params[k][1]
    if k==2:
        idx = (lc_train == lr_bound[k][0]) | (lc_train == lr_bound[k][1])
        agb1 = params[1][0] * df2['target_0'][idx] ** params[1][1]
        # agb1 = params[k][0] * (df2['target_0'][idx] * vcf_train[idx]) + params[k][1]
    vcf = vcf_train[idx]
    agb_out[idx] = agb1
    vcf_out[idx] = vcf
    lc_out[idx] = k + 1
df2['agb'] = agb_out
df2['lc_africa'] = lc_out
df2['vcf'] = vcf_out
print(df2.shape)
df2.to_csv('gedi_002_l2av2_250m_als_overlapv0v1_power_df3agb.csv')

df2b = pd.read_csv("F:\Projects\\a1902alostexture\global\csvs\source\\agb\\agb_als_210811.csv", index_col=0)

# dist = 0.001123
dist = 0.001588
df3 = gedi_functions.field_lidar_overlap(df2b, df2[['y', 'x', 'target_0']].values, yx_col1=['lat', 'lon'],
                          max_distance=dist, p=2, thres=3,
                          metrics=['mean'], keep_shape2=True)
df3a = df3[['y','x','agb_mean','shot_count']].rename({'shot_count': 'shot_count_100m'}, axis=1)
df4 = pd.concat([df3a, df2.iloc[:, 5:]], axis=1)

df4.to_csv('gedi_002_l2av2_250m_als_overlapv0v1_power_df4agb.csv')


#% filter
print(0)
# df2 = pd.read_csv('gedi_002_l2av2_250m_als_overlapv0v1_power_df3agb.csv', index_col=0)
# print(df2.shape)
# print(df2.agb.quantile(0.97))
# idx = (df2.shot_count >= 5) & ((df2.rh25_mean > 8.44) |
#                                ((df2.rh25_mean > 0) & (df2.energy_total_mean > 10000)) |
#                                ((df2.rh25_mean <= 0) & (df2.energy_total_mean > 5000))) & (df2.agb >= 0) & (
#               df2.agb <= 800) & (np.sum(df2.isnull(), axis=1)==0)
# df2a = df2[idx]
# print(df2a.shape)
# rh_X1 = rh_train[idx.to_list(),:]
# rh_X2 = vcf_out[idx.to_list()][:, None]
# rh_X = np.concatenate([rh_X1, rh_X2], axis=1)
#
# # X = df2a[['rh2_mean', 'rh5_mean', 'rh10_mean', 'rh25_mean', 'rh50_mean', 'rh75_mean',
# #           'rh90_mean', 'rh95_mean', 'rh98_mean',
# #           'rh2_max', 'rh5_max', 'rh10_max', 'rh25_max', 'rh50_max', 'rh75_max',
# #           'rh90_max', 'rh95_max', 'rh98_max',
# #           'vcf']].values
# X = df2a[['rh25_mean', 'rh50_mean', 'rh75_mean',
#           'rh90_mean', 'rh95_mean', 'rh98_mean',
#           'rh25_max', 'rh50_max', 'rh75_max',
#           'rh90_max', 'rh95_max', 'rh98_max',
#           'vcf']].values
# X[:, :-1] = X[:, :-1] * 10
# # X[:, :] = X[:, :] * 10
# rh_X = rh_X[:, [3,4,5,6,7,8,12,13,14,15,16,17,18]]
# y = df2a['agb'].values

df2 = pd.read_csv('gedi_002_l2av2_250m_als_overlapv0v1_power_df4agb.csv', index_col=0)
print(df2.shape)
print(df2.agb.quantile(0.97))
idx = (df2.shot_count >= 5) & ((df2.rh25_mean > 8.44) |
                               ((df2.rh25_mean > 0) & (df2.energy_total_mean > 10000)) |
                               ((df2.rh25_mean <= 0) & (df2.energy_total_mean > 5000))) & (df2.agb >= 0) & (
              df2.agb <= 800) & (np.sum(df2.isnull(), axis=1) == 0) & (
    df2.shot_count_100m >= 6
)
df2a = df2[idx]
print(df2a.shape)
rh_X1 = rh_train[idx.to_list(),:]
rh_X2 = vcf_out[idx.to_list()][:, None]
rh_X = np.concatenate([rh_X1, rh_X2], axis=1)

# X = df2a[['rh2_mean', 'rh5_mean', 'rh10_mean', 'rh25_mean', 'rh50_mean', 'rh75_mean',
#           'rh90_mean', 'rh95_mean', 'rh98_mean',
#           'rh2_max', 'rh5_max', 'rh10_max', 'rh25_max', 'rh50_max', 'rh75_max',
#           'rh90_max', 'rh95_max', 'rh98_max',
#           'vcf']].values
X = df2a[['rh25_mean', 'rh50_mean', 'rh75_mean',
          'rh90_mean', 'rh95_mean', 'rh98_mean',
          'rh25_max', 'rh50_max', 'rh75_max',
          'rh90_max', 'rh95_max', 'rh98_max',
          # 'vcf',
          ]].values
# X[:, :-1] = X[:, :-1] * 10
X[:, :] = X[:, :] * 10
# rh_X = rh_X[:, [3,4,5,6,7,8,12,13,14,15,16,17,18]]
rh_X = rh_X[:, [3,4,5,6,7,8,12,13,14,15,16,17]]
y = df2a['agb'].values


#%% regression model
print(0)
# X = X[:, :-1]
# rh_X = rh_X[:, :-1]

# tfm = QuantileTransformer(output_distribution='normal')
# y1b = tfm.fit_transform(y[:, None]).ravel()

for k in range(3):
    print(k)
    idx = df2a['lc_africa']==k+1
    idx = idx.to_list()
    X1 = X[idx, :]
    y1 = y[idx]
    rh_X1 = rh_X[idx, :]
    if k==2:
        id2 = y1>150
        idx2 = np.arange(y.shape[0])[idx]
        idx2 = idx2[id2]
        X = np.delete(X, idx2, axis=0)
        rh_X = np.delete(rh_X, idx2, axis=0)
        y = np.delete(y, idx2, axis=0)
    if k==0:
        id2 = df2a[idx]['x'] < 15
        x0 = y1[id2]
        y0 = df2a[idx]['agb_mean'][id2].values
        y1[id2] = y0
        y[idx] = y1

xgb = data_train_lgbbc(rh_X, y[:, None], outname=f"gedi_008_rh_agb_rfe_n5power")
# xgb = data_train_rfe(X, y, outname=f"gedi_008_rh_agb_rfe_n5power")
# xgb = data_train_rfe(X, y1b, outname=f"gedi_008_rh_agb_rfe_n5power")
# xgb = data_train_rfbc(X, y, outname=f"gedi_008_rh_agb_rfe_n5power")

# y1hat = xgb[0].meta_model_predict(X).ravel()
y1hat = xgb[0].meta_model_predict_biascorr(X).ravel()
# y1hat = xgb[0].best_models[0].predict(X)
# y1hat = tfm.inverse_transform(y1hat[:, None]).ravel()
r2, rmse = density_scatter_plot(
    y,
    y1hat,
    file_name=f"gedi_008_rh_agb_lbc_n5power_xyscatter.png",
)

# y1hat = xgb[0].meta_model_predict(rh_X).ravel()
y1hat = xgb[0].meta_model_predict_biascorr(rh_X).ravel()
# y1hat = xgb[0].best_models[0].predict(rh_X)
# y1hat = tfm.inverse_transform(y1hat[:, None]).ravel()
r2, rmse = density_scatter_plot(
    y,
    y1hat,
    file_name=f"gedi_008_predrh_agb_lbc_n5power_xyscatter.png",
)
model_lst = [xgb[0]]

# xgb = data_train_lgbbc(X, y[:, None], outname=f"gedi_008_rh_agb_lgb_n5power")
# r2, rmse = density_scatter_plot(
#     y,
#     xgb[0].best_models[0].predict(X).ravel(),
#     file_name=f"gedi_008_rh_agb_lgb_n5power_xyscatter.png",
# )
# r2, rmse = density_scatter_plot(
#     y,
#     xgb[0].best_models[0].predict(rh_X).ravel(),
#     file_name=f"gedi_008_predrh_agb_lgb_n5power_xyscatter.png",
# )

# xgb = data_train_rfbc(X, y, outname=f"gedi_008_rh_agb_rf_n5power")
# r2, rmse = density_scatter_plot(
#     y,
#     xgb[0].best_models[0].predict(X).ravel(),
#     file_name=f"gedi_008_rh_agb_rf_n5power_xyscatter.png",
# )
# r2, rmse = density_scatter_plot(
#     y,
#     xgb[0].best_models[0].predict(rh_X).ravel(),
#     file_name=f"gedi_008_predrh_rf_n5power_xyscatter.png",
# )
print(1)

#%% alternative model list --v3 (gabon agb corrected)
model_lst = []
pred_lst = []
y_lst = []
for k in range(3):
    print(k)
    idx = df2a['lc_africa']==k+1
    idx = idx.to_list()
    X1 = X[idx]
    y1 = y[idx]
    rh_X1 = rh_X[idx, :]
    if k==2:
        X1 = X1[y1<150,:]
        rh_X1 = rh_X1[y1<150,:]
        y1 = y1[y1<150]

    if k==0:
        id2 = df2a[idx]['x'] < 15
        x0 = y1[id2]
        y0 = df2a[idx]['agb_mean'][id2].values
        df0 = df2a[idx][['agb_mean','agb','y','x']][id2]
        df0.to_csv("gedi_002_l2av2_250m_als_overlapv0v1_power_df4agb_gabon.csv")
        y1[id2] = y0

    xgb = data_train_lgbbc(rh_X1, y1[:, None], outname=f"gedi_008_rh2_agb_lgbbc_n5power_lc{k}")
    y1hat = xgb[0].meta_model_predict_biascorr(X1).ravel()
    r2, rmse = density_scatter_plot(
        y1,
        y1hat.ravel(),
        file_name=f"gedi_008_rh2_agb_lgbbc_n5power_xyscatter_lc{k}.png",
    )
    y1hat = xgb[0].meta_model_predict_biascorr(rh_X1).ravel()
    r2, rmse = density_scatter_plot(
        y1,
        y1hat.ravel(),
        file_name=f"gedi_008_predrh2_agb_lgbbc_n5power_xyscatter_lc{k}.png",
    )
    y_lst.append(y1)
    pred_lst.append(y1hat)
    model_lst.append(xgb[0])

    # # X1 = X1[:, :-1]
    # # rh_X1 = rh_X1[:, :-1]
    #
    # # tfm = QuantileTransformer(output_distribution='normal')
    # # y1b = tfm.fit_transform(y1[:, None]).ravel()
    # # xgb = data_train_rfe(X1, y1b, outname=f"gedi_008_rh2_agb_rfe_n5power_lc{k}")
    # xgb = data_train_lgbbc(rh_X1, y1[:, None], outname=f"gedi_008_rh2_agb_lgbbc_n5power_lc{k}")
    # # xgb = data_train_rfe(X1, y1, outname=f"gedi_008_rh2_agb_rfe_n5power_lc{k}")
    # y1hat = xgb[0].meta_model_predict_biascorr(X1).ravel()
    # # y1hat = xgb[0].best_models[0].predict(X1)
    # # y1hat = tfm.inverse_transform(y1hat[:, None]).ravel()
    # r2, rmse = density_scatter_plot(
    #     y1,
    #     y1hat.ravel(),
    #     file_name=f"gedi_008_rh2_agb_lgbbc_n5power_xyscatter_lc{k}.png",
    # )
    # y1hat = xgb[0].meta_model_predict_biascorr(rh_X1).ravel()
    # # y1hat = xgb[0].best_models[0].predict(rh_X1)
    # # y1hat = tfm.inverse_transform(y1hat[:, None]).ravel()
    # r2, rmse = density_scatter_plot(
    #     y1,
    #     y1hat.ravel(),
    #     file_name=f"gedi_008_predrh2_agb_lgbbc_n5power_xyscatter_lc{k}.png",
    # )
    # y_lst.append(y1)
    # pred_lst.append(y1hat)
    # model_lst.append(xgb[0])


    # x_bins = np.linspace(np.quantile(y1, 0.01), np.quantile(y1, 0.99), 25).tolist()
    # x_bins = [-999] + x_bins + [9999]
    # arr_lst = []
    # xy_lst = []
    # for i_bin in range(len(x_bins)-3):
    #     lbound = x_bins[i_bin]
    #     rbound = x_bins[i_bin+3]
    #     idx = (y1>=lbound) & (y1<=rbound)
    #     arr_i = np.concatenate([X1[idx,:],
    #                             y1[idx,None],
    #                             np.full([np.sum(idx), 1], i_bin),
    #                             np.full([np.sum(idx), 1], np.mean(y1[idx])),
    #                             # np.full([np.sum(idx), 1], np.mean(y1)),
    #                             ], axis=1)
    #     arr_lst.append(arr_i)
    #     xy_lst.append(np.mean(y1[idx]))
    #     # xy_lst.append(np.mean(y1))
    # df2g = pd.DataFrame(np.concatenate(arr_lst),
    #                     columns=[f"X{i}" for i in range(X1.shape[1])]+['y','y_cat','y_mean'])
    # xy_arr = np.array(xy_lst)
    # # dfgroup = dftmp.groupby(by='y_cat').agg(['mean', 'std'])
    # # xlst = []
    # # for i in range(12):
    # #     x_mean = dfgroup[f"X{i}"]['mean']
    # #     x_std = dfgroup[f"X{i}"]['std']
    # #     y_mean = dfgroup['y']['mean']
    # #     # fig = plt.figure()
    # #     # plt.errorbar(y_mean, x_mean, x_std, linestyle='None', marker='^')
    # #     # plt.xlabel('AGB')
    # #     # plt.ylabel(f'X{i}')
    # #     # plt.savefig(f"gedi_008_predrh2_agb_errorbar_X{i}_lc{k}.png")
    # #     # plt.close(fig)
    # #     xlst.append(x_mean)
    # # X1b = np.stack(xlst, axis=-1)
    # # xgb = data_train_rfe(X1b, y_mean, outname=f"gedi_008_rh3_agb_rfe_n5power_lc{k}")
    # # r2, rmse = density_scatter_plot(
    # #     y_mean.values,
    # #     xgb[0].best_models[0].predict(X1b),
    # #     file_name=f"gedi_008_rh3_agb_rfe_n5power_xyscatter_lc{k}.png",
    # # )
    # # r2, rmse = density_scatter_plot(
    # #     y1,
    # #     xgb[0].best_models[0].predict(rh_X1[:, :-1]),
    # #     file_name=f"gedi_008_predrh3_agb_rfe_n5power_xyscatter_lc{k}.png",
    # # )
    #
    #
    # # xgb = data_train_rfbc(rh_X1, y1, outname=f"gedi_008_rh_agb_rf_n5power_lc{k}")
    # # r2, rmse = density_scatter_plot(
    # #     y1,
    # #     xgb[0].best_models[0].predict(X1).ravel(),
    # #     file_name=f"gedi_008_rh_agb_rf_n5power_xyscatter_lc{k}.png",
    # # )
    # # r2, rmse = density_scatter_plot(
    # #     y1,
    # #     xgb[0].best_models[0].predict(rh_X1).ravel(),
    # #     file_name=f"gedi_008_predrh_rf_n5power_xyscatter_lc{k}.png",
    # # )
    #
    # X1b = df2g.loc[:, 'X0':'X12'].values
    # # X1b = df2g.loc[:, 'X0':'X18'].values
    # df2g['y_diff'] = df2g['y'].values - df2g['y_mean'].values
    # y1b = df2g['y_cat'].values
    # y1c = df2g['y_diff'].values
    # mdl1 = data_train_ridgeClassifier(X1b, y1b, outname=f"gedi_008_rh3_agb_ridgeC_n5power_lc{k}")
    # yhat_lc = mdl1[0].best_models[0].predict(X1b)
    # r2, rmse = density_scatter_plot(
    #     y1b,
    #     yhat_lc,
    #     file_name=f"gedi_008_rh3_agb_ridgeC_n5power_xyscatter.png",
    # )
    #
    # yhat_mean = xy_arr[yhat_lc.astype(int)]
    # X2 = np.concatenate([X1b,yhat_lc[:,None]],axis=1)
    # # mdl2 = data_train_rfbc(X2, y1c, outname=f"gedi_008_rh3_agb_diff_n5power_lc{k}")
    # mdl2 = data_train_rfe(X2, y1c, outname=f"gedi_008_rh3_agb_diff_n5power_lc{k}")
    # # mdl2 = data_train_rfe(X2, df2g['y'].values, outname=f"gedi_008_rh3_agb_diff_n5power_lc{k}")
    # yhat = mdl2[0].best_models[0].predict(X2) + yhat_mean
    # r2, rmse = density_scatter_plot(
    #     df2g['y'].values,
    #     yhat,
    #     file_name=f"gedi_008_rh3_agb_diff_n5power_xyscatter.png",
    # )
    # yhat_lc = mdl1[0].best_models[0].predict(rh_X1)
    # X2 = np.concatenate([rh_X1,yhat_lc[:,None]],axis=1)
    # yhat_mean = xy_arr[yhat_lc.astype(int)]
    # yhat = mdl2[0].best_models[0].predict(X2) + yhat_mean
    # r2, rmse = density_scatter_plot(
    #     y1,
    #     yhat,
    #     file_name=f"gedi_008_predrh_agb_CR_n5power_xyscatter.png",
    # )

pred0 = np.concatenate(pred_lst)
y0 = np.concatenate(y_lst)
r2, rmse = density_scatter_plot(
    y0,
    pred0,
    file_name=f"gedi_008_rh2_lgbbc_rfe_n5power_xyscatter_all.png",
)



#%% prediction --v3

def agb_prediction(block_id, chunk_size, path_tif1, path_tif2, path_lc, model_lst, out_name='tmp'):
    out_file1 = f"{out_name}_{block_id[0]}_{block_id[1]}.tif"
    if os.path.isfile(out_file1):
        print(out_file1)
        return 0
    else:
        da1 = rioxarray.open_rasterio(path_tif1, lock=False)
        da2 = rioxarray.open_rasterio(path_tif2, lock=False)
        da3 = rioxarray.open_rasterio(path_lc, lock=False)
        arr_new1, da1y, da1x, max_x, max_y = extract_block_data(da1, block_id, chunk_size, (1, 1), (1, 1))
        arr_new2, da1y, da1x, max_x, max_y = extract_block_data(da2, block_id, chunk_size, (1, 1), (1, 1))
        arr_lc, da1y, da1x, max_x, max_y = extract_block_data(da3, block_id, chunk_size, (1, 1), (1, 1))
        idx = np.arange(block_id[1] * chunk_size + 1 // 2, max_x, 1)
        idy = np.arange(block_id[0] * chunk_size + 1 // 2, max_y, 1)
        x1 = da3.x[idx[:arr_new1.shape[2]]]
        y1 = da3.y[idy[:arr_new1.shape[1]]]
        crs = da3.rio.crs

        arr_x = np.concatenate([arr_new1, arr_new2], axis=0)
        arr_x = arr_x.reshape([arr_x.shape[0], -1]).transpose()
        lc0 = arr_lc.ravel()

        # lc_cat = [[1,], [2, 3], [0, 4]]
        lc_cat = [[1, 2, 3, 0, 4]]
        pred0 = np.full([arr_x.shape[0], ], -9999, dtype="int16")
        for k in range(len(model_lst)):
            # print(arr_x.shape)
            idx = (np.isin(lc0, lc_cat[k])) & (arr_x[:, -2]>-99) & (arr_x[:, -1]>=0)
            x0 = arr_x[idx, :]
            # x0 = x0[:, [3,4,5,6,7,8,12,13,14,15,16,17,18]]
            x0 = x0[:, [3,4,5,6,7,8,12,13,14,15,16,17]]
            if x0.shape[0] > 0:
                # pred0[idx] = model_lst[k].predict(x0).ravel().astype('int16') * 10
                pred0[idx] = model_lst[k].meta_model_predict_biascorr(x0).ravel().astype('int16') * 10
                pred0[idx][pred0[idx]<0] = 0
        pred_arr = pred0.reshape([1, arr_lc.shape[1], arr_lc.shape[2]])

        z1 = ('band', np.arange(1, 2))
        da2 = xr.DataArray(data=pred_arr, coords=(z1, y1, x1), dims=('band', 'y', 'x'))
        da2 = da2.rio.set_crs(crs)
        da2 = da2.rio.set_nodata(-9999)
        da2.rio.to_raster(out_file1, compress='DEFLATE', predictor=2)


chunk_size = 5000
lc_file = "../../../lc/cgls_discrete_2015_250m_output_combined.tif"
vcf_file = "../../../lc/cgls_vcf_2015_250m_output.tif"
rh_file = "../../../../output/cnn50m_africa_power_alos19new_n5/gedi006_2019_prediction_rhsx10_mosaic.tif"
out_dir = "../../../../output/cnn50m_africa_power_alos19new_n5/gedi006_2019_prediction_agb_v3"
os.makedirs(out_dir, exist_ok=True)
out_prefix = f"{out_dir}/gedi006_2019_agb_v3_tile"

da_mask = rioxarray.open_rasterio(vcf_file, lock=False)
ij_lst = [(i, j) for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))
          for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))]
print(ij_lst)

Parallel(n_jobs=4, prefer="threads")(
    delayed(agb_prediction)(
        ij,
        chunk_size,
        rh_file,
        vcf_file,
        lc_file,
        model_lst,
        out_name=out_prefix
    ) for ij in tqdm(ij_lst))

out_file = f"{out_dir}/gedi006_2019_prediction_agb_v3_mosaic.vrt"
flist = f'{out_prefix}*.tif'
in_file = glob.glob(flist)
gedi_functions.build_vrt_mosaic(in_file, out_file)

cog_file = f"{out_dir}/gedi006_2019_prediction_agb_v3_mosaic.tif"
cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
       f"-co PREDICTOR=2 -co NUM_THREADS=ALL_CPUS -ot Int16 -a_srs EPSG:4326"
os.system(cmmd)



#%% set up training mask
def mask_fun2(da_lst):
    da0 = da_lst[0]
    for i in range(1, len(da_lst)):
        da_lst[i]['y'] = da0.y.values
        da_lst[i]['x'] = da0.x.values
    da1s = da_lst[1][0,:,:]
    da2s = da_lst[2].sum(dim='band')
    da3s = da_lst[3].sum(dim='band')
    da2 = da_lst[0].where((da1s>0) & (da2s<0.01) & (da3s<1), -9999)
    return da2


def raster_opts(file_lst, exec_fun, n_block, out_prefix, n_jobs=12):
    da0 = rioxarray.open_rasterio(file_lst[0], chunks=(-1, 3000, 3000))
    y_lst = np.linspace(0, da0.shape[1], n_block).astype(int)
    x_lst = np.linspace(0, da0.shape[2], n_block).astype(int)
    dim_y_lst = [(y_lst[i], y_lst[i+1]) for i in range(len(y_lst) - 1)]
    dim_x_lst = [(x_lst[i], x_lst[i+1]) for i in range(len(x_lst) - 1)]
    dim_y_arr = [dim_y_lst[i] for i in range(len(dim_y_lst)) for j in range(len(dim_x_lst))]
    dim_x_arr = [dim_x_lst[j] for i in range(len(dim_y_lst)) for j in range(len(dim_x_lst))]
    out_lst = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(gedi_functions.block_process)(
            dim_y_arr[i_dim],
            dim_x_arr[i_dim],
            file_lst,
            exec_fun,
            out_name=out_prefix
        ) for i_dim in tqdm(range(len(dim_x_arr))))
    out_file = f"{out_prefix}.vrt"
    gedi_functions.build_vrt_mosaic(out_lst, out_file)
    return out_file

os.chdir('F:\Projects\\a1902alostexture\output')
out_prefix = "cnn50m_africa_power_alos19new_n5/gedi006_2019_prediction_agb_v3_mask"
raster_opts([
    "cnn50m_africa_power_alos19new_n5/gedi006_2019_prediction_agb_v3_mosaic.tif",
    "../input/lc/cgls_discrete_2015_250m_output_combined.tif",
    "../input/gfc_lossyear/gfcloss_sum_2010_15_19_mchsize.tif",
    "../input/gfc_lossyear/mcd64a1_annual_2010_15_19_mchsize.tif",

], mask_fun2, 4, out_prefix, n_jobs=4)

cog_file = f"{out_prefix}.tif"
cmmd = f"gdal_translate {out_prefix}.vrt {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
       f"-co PREDICTOR=2 -co NUM_THREADS=ALL_CPUS -ot Int16 -a_srs EPSG:4326"
os.system(cmmd)
