# import modules
import os
import pickle
import sys
import time
import glob
import xarray as xr
from tqdm import tqdm
import matplotlib.pyplot as plt
import missingno as msno
import dask.dataframe as dd
import numpy as np
import pandas as pd
import tensorflow as tf
import rioxarray
import urllib3
from joblib import Parallel, delayed
from sklearn.model_selection import (
    train_test_split,
)
from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
)
sys.path.append('/access-jpl-xu-sagemaker-01/codes/a2105_global100')
from a2105_global100.gedi_functions import field_lidar_overlap
from a2105_global100.ml_functions import (
    CategoryEstimator,
    regression_tfrecord_from_df,
    load_tf,
    data_catest_prediction,
    data_train_lgbbc,
    StackRegressor,
    density_scatter_plot,
    residual_box_plot,
    residual2_box_plot,
)
from statsmodels.formula.api import ols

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


#%% check validation data
start = time.time()
os.chdir("F:\Projects\\a1902alostexture\global")

path_tif = f"output/global_006_agblc_model_prediction_mosaic_cog.tif"
# fname = f"csvs/source/agb_all_20210801_lcincmangrove_nochange.csv"
fname = f"csvs/source/agb_all_20210801_lcincmangrove.csv"
pix_size = 0.0009  # ~100m resolution
offsets = 0.0000 + pix_size * np.array([0.01])
width = np.array([1])
res = [100]
bands = list(range(9))

df = pd.read_csv(fname, index_col=0)

da0 = rioxarray.open_rasterio(path_tif, chunks=(1, 3000, 3000))
# x_pts = xr.DataArray(df.X10.values, dims='sample')
# y_pts = xr.DataArray(df.X9.values, dims='sample')
x_pts = xr.DataArray(df.lon.values, dims='sample')
y_pts = xr.DataArray(df.lat.values, dims='sample')
X = da0.sel(y=y_pts, x=x_pts, method="nearest").compute()
X = X.transpose().astype(float) * 0.1
y = df[['agb']].values
print(X.shape)
df['agb_pred'] = X.values.ravel()
df['agb_diff'] = X.values.ravel() - df['agb'].values
df.to_csv("csvs/source/agb_all_20210801_lcincmangrove_pred.csv")

# k = 22
# thres = df.agb[df.X8 == k].quantile(0.99)
# df1 = df.loc[(df.agb <= thres) & (df.X8 == k), :]
# df1.to_csv('csvs/source/agb_all_20210801_lcincmangrove_pred_africa.csv')

# r2, rmse = density_scatter_plot(
#     df1.agb.values.ravel(),
#     df1.agb_pred.values.ravel(),
#     file_name=f"output/global_006_agblc_lgbbc_xyscatter.png",
# )
print(1)


#%% check input

os.chdir('F:\Projects\\a1902alostexture\global\csvs\source')

flst = glob.glob(f"agb/field/*.csv")
df_lst = []
for file in flst:
    print(file)
    df0 = pd.read_csv(file)
    df1 = df0[['lat','lon','agb']]
    if df1.shape[1] > 3:
        df1['weight'] = df1.iloc[:, 3]
    else:
        df1['weight'] = 1
    df_lst.append(df1)

df0 = pd.concat(df_lst, ignore_index=True)
df0.to_csv("agb/agb_field_210831.csv")


flst = glob.glob(f"agb/als/*.csv")
df_lst = []
for file in flst:
    print(file)
    df0 = pd.read_csv(file)
    df1 = df0[['lat','lon','agb']]
    if df1.shape[1] > 3:
        df1['weight'] = df1.iloc[:, 3]
    else:
        df1['weight'] = 1
    df_lst.append(df1)

df0 = pd.concat(df_lst, ignore_index=True)
df0.to_csv("agb/agb_als_210808.csv")


flst = glob.glob(f"agb/glas/*.csv")
df_lst = []
for file in flst:
    print(file)
    df0 = pd.read_csv(file)
    df1 = df0[['lat','lon','agb']]
    if df1.shape[1] > 3:
        df1['weight'] = df1.iloc[:, 3]
    else:
        df1['weight'] = 1
    df_lst.append(df1)

df0 = pd.concat(df_lst, ignore_index=True)
df0.to_csv("agb/agb_glas_210808.csv")



#%% glas data processing


os.chdir('F:\Projects\\a1902alostexture\global\csvs\source\\agb')

df0 = pd.read_csv('D:\data00\\a03qscat\data\\atm_data\\global_lefsky_agb_v9.csv')
df1 = df0[['d_lat','d_lon','agb_v9','comb_hmax','comb_hlorey']]
df2 = df1.rename({'d_lat': 'lat', 'd_lon': 'lon', 'agb_v9': 'agb'}, axis=1)

df1a = pd.read_csv('agb_als_210808.csv', index_col=0)
df1f = pd.read_csv('agb_field_210808.csv', index_col=0)
df1fv = df1f.dropna()
df3a = field_lidar_overlap(df2, df1a[['lat','lon','agb']].values, yx_col1=['lat', 'lon'],
                              max_distance=0.0009*1., p=np.inf, thres=1,
                              metrics=['mean',], keep_shape2=False)
df3f = field_lidar_overlap(df2, df1fv[['lat','lon','agb']].values, yx_col1=['lat', 'lon'],
                              max_distance=0.0009*1., p=np.inf, thres=1,
                              metrics=['mean',], keep_shape2=False)
df3f = df3f[df3f.target_0 >= 0]

gain_loss = f"F:\Projects\\a1902alostexture\global\\x_layers/gfc_lossgain.vrt"
da_mask = rioxarray.open_rasterio(gain_loss, lock=False, chunks=(-1, 3000, 3000))
y0 = xr.DataArray(df3a.loc[:, 'y'].values, dims="points")
x0 = xr.DataArray(df3a.loc[:, 'x'].values, dims="points")
da = da_mask.sel(x=x0, y=y0, method="nearest", tolerance=0.0015)
da_sum = da.sum(dim="band").compute().values
df3a_nc = df3a.loc[da_sum==0, :]
df3a_nc = df3a_nc.rename({'target_0': 'agb_als'}, axis=1).drop(['lon_mean','lat_mean'], axis=1)

y0 = xr.DataArray(df3f.loc[:, 'y'].values, dims="points")
x0 = xr.DataArray(df3f.loc[:, 'x'].values, dims="points")
da = da_mask.sel(x=x0, y=y0, method="nearest", tolerance=0.0015)
da_sum = da.sum(dim="band").compute().values
df3f_nc = df3f.loc[da_sum==0, :]
df3f_nc = df3f_nc.rename({'target_0': 'agb_als'}, axis=1).drop(['lon_mean','lat_mean'], axis=1)

da_mask = rioxarray.open_rasterio("F:\Projects\\a1902alostexture\global\\x_layers/cgls_with_mangrove.vrt", lock=False, chunks=(-1, 3000, 3000))
y0 = xr.DataArray(df3f_nc.loc[:, 'y'].values, dims="points")
x0 = xr.DataArray(df3f_nc.loc[:, 'x'].values, dims="points")
da = da_mask.sel(x=x0, y=y0, method="nearest", tolerance=0.0015).compute().values
df3f_nc['lc'] = da.ravel()
da_mask = rioxarray.open_rasterio("F:\Projects\\a1902alostexture\global\\x_layers/cgls_with_mangrove.vrt", lock=False, chunks=(-1, 3000, 3000))
y0 = xr.DataArray(df3a_nc.loc[:, 'y'].values, dims="points")
x0 = xr.DataArray(df3a_nc.loc[:, 'x'].values, dims="points")
da = da_mask.sel(x=x0, y=y0, method="nearest", tolerance=0.0015).compute().values
df3a_nc['lc'] = da.ravel()

df3f_nc.to_csv("F:\Projects\\a1902alostexture\global\csvs\source\\agb\glas/global_agb_glas_field_overlap.csv")
df3a_nc.to_csv("F:\Projects\\a1902alostexture\global\csvs\source\\agb\glas/global_agb_glas_als_overlap.csv")
df3a_nc_amazon = df3a_nc[df3a_nc.lc==2]
df3a_nc_amazon.to_csv("F:\Projects\\a1902alostexture\global\csvs\source\\agb\glas/global_agb_glas_als_overlap_Amazon.csv")
df3a_nc_africa = df3a_nc[(df3a_nc.lc==22) & (df3a_nc.x < 60)]
df3a_nc_africa.to_csv("F:\Projects\\a1902alostexture\global\csvs\source\\agb\glas/global_agb_glas_als_overlap_Africa.csv")
df3a_nc_asia = df3a_nc[(df3a_nc.lc==22) & (df3a_nc.x > 60)]
df3a_nc_asia.to_csv("F:\Projects\\a1902alostexture\global\csvs\source\\agb\glas/global_agb_glas_als_overlap_Asia.csv")

df3f_nc_amazon = df3f_nc[df3f_nc.lc==2]
df3f_nc_amazon.to_csv("F:\Projects\\a1902alostexture\global\csvs\source\\agb\glas/global_agb_glas_field_overlap_Amazon.csv")
df3f_nc_africa = df3f_nc[(df3f_nc.lc==22) & (df3f_nc.x < 60)]
df3f_nc_africa.to_csv("F:\Projects\\a1902alostexture\global\csvs\source\\agb\glas/global_agb_glas_field_overlap_Africa.csv")
df3f_nc_asia = df3f_nc[(df3f_nc.lc==22) & (df3f_nc.x > 60)]
df3f_nc_asia.to_csv("F:\Projects\\a1902alostexture\global\csvs\source\\agb\glas/global_agb_glas_field_overlap_Asia.csv")




os.chdir('F:\Projects\\a1902alostexture\global\csvs\source\\agb')
df0 = pd.read_csv('D:\data00\\a03qscat\data\\atm_data\\global_lefsky_agb_v9.csv')
df1 = df0[['d_lat','d_lon','agb_v9','comb_hmax','comb_hlorey']]
df2 = df1.rename({'d_lat': 'lat', 'd_lon': 'lon', 'agb_v9': 'agb'}, axis=1)
del df0
del df1
da_mask = rioxarray.open_rasterio("F:\Projects\\a1902alostexture\global\\x_layers/cgls_with_mangrove.vrt", lock=False, chunks=(-1, 3000, 3000))
y0 = xr.DataArray(df2.loc[:, 'lat'].values, dims="points")
x0 = xr.DataArray(df2.loc[:, 'lon'].values, dims="points")
i_lst = np.linspace(0, x0.shape[0], 50, dtype=int)
da_lst = []
for i in range(len(i_lst)-1):
    da0 = da_mask.sel(x=x0[i_lst[i]:i_lst[i+1]], y=y0[i_lst[i]:i_lst[i+1]], method="nearest", tolerance=0.0015).compute().values
    da_lst.append(da0)
da = np.concatenate(da_lst, axis=1)
df2['lc'] = da.ravel()


df2['wd'] = 0.6
df2b = df2.loc[df2.lat<29.995, :]
da_mask = rioxarray.open_rasterio("F:\Projects\\a1902alostexture\global\\x_layers/wd0811radar-noE_pred_mean.tif", lock=False, chunks=(-1, 3000, 3000))
y0 = xr.DataArray(df2b.loc[:, 'lat'].values, dims="points")
x0 = xr.DataArray(df2b.loc[:, 'lon'].values, dims="points")
i_lst = np.linspace(0, x0.shape[0], 50, dtype=int)
da_lst = []
for i in range(len(i_lst)-1):
    da0 = da_mask.sel(x=x0[i_lst[i]:i_lst[i+1]], y=y0[i_lst[i]:i_lst[i+1]],
                      method="nearest", tolerance=0.015).compute().values
    da_lst.append(da0)
da = np.concatenate(da_lst, axis=1)
df2b['wd'] = da.ravel()
df2.loc[df2.lat<29.995, 'wd'] = df2b['wd'].values


# change AGB for rainforests
h1 = df2.loc[df2.lc==2, 'comb_hlorey']
agb1 = df2.loc[df2.lc==2, 'agb']
agb1[h1<=15] = agb1[h1<=15] * 1.06
agb1[h1>15] = agb1[h1>15] * 1.27
df2.loc[df2.lc==2, 'agb'] = agb1

h1 = df2.loc[(df2.lc==22) & (df2.lon<60), 'comb_hlorey']
agb2 = df2.loc[(df2.lc==22) & (df2.lon<60), 'agb']
agb2[h1<=15] = 8.9225 * h1[h1<=15]**1.168
agb2[h1>15] = 2.108 * h1[h1>15]**1.671
df2.loc[(df2.lc==22) & (df2.lon<60), 'agb'] = agb2

# change AGB for WD corrections
agb3 = df2.loc[(df2.lc==2) | (df2.lc==4) | (df2.lc==22) | (df2.lc==24), 'agb']
wd = df2.loc[(df2.lc==2) | (df2.lc==4) | (df2.lc==22) | (df2.lc==24), 'wd']
agb3[wd>0.6] = agb3[wd>0.6] * wd / 0.6
df2.loc[(df2.lc==2) | (df2.lc==4) | (df2.lc==22) | (df2.lc==24), 'agb'] = agb3

df2['weight'] = 1
df3 = df2[['lat','lon','agb','weight','lc','comb_hlorey']]
df3.to_csv('agb_glas_corrected_210813.csv')


df_field = pd.read_csv('agb_field_210811.csv', index_col=0)
df_als = pd.read_csv('agb_als_210811.csv', index_col=0)
df_mang2 = pd.read_csv('../agb_all_mogrove10pct.csv')
df_mang2['weight'] = 1.1
df_all2 = pd.concat([df_field, df_als, df3[['lat','lon','agb','weight']], df_mang2], ignore_index=True)
df_all2.to_csv("../agb_all_20210813_corrected.csv")



files = glob.glob('field/*.csv')
df_lst = []
for file in files:
    df0 = pd.read_csv(file)
    df0 = df0[['lat','lon','agb']]
    df_lst.append(df0)
df1 = pd.concat(df_lst, ignore_index=True)
df1.to_csv('agb_field_210811.csv')

files = glob.glob('als/*.csv')
df_lst = []
for file in files:
    df0 = pd.read_csv(file)
    df0 = df0[['lat','lon','agb']]
    df_lst.append(df0)
df1 = pd.concat(df_lst, ignore_index=True)
df1.to_csv('agb_als_210811.csv')


#%% combine data after correction of other forests (08312021)

os.chdir('F:\Projects\\a1902alostexture\global\csvs\source\\agb')

df1a = pd.read_csv('agb_als_210811.csv', index_col=0)[['lat','lon','agb']]
df1f = pd.read_csv('agb_field_210831.csv', index_col=0)[['lat','lon','agb']]
df1g = pd.read_csv('agb_glas_corrected_210831_allforests.csv', index_col=0)[['lat','lon','agb']]
df1g['weight'] = 1
df1a['weight'] = 2
df1f['weight'] = 3
df_all = pd.concat([df1f, df1a, df1g], ignore_index=True)

df_all.to_csv('../agb_all_20210831_corrected.csv')

df_mangrove = pd.read_csv('../agb_all_mogrove10pct.csv')
df_mangrove['weight'] = 2.2
df_all_mangrove = pd.concat([df_all, df_mangrove], ignore_index=True)
df_all_mangrove.to_csv('../agb_all_20210831_corrected_mangrove10pct.csv')


#%% correct glas data for woodlands (10062021)

os.chdir('F:\Projects\\a1902alostexture\global\csvs\source\\agb')

df1g = pd.read_csv('agb_glas_corrected_210831_allforests.csv', index_col=0)
da_mask = rioxarray.open_rasterio("F:\Projects\\a1902alostexture\global\\x_layers/cgls_vcf_2015.vrt", lock=False, chunks=(-1, 3000, 3000))
y0 = xr.DataArray(df1g.loc[:, 'lat'].values, dims="points")
x0 = xr.DataArray(df1g.loc[:, 'lon'].values, dims="points")
i_lst = np.linspace(0, x0.shape[0], 50, dtype=int)
da_lst = []
for i in range(len(i_lst)-1):
    da0 = da_mask.sel(x=x0[i_lst[i]:i_lst[i+1]], y=y0[i_lst[i]:i_lst[i+1]], method="nearest", tolerance=0.0015).compute().values
    da_lst.append(da0)
da = np.concatenate(da_lst, axis=1)
df1g['vcf'] = da.ravel()

df1a = pd.read_csv('agb_als_210811.csv', index_col=0)[['lat','lon','agb']]
df1f = pd.read_csv('agb_field_210831.csv', index_col=0)[['lat','lon','agb']]
df1fv = df1f.dropna()
df3a = field_lidar_overlap(df1g, df1a[['lat','lon','agb']].values, yx_col1=['lat', 'lon'],
                              max_distance=0.0009*1., p=np.inf, thres=1,
                              metrics=['mean',], keep_shape2=False)
df3f = field_lidar_overlap(df1g, df1fv[['lat','lon','agb']].values, yx_col1=['lat', 'lon'],
                              max_distance=0.0009*1., p=np.inf, thres=1,
                              metrics=['mean',], keep_shape2=False)
df3f = df3f[df3f.target_0 >= 0]

df3a4 = df3a[df3a.lc_mean==4]
df3a6 = df3a[df3a.lc_mean==6]
df3a10 = df3a[df3a.lc_mean==10]
df3a24 = df3a[df3a.lc_mean==24]
# density_scatter_plot(df3a4.target_0.values, df3a4.agb_mean.values)
# density_scatter_plot(df3a6.target_0.values, df3a6.agb_mean.values)
# density_scatter_plot(df3a10.target_0.values, df3a10.agb_mean.values)
# density_scatter_plot(df3a24.target_0.values, df3a24.agb_mean.values)

df3a44 = pd.concat([df3a4, df3a24], axis=0, ignore_index=True)
df3a44['FcH'] = df3a44.vcf_mean * df3a44.comb_hlorey_mean
allometry2 = ols("target_0 ~ FcH", data=df3a44).fit()
allometry2.summary()
density_scatter_plot(df3a44.target_0.values, df3a44.agb_mean.values)


df1g['agb'][(df1g.lc==4) | (df1g.lc==24)] = \
    0.13 * (df1g.comb_hlorey[(df1g.lc==4) | (df1g.lc==24)] * df1g.vcf[(df1g.lc==4) | (df1g.lc==24)]) + 11.14
df1g.to_csv('agb_glas_corrected_211006_allforests.csv')



df1a = pd.read_csv('agb_als_210811.csv', index_col=0)[['lat','lon','agb']]
df1f = pd.read_csv('agb_field_210831.csv', index_col=0)[['lat','lon','agb']]
df1g = pd.read_csv('agb_glas_corrected_211006_allforests.csv', index_col=0)[['lat','lon','agb']]
df1g['weight'] = 1
df1a['weight'] = 2
df1f['weight'] = 3
df_all = pd.concat([df1f, df1a, df1g], ignore_index=True)

df_all.to_csv('../agb_all_20211006_corrected.csv')

df_mangrove = pd.read_csv('../agb_all_mogrove10pct.csv')
df_mangrove['weight'] = 2.2
df_all_mangrove = pd.concat([df_all, df_mangrove], ignore_index=True)
df_all_mangrove.to_csv('../agb_all_20211006_corrected_mangrove10pct.csv')

