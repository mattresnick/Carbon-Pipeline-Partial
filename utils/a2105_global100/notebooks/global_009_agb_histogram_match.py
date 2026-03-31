# 008 lgb train global 100m (change detection)
import glob
import os
import pickle
import sys
import time

import dask.dataframe as dd
import learn2map.raster_tools as rt
import numpy as np
import pandas as pd
import rioxarray
import tensorflow as tf
import urllib3
import xarray as xr
from joblib import Parallel, delayed
from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
)
from sklearn.model_selection import (
    GridSearchCV,
    cross_val_score,
    cross_val_predict,
    train_test_split,
)
from tqdm import tqdm

sys.path.append('/access-jpl-xu-sagemaker-01/codes/a2105_global100')
from a2105_global100.ml_functions import (
    regression_tfrecord_from_df,
    get_layers,
    write_tfdata_change, write_tfdata_nochange,
    load_tf,
    load_tf_xxy,
    data_hist_match,
    data_train_lgbbc,
    StackRegressor,
    density_scatter_plot,
    residual_box_plot,
    residual2_box_plot,
)
from a2105_global100 import gedi_functions

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE


def mask_fun2(da_lst):
    da0 = da_lst[0]
    # da2 = (da0[0:1,:,:] + da0[1:2,:,:].values) / 2
    da2 = da0.mean('band').expand_dims('band', axis=0).astype('int16')
    da2 = da2.where((da2>0) | (da2==-9999), 0)
    print(da2[:,:5,:5])
    print(da2.shape)
    return da2


def raster_opts(file_lst, exec_fun, n_block, out_prefix, n_jobs=4):
    da0 = rioxarray.open_rasterio(file_lst[0], chunks=(-1, 3000, 3000))
    y_lst = np.linspace(0, da0.shape[1], n_block).astype(int)
    x_lst = np.linspace(0, da0.shape[2], n_block).astype(int)
    dim_y_lst = [(y_lst[i], y_lst[i+1]) for i in range(len(y_lst) - 1)]
    dim_x_lst = [(x_lst[i], x_lst[i+1]) for i in range(len(x_lst) - 1)]
    dim_y_arr = [dim_y_lst[i] for i in range(len(dim_y_lst)) for j in range(len(dim_x_lst))]
    dim_x_arr = [dim_x_lst[j] for i in range(len(dim_y_lst)) for j in range(len(dim_x_lst))]

    # dim_y_arr = dim_y_arr[344:347]
    # dim_x_arr = dim_x_arr[344:347]
    # print(dim_y_arr)
    # print(dim_x_arr)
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


def raster_opts_agg(file_lst, exec_fun, n_block, n_jobs=4):
    da0 = rioxarray.open_rasterio(file_lst[0], chunks=(-1, 3000, 3000))
    y_lst = np.linspace(0, da0.shape[1], n_block).astype(int)
    x_lst = np.linspace(0, da0.shape[2], n_block).astype(int)
    dim_y_lst = [(y_lst[i], y_lst[i+1]) for i in range(len(y_lst) - 1)]
    dim_x_lst = [(x_lst[i], x_lst[i+1]) for i in range(len(x_lst) - 1)]
    dim_y_arr = [dim_y_lst[i] for i in range(len(dim_y_lst)) for j in range(len(dim_x_lst))]
    dim_x_arr = [dim_x_lst[j] for i in range(len(dim_y_lst)) for j in range(len(dim_x_lst))]
    out_lst = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(gedi_functions.block_process_agg)(
            dim_y_arr[i_dim],
            dim_x_arr[i_dim],
            file_lst,
            exec_fun,
        ) for i_dim in tqdm(range(len(dim_x_arr))))
    return out_lst



#%% histogram matching

start = time.time()
os.chdir("F:\Projects\\a1902alostexture\\global")
# in_file = 'global_006c/global_006c_agblc_model_prediction_2015_mosaic.tif'
in_file = 'global_006d/global_006d_agblc_model_prediction_2015_mosaic.vrt'
lc_file = 'x_layers/cgls_with_mangrove.vrt'
ref_file = "csvs/source/agb_all_20210831_corrected_mangrove10pct.csv"
output_dir = 'global_006c/hist_match'
os.makedirs(output_dir, exist_ok=True)

pix_size = 0.0009  # ~100m resolution
offsets = 0.0000 + pix_size * np.array([0.01])
width = np.array([1])
res = [100]
bands1 = [0, 1, 2, 3, 4, 5, 6, 7]
bands2 = [0, 1, 2, 3, 4, 5]

# i_lst = [85, 50, 35, 20, 5, -15, -35, -60]
# j_lst = [-177, -130, -115, -100, -85, -70, -50, -30, -10, 5, 30, 55, 90, 110, 130, 155, 180]
# ij_lst = [(i_lst[i], j_lst[j], i_lst[i+1], j_lst[j+1]) for j in range(len(j_lst)-1) for i in range(len(i_lst)-1)]
# ij_lst = [(84, -84, 43.5, -50), ]
# ij_lst = [(84, 120, 54.7, 158), ]
ij_lst = [(50, 110, 35, 130), ]
print(ij_lst)

df0 = pd.read_csv(ref_file)
out_prefix = f"{output_dir}/histogram_matching"

data_hist_match(
    ij_lst[0],
    df0,
    in_file,
    lc_file,
    buffer=5,
    out_name=out_prefix,
)

# Parallel(n_jobs=-1, prefer="threads")(
# Parallel(n_jobs=1, )(
#     delayed(data_hist_match)(
#         ij,
#         df0,
#         in_file,
#         lc_file,
#         buffer=0,
#         out_name=out_prefix,
#     ) for ij in tqdm(ij_lst, desc='Main'))


out_file = f"global_006c/global_006c_agblc_hist_match_prediction_2015_mosaic.vrt"
# flist = f'{out_prefix}*.tif'
# in_files = glob.glob(flist)
# gedi_functions.build_vrt_mosaic(in_files, out_file)


cog_file = out_file.replace(".vrt", "_cog.tif")
cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
                   f"-co PREDICTOR=2 -co NUM_THREADS=16"
os.system(cmmd)


# region_names = ['NAmerica','SAmerica','Africa','Europe','Asia','Oceania']
# bounds = [
#     '-180 86 -30 13',
#     '-180 13 -30 -60',
#     '-30 38 60 -60',
#     '-30 86 60 10',
#     '60 86 180 5',
#     '60 5 180 -60',
# ]
#
# def clip_regions(i):
#     reg_file = cog_file.replace(".tif", f"_{region_names[i]}.tif")
#     cmmd = f"gdal_translate {cog_file} {reg_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
#            f"-co PREDICTOR=2 -co NUM_THREADS=16 -projwin {bounds[i]}"
#     os.system(cmmd)
#
# Parallel(n_jobs=-1, )(
#     delayed(clip_regions)(
#         i
#     ) for i in tqdm(range(len(region_names)), desc='Main'))
#
# cmmd = f"aws s3 sync output/ s3://access-jpl-xu-sagemaker-01/global_100m/global_008_change_agb1520/"
# os.system(cmmd)


print(1)




#%% averaging
os.chdir("F:\Projects\\a1902alostexture\\global")

# cog_file = "global_006c/global_006c_agblc_hist_match_prediction_2015_mosaic.tif"
cog_file = "global_006c/global_006c_agblc_hist_match_prediction_2015_mosaic.vrt"
cog_file2 = "global_006c/global_006c_agblc_model_prediction_2015_mosaic.vrt"
vrt_file = "global_006c/global_006c_agblc_hist_match_prediction_2015_mean.vrt"
in_fname = 'merge_list.txt'
with open(in_fname, 'w') as f:
    f.writelines("%s\n" % i for i in [cog_file, cog_file2])
rt.build_stack_vrt(in_fname, vrt_file)

raster_opts([vrt_file], mask_fun2, 40, "global_006c/global_006c_agblc_mean_prediction_2015", n_jobs=4)


out_file = "global_006c/global_006c_agblc_mean_prediction_2015.tif"
cog_file = out_file.replace(".tif", "_cog.tif")
# cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
#        f"-co PREDICTOR=2 -co NUM_THREADS=6"
# os.system(cmmd)


in_files = [cog_file,
            'global_006c/global_006c_agblc_mean_prediction_2015/tile_33042_351288.tif',
            'global_006c/global_006c_agblc_mean_prediction_2015/tile_33042_361933.tif',
            'global_006c/global_006c_agblc_mean_prediction_2015/tile_33042_372578.tif',
            ]
out_file = 'global_006c/global_006c_agblc_mean_prediction_2015_fixed.vrt'
gedi_functions.build_vrt_mosaic(in_files, out_file)



in_files = [cog_file,
            'global_006c/global_006c_agblc_mean_prediction_2015/tile_33042_351288.tif',
            'global_006c/global_006c_agblc_mean_prediction_2015/tile_33042_361933.tif',
            'global_006c/global_006c_agblc_mean_prediction_2015/tile_33042_372578.tif',
            'global_006c/global_006d_agblc_mean_2015_25_168_int.tif',
            ]
out_file = 'global_006c/global_006c_agblc_mean_prediction_2015_fixed_nk.vrt'
gedi_functions.build_vrt_mosaic(in_files, out_file)

cog_file = f"{out_file[:-4]}.tif"
cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
       f"-co PREDICTOR=2 -co NUM_THREADS=6 -ot Int16"
os.system(cmmd)


#%% check scatter plots
os.chdir("F:\Projects\\a1902alostexture\\global")

cog_file = "global_006c_agblc_hist_match_prediction_2015_mosaic.tif"
cog_file2 = "global_006c/global_006c_agblc_model_prediction_2015_mosaic.tif"
lc_file = 'x_layers/cgls_with_mangrove.vrt'
ref_file = "csvs/source/agb_all_20210831_corrected_mangrove10pct.csv"

df0 = pd.read_csv(ref_file, index_col=0)
df0.loc[:, 'agb'] = (df0.agb.values * 10).astype(int)
df1 = df0[
    (df0.lat < 80) &
    (df0.lat > -57) &
    (df0.lon > -176) &
    (df0.lon < 180) &
    (df0.agb < 6000)
]

da_lc = rioxarray.open_rasterio(lc_file, chunks=(1, 2000,2000))
da1_lc = da_lc.sel(
    x=xr.DataArray(df1.lon.values, dims="z"),
    y=xr.DataArray(df1.lat.values, dims="z"),
    method="nearest",
    tolerance=0.003
).values

da_agb = rioxarray.open_rasterio(cog_file, chunks=(1, 2000,2000))
da1_agb = da_agb.sel(
    x=xr.DataArray(df1.lon.values, dims="z"),
    y=xr.DataArray(df1.lat.values, dims="z"),
    method="nearest",
    tolerance=0.003
).values

da_agb2 = rioxarray.open_rasterio(cog_file2, chunks=(1, 2000,2000))
da1_agb2 = da_agb2.sel(
    x=xr.DataArray(df1.lon.values, dims="z"),
    y=xr.DataArray(df1.lat.values, dims="z"),
    method="nearest",
    tolerance=0.003
).values

df1['map_agb'] = da1_agb.ravel()
df1['map_agb_original'] = da1_agb2.ravel()
df1['lc'] = da1_lc.ravel()

df1.to_csv('csvs/global_006c_agblc_hist_match_training_data_df.csv')


out_prefix = "global_006c/hist_match/global_006c_agblc_hist_match"
lc0 = np.unique(da1_lc.ravel())
for ilc in lc0[1:-1]:
    idx = df1['lc']==ilc
    y0_all = df1['agb'][idx].values /10
    y_pred_all = df1['map_agb'][idx].values /10

    if y0_all.shape[0] > 50000:
        test_size = 5000
    else:
        test_size = 0.1
    _, y0, _, y_pred = train_test_split(
        y0_all, y_pred_all, test_size=test_size, random_state=777
    )
    r2, rmse = density_scatter_plot(
        y0[~np.isnan(y0)],
        y_pred[~np.isnan(y0)],
        file_name=f"{out_prefix}_all_scatter_lc{ilc}.png",
    )
    residual_box_plot(
        y0[~np.isnan(y0)],
        y_pred[~np.isnan(y0)],
        outname=f"{out_prefix}_all_resid_lc{ilc}.png",
        floating=False,
    )
    residual2_box_plot(
        y0[~np.isnan(y0)],
        y_pred[~np.isnan(y0)],
        outname=f"{out_prefix}_all_resid2_lc{ilc}.png",
        floating=False,
    )

y0_all = df1['agb'][(df1['lc']>0) & (df1['lc']<110)].values /10
y_pred_all = df1['map_agb'][(df1['lc']>0) & (df1['lc']<110)].values /10
if y0_all.shape[0] > 50000:
    test_size = 5000
else:
    test_size = 0.1
_, y0, _, y_pred = train_test_split(
    y0_all, y_pred_all, test_size=test_size, random_state=777
)
r2, rmse = density_scatter_plot(
    y0[~np.isnan(y0)],
    y_pred[~np.isnan(y0)],
    file_name=f"{out_prefix}_all_scatter_all.png",
)
residual_box_plot(
    y0[~np.isnan(y0)],
    y_pred[~np.isnan(y0)],
    outname=f"{out_prefix}_all_resid_all.png",
    floating=False,
)
residual2_box_plot(
    y0[~np.isnan(y0)],
    y_pred[~np.isnan(y0)],
    outname=f"{out_prefix}_all_resid2_all.png",
    floating=False,
)



out_prefix = "global_006c/global_006c_agblc_mean"
a_lst = []
b_lst = []
c_lst = []
lc0 = [1,2,3,4,5,21,22,23,24,25]
for ilc in lc0:
    idx = (df1['lc']==ilc) & (df1['agb']>0)
    y0 = df1['agb'][idx].values /10
    y1 = df1['map_agb'][idx].values /10
    y2 = df1['map_agb_original'][idx].values /10
    a_lst.append(y0.mean())
    b_lst.append(y1.mean())
    c_lst.append(y2.mean())
df2 = pd.DataFrame({'lc': lc0, 'measured': a_lst, 'map_agb': b_lst, 'old_agb': c_lst})
df2.to_csv(f"{out_prefix}_df.csv")

idx = (df1['agb'] > 0)
y0 = df1['agb'][idx].values / 10
y1 = df1['map_agb'][idx].values / 10
y2 = df1['map_agb_original'][idx].values / 10



#%% make new geotiff files

os.chdir('F:\Projects\\a1902alostexture\global\\x_layers\lc8_2020')
in_file = 'globe_guiana_l8sr_100m2017-2021.tif'
ref1 = 'globe_r4_l8sr_100m2019-2020-0000016384-0000131072.tif'
ref2 = 'globe_r4_l8sr_100m2019-2020-0000016384-0000114688.tif'

out_file = ref1.replace(".tif", "_new.tif")
rt.raster_clip(ref1, in_file, out_file, srcnodata='nan', dstnodata='nan', out_format='Float32')

out_file = ref2.replace(".tif", "_new.tif")
rt.raster_clip(ref2, in_file, out_file, srcnodata='nan', dstnodata='nan', out_format='Float32')




in_file = 'globe_wafrica_l8sr_100m2017-2021_sub.tif'
ref1 = 'globe_r5_l8sr_100m2019-2020-0000016384-0000032768.tif'
ref2 = 'globe_r5_l8sr_100m2019-2020-0000016384-0000049152.backup.tif'
ref3 = 'globe_r5_l8sr_100m2019-2020-0000032768-0000049152.tif'

out_file = ref1.replace(".tif", "_new.tif")
rt.raster_clip(ref1, in_file, out_file, srcnodata=0, dstnodata='nan', out_format='Float32')

out_file = ref2.replace(".tif", "_new.tif")
rt.raster_clip(ref2, in_file, out_file, srcnodata=0, dstnodata='nan', out_format='Float32')

out_file = ref3.replace(".tif", "_new.tif")
rt.raster_clip(ref3, in_file, out_file, srcnodata=0, dstnodata='nan', out_format='Float32')


flst = [
    ['globe_r4_l8sr_100m2019-2020-0000016384-0000131072.tif', 'globe_r4_l8sr_100m2019-2020-0000016384-0000131072_new.tif'],
    ['globe_r4_l8sr_100m2019-2020-0000016384-0000114688.tif', 'globe_r4_l8sr_100m2019-2020-0000016384-0000114688_new.tif'],
    ['globe_r5_l8sr_100m2019-2020-0000016384-0000032768.tif', 'globe_r5_l8sr_100m2019-2020-0000016384-0000032768_new.tif'],
    ['globe_r5_l8sr_100m2019-2020-0000016384-0000049152.backup.tif', 'globe_r5_l8sr_100m2019-2020-0000016384-0000049152.backup_new.tif'],
    ['globe_r5_l8sr_100m2019-2020-0000032768-0000049152.tif', 'globe_r5_l8sr_100m2019-2020-0000032768-0000049152_new.tif'],
]
for i in [1, 3, 4]:
# for i in range(1, len(flst)):
    print(i)
    out_file = flst[i][0].replace('.tif', '_comb.tif')
    cmmd = f"python C:/Users/xuliang/Anaconda3/envs/py38g/Scripts/gdal_merge.py -o {out_file} " \
           f"-co BIGTIFF=YES -co COMPRESS=DEFLATE -co PREDICTOR=2 {flst[i][0]} {flst[i][1]}"
    os.system(cmmd)



#%% get 2020 geotiff files
os.chdir("F:\Projects\\a1902alostexture\\global")


def hist_calc_zero(da_lst):
    da0 = da_lst[0]
    for i in range(1, len(da_lst)):
        da_lst[i]['y'] = da0.y.values
        da_lst[i]['x'] = da0.x.values

    da2 = da0 + da_lst[1].values
    da2 = xr.where((da2<0) & (da2>-5000), 1, 0).sum().values.astype('double')
    da3 = xr.where((da_lst[1]<0) & (da_lst[1]>-5000), 1, 0).sum().values.astype('double')
    print(da2 / da3)
    return np.array([da2, da3])


def hist_calc_neg(da_lst):
    da0 = da_lst[0]
    for i in range(1, len(da_lst)):
        da_lst[i]['y'] = da0.y.values
        da_lst[i]['x'] = da0.x.values

    da1a = xr.where((da_lst[1]<-90) & (da_lst[1]>-5000), 1, 0).sum().values.astype('double')
    da1b = xr.where((da_lst[1]<-95) & (da_lst[1]>-5000), 1, 0).sum().values.astype('double')
    da1c = xr.where((da_lst[1]<-100) & (da_lst[1]>-5000), 1, 0).sum().values.astype('double')
    da1d = xr.where((da_lst[1]<-105) & (da_lst[1]>-5000), 1, 0).sum().values.astype('double')
    da1e = xr.where((da_lst[1]<-110) & (da_lst[1]>-5000), 1, 0).sum().values.astype('double')
    da1f = xr.where((da_lst[1]<-115) & (da_lst[1]>-5000), 1, 0).sum().values.astype('double')
    da1g = xr.where((da_lst[1]<-120) & (da_lst[1]>-5000), 1, 0).sum().values.astype('double')
    da3 = xr.where((da_lst[1]<0) & (da_lst[1]>-5000), 1, 0).sum().values.astype('double')
    return np.array([da1a, da1b, da1c, da1d, da1e, da1f, da1g, da3])


def hist_calc_pos(da_lst):
    da0 = da_lst[0]
    for i in range(1, len(da_lst)):
        da_lst[i]['y'] = da0.y.values
        da_lst[i]['x'] = da0.x.values

    da1a = xr.where((da_lst[1]>90) & (da_lst[1]<5000), 1, 0).sum().values.astype('double')
    da1b = xr.where((da_lst[1]>95) & (da_lst[1]<5000), 1, 0).sum().values.astype('double')
    da1c = xr.where((da_lst[1]>100) & (da_lst[1]<5000), 1, 0).sum().values.astype('double')
    da1d = xr.where((da_lst[1]>105) & (da_lst[1]<5000), 1, 0).sum().values.astype('double')
    da1e = xr.where((da_lst[1]>110) & (da_lst[1]<5000), 1, 0).sum().values.astype('double')
    da1f = xr.where((da_lst[1]>115) & (da_lst[1]<5000), 1, 0).sum().values.astype('double')
    da1g = xr.where((da_lst[1]>120) & (da_lst[1]<5000), 1, 0).sum().values.astype('double')
    da3 = xr.where((da_lst[1]>0) & (da_lst[1]<5000), 1, 0).sum().values.astype('double')
    return np.array([da1a, da1b, da1c, da1d, da1e, da1f, da1g, da3])


def mask_fun3(da_lst):
    da0 = da_lst[0]
    for i in range(1, len(da_lst)):
        da_lst[i]['y'] = da0.y.values
        da_lst[i]['x'] = da0.x.values

    da1 = da_lst[1].where((da_lst[1][0,:,:]<970), 970)
    da2 = xr.where(da0>=0, da0+da1.values, 22769)
    da2 = da2.where((da2>0) | (da2==22769), 0)
    # da2 = da2.where((da2>0) | (da2==-32768) | (da2==-9999), 0)
    return da2




# cog_file = "global_006c/global_006c_agblc_mean_prediction_2015_cog.tif"
cog_file = "global_006c/global_006c_agblc_mean_prediction_2015_fixed.vrt"
# cog_file = "global_006c/global_006c_agblc_model_prediction_2015_mosaic.tif"
chng_file = "global_008/global_008_agb_model_prediction_mosaic_0.tif"

# da_lst = raster_opts_agg([cog_file, chng_file],
#                          hist_calc_zero, 40,
#                          n_jobs=4)
# da = np.stack(da_lst, axis=0)
# da1 = da.sum(axis=0)
# print(da1[0] / da1[1])
#
# da_lst = raster_opts_agg([cog_file, chng_file],
#                          hist_calc_neg, 40,
#                          n_jobs=4)
# da = np.stack(da_lst, axis=0)
# da1b = da.sum(axis=0)
#
#
# da_lst = raster_opts_agg([cog_file, chng_file],
#                          hist_calc_pos, 40,
#                          n_jobs=4)
# da = np.stack(da_lst, axis=0)
# da2 = da.sum(axis=0)


out_prefix = "global_008/global_008_agb_mean_prediction_2020_mosaic"
out_vrt = raster_opts([cog_file, chng_file],
                     mask_fun3, 40, out_prefix,
                     n_jobs=4)


cog_file = f"{out_prefix}.tif"
cmmd = f"gdal_translate {out_vrt} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
       f"-co PREDICTOR=2 -co NUM_THREADS=6 -ot Int16"
os.system(cmmd)


#%% post-processing 2020 agb
os.chdir("F:\Projects\\a1902alostexture\\global")


def mask_fun4(da_lst):
    da0 = da_lst[0]
    for i in range(1, len(da_lst)):
        da_lst[i]['y'] = da0.y.values
        da_lst[i]['x'] = da0.x.values
    agb = da_lst[1]
    lc = da_lst[0]
    da2 = agb.where((lc!=100), 0)
    return da2

out_prefix = "global_008/global_008_agb_mean_prediction_2020_mosaic_veg"
raster_opts([
    # "/work/x_layers/cgls_vcf_2015.vrt",
    "x_layers/cgls_2019.vrt",
    # "global_008/global_008_agb_mean_prediction_2020_mosaic.tif",
    "global_008/global_008_agb_mean_prediction_2020_mosaic.vrt",
], mask_fun4, 40, out_prefix, n_jobs=-1)



#%% gfc sum 15 - 19
os.chdir("F:\Projects\\a1902alostexture\\global\\x_layers\\gfc_1519")


def mask_fun5(da_lst):
    da0 = da_lst[0]
    for i in range(1, len(da_lst)):
        da_lst[i]['y'] = da0.y.values
        da_lst[i]['x'] = da0.x.values
    lst = []
    for i in range(len(da_lst)):
        lst.append(da_lst[i])
    da2 = xr.concat(lst, dim='band').sum('band').expand_dims('band', axis=0)
    return da2


out_prefix = "gfc_sum_1519"
raster_opts([
    "gfc_2015.vrt",
    "gfc_2016.vrt",
    "gfc_2017.vrt",
    "gfc_2018.vrt",
    "gfc_2019.vrt",
], mask_fun5, 40, out_prefix, n_jobs=-1)



#%% gfc agb correction
os.chdir("/work/output")


def mask_fun6(da_lst):
    da0 = da_lst[0]
    for i in range(1, len(da_lst)):
        da_lst[i]['y'] = da0.y.values
        da_lst[i]['x'] = da0.x.values

    b2 = da_lst[1][1:2,:,:].values
    b3 = da_lst[1][2:3,:,:].values
    vi = (b2-b3)/(b2+b3) + 0.3
    da0new = da0 * vi
    da2 = da0.where(da_lst[2]==0, da0new)
    return da2


out_prefix = "global_008_agb_mean_prediction_2020_mosaic_veg_gfccorr"
raster_opts([
    "global_008_agb_mean_prediction_2020_mosaic_veg.vrt",
    "/work/x_layers/globe_l8_2020.vrt",
    "/work/x_layers/gfc_sum_1519.vrt",
], mask_fun6, 40, out_prefix, n_jobs=-1)

