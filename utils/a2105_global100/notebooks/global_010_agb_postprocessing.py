# 010 post-processing global 100m (change detection)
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



def raster_opts(file_lst, exec_fun, n_block, out_prefix, n_jobs=4):
    da0 = rioxarray.open_rasterio(file_lst[0], chunks=(-1, 3000, 3000))
    y_lst = np.linspace(0, da0.shape[1], n_block).astype(int)
    x_lst = np.linspace(0, da0.shape[2], n_block).astype(int)
    dim_y_lst = [(y_lst[i], y_lst[i+1]) for i in range(len(y_lst) - 1)]
    dim_x_lst = [(x_lst[i], x_lst[i+1]) for i in range(len(x_lst) - 1)]
    dim_y_arr = [dim_y_lst[i] for i in range(len(dim_y_lst)) for j in range(len(dim_x_lst))]
    dim_x_arr = [dim_x_lst[j] for i in range(len(dim_y_lst)) for j in range(len(dim_x_lst))]
    # out_lst = Parallel(n_jobs=n_jobs, prefer="threads")(
    out_lst = Parallel(n_jobs=n_jobs)(
        delayed(gedi_functions.block_process)(
            dim_y_arr[i_dim],
            dim_x_arr[i_dim],
            file_lst,
            exec_fun,
            out_name=out_prefix,
            nodata=-32768,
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



#%% gfc agb correction
print(0)
# os.chdir("/work/output")
#
#
# # def mask_fun6(da_lst):
# #     da0 = da_lst[0]
# #     for i in range(1, len(da_lst)):
# #         da_lst[i]['y'] = da0.y.values
# #         da_lst[i]['x'] = da0.x.values
# #
# #     b2 = da_lst[1][1:2,:,:].values
# #     b3 = da_lst[1][2:3,:,:].values
# #     vi = (b2-b3)/(b2+b3) + 0.3
# #     da0new = da0 * vi
# #     da0new = da0new.where(da0new>0, 0)
# #     da2 = da0.where(da_lst[2]==0, da0new)
# #     return da2
# #
# #
# out_prefix = "global_008_agb_mean_prediction_2020_mosaic_veg_gfccorr"
# # raster_opts([
# #     "global_008_agb_mean_prediction_2020_mosaic_veg.vrt",
# #     "/work/x_layers/All_Xlc_Layers_2020.vrt",
# #     "/work/x_layers/gfc_sum_1519_reg.tif",
# # ], mask_fun6, 40, out_prefix, n_jobs=16)
#
#
#
# cog_file = f"{out_prefix}.tif"
# # cmmd = f"gdal_translate {out_prefix}.vrt {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
# #        f"-co PREDICTOR=2 -co NUM_THREADS=50"
# # os.system(cmmd)
#
#
# region_names = ['NAmerica', 'SAmerica', 'Africa', 'Europe', 'Asia', 'Oceania']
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
#            f"-co PREDICTOR=2 -co NUM_THREADS=16 -projwin {bounds[i]} -ot Int16"
#     os.system(cmmd)
#
#
# Parallel(n_jobs=-1, )(
#     delayed(clip_regions)(
#         i
#     ) for i in tqdm(range(len(region_names)), desc='Main'))
#
#
# cmmd = f"aws s3 sync /work/output/ s3://access-jpl-xu-sagemaker-01/global_100m/global_008_change_agb1520/"
# os.system(cmmd)
#
#
#
# #%% error map creation
# os.chdir("F:\Projects\\a1902alostexture\\global")
#
#
# def mask_fun7(da_lst):
#     da0 = da_lst[0]
#     for i in range(1, len(da_lst)):
#         da_lst[i]['y'] = da0.y.values
#         da_lst[i]['x'] = da0.x.values
#
#     da2 = da_lst[0].where(da_lst[1]<70, 0)
#     # da2 = da_lst[0].where(da_lst[1]>0, 0)
#     return da2
#
#
# flist = [
#     'yifan_data/global_maxent_error_v933b_reg100m.tif',
#     'x_layers/cgls_2019.vrt',
#     # 'global_008_agb_mean_prediction_2020_mosaic_veg_gfccorr.tif'
# ]
# out_prefix = "global_008_agb_error_prediction_2020_mosaic"
# raster_opts(flist, mask_fun7, 60, out_prefix, n_jobs=16)
#
#
#
# cog_file = f"{out_prefix}.tif"
# cmmd = f"gdal_translate {out_prefix}.vrt {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
#        f"-co PREDICTOR=2 -co NUM_THREADS=50"
# os.system(cmmd)
#
#
# region_names = ['NAmerica', 'SAmerica', 'Africa', 'Europe', 'Asia', 'Oceania']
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
#            f"-co PREDICTOR=2 -co NUM_THREADS=16 -projwin {bounds[i]} -ot Int16"
#     os.system(cmmd)
#
#
# Parallel(n_jobs=-1, )(
#     delayed(clip_regions)(
#         i
#     ) for i in tqdm(range(len(region_names)), desc='Main'))
#
#
# cmmd = f"aws s3 sync /work/output/ s3://access-jpl-xu-sagemaker-01/global_100m/global_008_change_agb1520/"
# os.system(cmmd)
#
#
print(1)

#%% woodland agb corrections
print(0)
# 2015
# os.chdir("F:\Projects\\a1902alostexture\\global")
#
#
# def mask_fun4(da_lst):
# #     da0 = da_lst[0]
# #     for i in range(1, len(da_lst)):
# #         da_lst[i]['y'] = da0.y.values
# #         da_lst[i]['x'] = da0.x.values
# #     agb = da_lst[2]
# #     agb0 = da_lst[1]
# #     lc = da_lst[0]
# #     da2 = agb0.where((lc!=4) | (lc!=24), agb)
# #     return da2
# #
# #
# # out_prefix = "global_006d/global_006d_agb_mean_prediction_2015_mosaic"
# # raster_opts([
# #     "x_layers/cgls_with_mangrove.vrt",
# #     "global_006c/global_006c_agblc_mean_prediction_2015_fixed.vrt",
# #     "global_006d/global_006d_agblc_model_prediction_2015_mosaic.tif",
# # ], mask_fun4, 40, out_prefix, n_jobs=-1)
# #
# #
# #
# # os.chdir('global_006d/')
# # in_files = ['global_006d_agb_mean_prediction_2015_mosaic.vrt',
# #             '../global_006c/global_006d_agblc_mean_2015_25_168_int.tif',
# #             ]
# # out_file = 'global_006d_agb_mean_prediction_2015_mosaic_nk.vrt'
# # gedi_functions.build_vrt_mosaic(in_files, out_file)
# #
# #
# #
# # os.chdir("F:\Projects\\a1902alostexture\\global")
# # def mask_fun4b(da_lst):
# #     da0 = da_lst[0]
# #     for i in range(1, len(da_lst)):
# #         da_lst[i]['y'] = da0.y.values
# #         da_lst[i]['x'] = da0.x.values
# #     da0 = da_lst[1]
# #     lc = da_lst[0]
# #     da2 = da0.where(((da0>=0) & (da0<16000)), -32768)
# #     da2 = da2.where((lc!=100), 0)
# #     return da2
# #
# #
# # out_prefix = "global_006d/global_006d_agb_mean_prediction_2015_mosaic_nk_veg"
# # raster_opts([
# #     "x_layers/cgls_with_mangrove.vrt",
# #     "global_006d/global_006d_agb_mean_prediction_2015_mosaic_nk.vrt",
# # ], mask_fun4b, 40, out_prefix, n_jobs=-1)
# #
# #
# # cog_file = f"{out_prefix}.tif"
# # cmmd = f"gdal_translate {out_prefix}.vrt {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
# #        f"-co PREDICTOR=2 -co NUM_THREADS=50"
# # os.system(cmmd)
# #
# #
# # region_names = ['NAmerica', 'SAmerica', 'Africa', 'Europe', 'Asia', 'Oceania']
# # bounds = [
# #     '-180 86 -30 13',
# #     '-180 13 -30 -60',
# #     '-30 38 60 -60',
# #     '-30 86 60 10',
# #     '60 86 180 5',
# #     '60 5 180 -60',
# # ]
# #
# # def clip_regions(i):
# #     reg_file = cog_file.replace(".tif", f"_{region_names[i]}.tif")
# #     cmmd = f"gdal_translate {cog_file} {reg_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
# #            f"-co PREDICTOR=2 -co NUM_THREADS=16 -projwin {bounds[i]} -ot Int16"
# #     os.system(cmmd)
# #
# #
# # Parallel(n_jobs=-1, )(
# #     delayed(clip_regions)(
# #         i
# #     ) for i in tqdm(range(len(region_names)), desc='Main'))
# #
# #
# # cmmd = f"aws s3 sync /work/output/ s3://access-jpl-xu-sagemaker-01/global_100m/global_008_06d_change_agb1520/"
# # os.system(cmmd)



#%% 2020 agb corrections
#
# def mask_fun3(da_lst):
#     da0 = da_lst[0]
#     for i in range(1, len(da_lst)):
#         da_lst[i]['y'] = da0.y.values
#         da_lst[i]['x'] = da0.x.values
#
#     da1 = da_lst[1].where((da_lst[1][0,:,:]<970), 970)
#     da2 = xr.where(da0>=0, da0+da1.values, 22769)
#     da2 = da2.where((da2>0) & (da2<=22769), 0)
#     # da2 = da2.where((da2>0) | (da2==-32768) | (da2==-9999), 0)
#     return da2
#
#
# cog_file = "global_006d/global_006d_agb_mean_prediction_2015_mosaic.vrt"
# chng_file = "global_008/global_008_agb_model_prediction_mosaic_0.tif"
#
#
# out_prefix = "global_008/global_008_06d_agb_mean_prediction_2020_mosaic"
# out_vrt = raster_opts([cog_file, chng_file],
#                      mask_fun3, 40, out_prefix,
#                      n_jobs=4)
#
#
# cog_file = f"{out_prefix}.tif"
# cmmd = f"gdal_translate {out_vrt} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
#        f"-co PREDICTOR=2 -co NUM_THREADS=6 -ot Int16"
# os.system(cmmd)
#
#
#
# #%% 2020 agb corrections 2 lc
#
# os.chdir("F:\Projects\\a1902alostexture\\global")
#
#
# def mask_fun4(da_lst):
#     da0 = da_lst[0]
#     for i in range(1, len(da_lst)):
#         da_lst[i]['y'] = da0.y.values
#         da_lst[i]['x'] = da0.x.values
#     agb = da_lst[1]
#     lc = da_lst[0]
#     da2 = agb.where((lc!=100), 0)
#     return da2
#
# out_prefix = "global_008/global_008_06d_agb_mean_prediction_2020_mosaic_veg"
# raster_opts([
#     "x_layers/cgls_2019.vrt",
#     "global_008/global_008_06d_agb_mean_prediction_2020_mosaic.vrt",
# ], mask_fun4, 40, out_prefix, n_jobs=-1)
#




# #%% 2020 agb corrections (using 2015 diff directly)
# os.chdir("F:\Projects\\a1902alostexture\\global")
#
#
# def mask_fun4(da_lst):
#     da0 = da_lst[0]
#     for i in range(1, len(da_lst)):
#         da_lst[i]['y'] = da0.y.values
#         da_lst[i]['x'] = da0.x.values
#     agb = da_lst[2]
#     agb0 = da_lst[1]
#     agb_diff = agb - agb0.values
#     lc = da_lst[0]
#     da2 = agb_diff.where((lc==4) | (lc==24), 0)
#     return da2
#
#
# out_prefix = "global_006d/global_006dc_agb_diff_2015_mosaic"
# raster_opts([
#     "x_layers/cgls_with_mangrove.vrt",
#     "global_006c/global_006c_agblc_model_prediction_2015_mosaic.tif",
#     "global_006d/global_006d_agblc_model_prediction_2015_mosaic.tif",
# ], mask_fun4, 40, out_prefix, n_jobs=-1)
#
#
#
# def mask_fun3(da_lst):
#     da0 = da_lst[0]
#     for i in range(1, len(da_lst)):
#         da_lst[i]['y'] = da0.y.values
#         da_lst[i]['x'] = da0.x.values
#
#     da1 = da_lst[1].where((da_lst[1][0,:,:]<970), 970)
#     da2 = xr.where(((da0>=0) & (da0<16000)), da0+da1.values, -32768)
#     da2 = da2.where(((da2>0) & (da2<=16000)) | (da2==-32768), 0)
#     # da2 = da2.where((da2>0) | (da2==-32768) | (da2==-9999), 0)
#     return da2
#
#
# out_prefix = "global_008/global_008_06c_agb_mean_prediction_2020_mosaic"
# # cog_file = "global_006c/global_006c_agblc_mean_prediction_2015_fixed.vrt"
# cog_file = "global_006c/global_006c_agblc_mean_prediction_2015_fixed_nk.tif"
# chng_file = "global_008/global_008_agb_model_prediction_mosaic_0.tif"
# out_vrt = raster_opts([cog_file, chng_file],
#                      mask_fun3, 40, out_prefix,
#                      n_jobs=4)
#
#
#
#
# def mask_fun2(da_lst):
#     da0 = da_lst[0]
#     for i in range(1, len(da_lst)):
#         da_lst[i]['y'] = da0.y.values
#         da_lst[i]['x'] = da0.x.values
#     agb = da_lst[2]
#     agb0 = da_lst[1]
#     agb2 = agb0 + agb.values
#     lc = da_lst[0]
#     da2 = agb2.where((lc!=100), 0)
#     return da2
#
#
# out_prefix = "global_006d/global_008_06dc_agb_prediction_2020_mosaic"
# raster_opts([
#     "x_layers/cgls_2019.vrt",
#     "global_008/global_008_06c_agb_mean_prediction_2020_mosaic.vrt",
#     "global_006d/global_006dc_agb_diff_2015_mosaic.vrt",
# ], mask_fun2, 40, out_prefix, n_jobs=-1)
#
#
# cog_file = f"{out_prefix}.tif"
# cmmd = f"gdal_translate {out_prefix}.vrt {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
#        f"-co PREDICTOR=2 -co NUM_THREADS=6 -ot Int16"
# os.system(cmmd)
#
#
#
# # diff 20 dc - c
# def mask_fun6(da_lst):
#     da0 = da_lst[0]
#     for i in range(1, len(da_lst)):
#         da_lst[i]['y'] = da0.y.values
#         da_lst[i]['x'] = da0.x.values
#     agb = da_lst[1]
#     agb0 = da_lst[0]
#     da2 = agb - agb0.values
#     return da2
#
#
# out_prefix = "global_008/global_008_06dc_008_agb_diff_2020"
# raster_opts([
#     "global_008/global_008_agb_mean_prediction_2020_mosaic_veg.vrt",
#     "global_006d/global_008_06dc_agb_prediction_2020_mosaic.tif",
# ], mask_fun6, 40, out_prefix, n_jobs=-1)
#
# cog_file = f"{out_prefix}.tif"
# cmmd = f"gdal_translate {out_prefix}.vrt {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
#        f"-co PREDICTOR=2 -co NUM_THREADS=6 -ot Int16"
# os.system(cmmd)
#
#
#
# #%% 2020 agb corrections 2 lc
#
# os.chdir("F:\Projects\\a1902alostexture\\global")
#
#
# def mask_fun4(da_lst):
#     da0 = da_lst[0]
#     for i in range(1, len(da_lst)):
#         da_lst[i]['y'] = da0.y.values
#         da_lst[i]['x'] = da0.x.values
#     agb = da_lst[1]
#     lc = da_lst[0]
#     da2 = agb.where((lc!=100), 0)
#     return da2
#
# out_prefix = "global_008/global_008_06d_agb_mean_prediction_2020_mosaic_veg"
# raster_opts([
#     "x_layers/cgls_2019.vrt",
#     "global_008/global_008_06d_agb_mean_prediction_2020_mosaic.vrt",
# ], mask_fun4, 40, out_prefix, n_jobs=-1)

print(1)

#%% 2020 agb corrections 3 gfc
print(0)
# os.chdir("/work/output")


# def mask_fun6(da_lst):
#     da0 = da_lst[0]
#     for i in range(1, len(da_lst)):
#         da_lst[i]['y'] = da0.y.values
#         da_lst[i]['x'] = da0.x.values
#
#     b2 = da_lst[1][1:2,:,:].values
#     b3 = da_lst[1][2:3,:,:].values
#     vi = (b2-b3)/(b2+b3) + 0.3
#     da0new = da0 * vi
#     da0new = da0new.where(da0new>0, 0).astype(np.int16)
#     da2 = da0.where(da_lst[2]==0, da0new)
#     return da2
#
#
os.chdir("F:\Projects\\a1902alostexture\global\global_008")
#
# out_prefix = "global_008_06dc_agb_mean_prediction_2020_mosaic_veg_gfccorr_scale1"
# raster_opts([
#     "global_008_06dc_agb_mean_prediction_2020_mosaic_veg_gfccorr.tif",
# ], mask_fun6, 40, out_prefix, n_jobs=16)



# cog_file = f"{out_prefix}.tif"
# cmmd = f"gdal_translate {out_prefix}.vrt {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
#        f"-co PREDICTOR=2 -co NUM_THREADS=50"
# os.system(cmmd)


# region_names = ['NAmerica', 'SAmerica', 'Africa', 'Europe', 'Asia', 'Oceania']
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
#            f"-co PREDICTOR=2 -co NUM_THREADS=16 -projwin {bounds[i]} -ot Int16"
#     os.system(cmmd)
#
#
# Parallel(n_jobs=-1, )(
#     delayed(clip_regions)(
#         i
#     ) for i in tqdm(range(len(region_names)), desc='Main'))
#
#
# cmmd = f"aws s3 sync /work/output/ s3://access-jpl-xu-sagemaker-01/global_100m/global_008_06d_change_agb1520/"
# os.system(cmmd)







def mask_fun1(da_lst):
    da0 = da_lst[0]
    da2 = da0.where(da0<=0, da0//10)
    return da2


# out_prefix = "global_008_06dc_agb_mean_prediction_2020_mosaic_veg_gfccorr_scale1"
out_prefix = "global_008_agb_error_prediction_2020_mosaic_scale1"
# raster_opts([
#     "global_008_06dc_agb_mean_prediction_2020_mosaic_veg_gfccorr.tif",
# ], mask_fun1, 40, out_prefix, n_jobs=16)


cog_file = f"{out_prefix}.tif"
# cmmd = f"gdal_translate {out_prefix}.vrt {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
#        f"-co PREDICTOR=2 -co NUM_THREADS=50"
# os.system(cmmd)


region_names = ['NAmerica', 'SAmerica', 'Africa', 'Europe', 'Asia', 'Oceania']
bounds = [
    '-180 86 -30 13',
    '-180 13 -30 -60',
    '-30 38 60 -60',
    '-30 86 60 10',
    '60 86 180 5',
    '60 5 180 -60',
]

def clip_regions(i):
    reg_file = cog_file.replace(".tif", f"_{region_names[i]}.tif")
    cmmd = f"gdal_translate {cog_file} {reg_file} -of COG -co BLOCKSIZE=2048 -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
           f"-co PREDICTOR=2 -co NUM_THREADS=16 -projwin {bounds[i]} -ot Int16"
    os.system(cmmd)


Parallel(n_jobs=-1, )(
    delayed(clip_regions)(
        i
    ) for i in tqdm(range(len(region_names)), desc='Main'))




def cog_regions(i):
    reg_file = cog_file.replace(".tif", f"_{region_names[i]}.tif")
    reg_file2 = reg_file.replace(".tif", f"_cog.tif")
    cmmd = f"rio cogeo create {reg_file} {reg_file2} --overview-level 6 --overview-resampling average"
    os.system(cmmd)


Parallel(n_jobs=-1, )(
    delayed(cog_regions)(
        i
    ) for i in tqdm(range(len(region_names)), desc='Main'))



# cmmd = f"aws s3 sync /work/output/ s3://access-jpl-xu-sagemaker-01/global_100m/global_008_06d_change_agb1520/"
# os.system(cmmd)

print(1)

#%% check US validation samples
print(0)
os.chdir('F:\Projects\\a1902alostexture\global\csvs')
df = pd.read_csv('agb_all_20211006_corrected_mangrove10pct_conus_2015stats3cmp.csv')
df = df.dropna()

def plot_df(y_test, y_pred, lc, cat_lst=[1,3,5,999], out_prefix="meas_vs_pred_original_sampled"):
    for i in range(len(cat_lst)):
        print(cat_lst[i])
        if cat_lst[i] == 999:
            y0 = y_test
            y1 = y_pred
        else:
            y0 = y_test[lc == cat_lst[i]]
            y1 = y_pred[lc == cat_lst[i]]

        r2, rmse = density_scatter_plot(
            y0,
            y1,
            x_label="Measured AGB (Mg/ha)",
            y_label="Predicted AGB (Mg/ha)",
            x_limit=[0, 800],
            y_limit=[0, 800],
            alpha=0.2,
            reg_line=True,
            file_name=f"{out_prefix}_xyscatter_lc{cat_lst[i]}.png",
        )
        r2, rmse = density_scatter_plot(
            y1,
            y0,
            x_label="Predicted AGB (Mg/ha)",
            y_label="Measured AGB (Mg/ha)",
            x_limit=[0, 800],
            y_limit=[0, 800],
            alpha=0.2,
            reg_line=True,
            file_name=f"{out_prefix}_yxscatter_lc{cat_lst[i]}.png",
        )
        residual_box_plot(
            y0,
            y1,
            outname=f"{out_prefix}_resid_lc{cat_lst[i]}.png",
            floating=False,
        )
        residual2_box_plot(
            y0,
            y1,
            outname=f"{out_prefix}_resid2_lc{cat_lst[i]}.png",
            floating=False,
        )


# df0 = df.copy()
# df1 = df0.sample(1500)
# y_test = df1.agb.values[df1.agb.values < 800]
# y_pred = df1.agb2015_orig_1.values[df1.agb.values < 800] / 10
# lc = df1.lc1.values[df1.agb.values < 800]
# plot_df(y_test, y_pred, lc, out_prefix="meas_vs_pred_original_sampled")
# y2 = y_pred + y_pred * np.random.normal(0, 0.4, y_pred.shape[0])
# plot_df(y_test, y2, lc, out_prefix="meas_vs_prednoise_original_sampled")
#
#
# df1 = df.copy()
# y_test = df1.agb.values[df1.agb.values < 800]
# y_pred = df1.agb2015_orig_1.values[df1.agb.values < 800] / 10
# lc = df1.lc1.values[df1.agb.values < 800]
# plot_df(y_test, y_pred, lc, out_prefix="meas_vs_pred_original")
# y2 = y_pred + y_pred * np.random.normal(0, 0.4, y_pred.shape[0])
# plot_df(y_test, y2, lc, out_prefix="meas_vs_prednoise_original")
#
#
# df1 = df[df.weight==3]
# y_test = df1.agb.values[df1.agb.values < 800]
# y_pred = df1.agb2015_orig_1.values[df1.agb.values < 800] / 10
# lc = df1.lc1.values[df1.agb.values < 800]
# plot_df(y_test, y_pred, lc, out_prefix="meas_vs_pred_fia")
#
# df1 = df[df.weight==3]
# df1 = df1.sample(1500)
# y_test = df1.agb.values[df1.agb.values < 800]
# y_pred = df1.agb2015_orig_1.values[df1.agb.values < 800] / 10
# lc = df1.lc1.values[df1.agb.values < 800]
# plot_df(y_test, y_pred, lc, out_prefix="meas_vs_pred_fia_sampled")
#
#
#
# df = pd.read_csv('agb_all_20211006_corrected_mangrove10pct_conus_2015stats.csv')
# df = df.dropna()
#
# df0 = df.copy()
# df1 = df0.sample(1500)
# y_test = df1.agb.values[df1.agb.values < 800]
# y_pred = df1.agb2015_histm_1.values[df1.agb.values < 800] / 10
# lc = df1.lc1.values[df1.agb.values < 800]
# plot_df(y_test, y_pred, lc, out_prefix="meas_vs_pred_histm_sampled")
#
# df1 = df.copy()
# y_test = df1.agb.values[df1.agb.values < 800]
# y_pred = df1.agb2015_histm_1.values[df1.agb.values < 800] / 10
# lc = df1.lc1.values[df1.agb.values < 800]
# plot_df(y_test, y_pred, lc, out_prefix="meas_vs_pred_histm")
#
# df1 = df[df.weight==3]
# y_test = df1.agb.values[df1.agb.values < 800]
# y_pred = df1.agb2015_histm_1.values[df1.agb.values < 800] / 10
# lc = df1.lc1.values[df1.agb.values < 800]
# plot_df(y_test, y_pred, lc, out_prefix="meas_vs_pred_fiahistm")
#
# df1 = df[df.weight==3]
# df1 = df1.sample(1500)
# y_test = df1.agb.values[df1.agb.values < 800]
# y_pred = df1.agb2015_histm_1.values[df1.agb.values < 800] / 10
# lc = df1.lc1.values[df1.agb.values < 800]
# plot_df(y_test, y_pred, lc, out_prefix="meas_vs_pred_fiahistm_sampled")
#
#
#
#
# df = pd.read_csv('agb_all_20211006_corrected_mangrove10pct_conus_2015stats3.csv')
# df = df.dropna()
#
# df0 = df.copy()
# df1 = df0.sample(1500)
# y_test = df1.agb.values[df1.agb.values < 800]
# y_pred = df1.agb2015_mean1.values[df1.agb.values < 800] / 10
# lc = df1.lc1.values[df1.agb.values < 800]
# plot_df(y_test, y_pred, lc, out_prefix="meas_vs_pred_mean_sampled")
#
# df1 = df.copy()
# y_test = df1.agb.values[df1.agb.values < 800]
# y_pred = df1.agb2015_mean1.values[df1.agb.values < 800] / 10
# lc = df1.lc1.values[df1.agb.values < 800]
# plot_df(y_test, y_pred, lc, out_prefix="meas_vs_pred_mean")
#
# df1 = df[df.weight==3]
# y_test = df1.agb.values[df1.agb.values < 800]
# y_pred = df1.agb2015_mean1.values[df1.agb.values < 800] / 10
# lc = df1.lc1.values[df1.agb.values < 800]
# plot_df(y_test, y_pred, lc, out_prefix="meas_vs_pred_fiamean")
#
# df1 = df[df.weight==3]
# df1 = df1.sample(1500)
# y_test = df1.agb.values[df1.agb.values < 800]
# y_pred = df1.agb2015_mean1.values[df1.agb.values < 800] / 10
# lc = df1.lc1.values[df1.agb.values < 800]
# plot_df(y_test, y_pred, lc, out_prefix="meas_vs_pred_fiamean_sampled")

df1 = df[df.weight==3]
y_test = df1.agb.values[df1.agb.values < 800]
y_pred = df1.fia_trained1.values[df1.agb.values < 800] / 10
lc = df1.lc1.values[df1.agb.values < 800]
plot_df(y_test, y_pred, lc, out_prefix="meas_vs_pred_fiatrained")

y_test = df1.agb.values[df1.agb.values < 800]
y_pred = df1.yifan_usagb1.values[df1.agb.values < 800] / 10
lc = df1.lc1.values[df1.agb.values < 800]
plot_df(y_test, y_pred, lc, out_prefix="meas_vs_pred_yifan")


y_test = df1.agb.values[df1.agb.values < 800]
y_pred = df1.fia_trained1.values[df1.agb.values < 800] / 10
lc = df1.NAME_1.values[df1.agb.values < 800]
cats = ['Alabama', 'Arizona', 'Arkansas', 'California', 'Colorado',
       'Connecticut', 'Delaware', 'Florida', 'Georgia', 'Idaho',
       'Illinois', 'Indiana', 'Iowa', 'Kansas', 'Kentucky', 'Louisiana',
       'Maine', 'Maryland', 'Massachusetts', 'Michigan', 'Minnesota',
       'Mississippi', 'Missouri', 'Montana', 'Nebraska', 'Nevada',
       'New Hampshire', 'New Jersey', 'New Mexico', 'New York',
       'North Carolina', 'North Dakota', 'Ohio', 'Oklahoma', 'Oregon',
       'Pennsylvania', 'Rhode Island', 'South Carolina', 'South Dakota',
       'Tennessee', 'Texas', 'Utah', 'Vermont', 'Virginia', 'Washington',
       'West Virginia', 'Wisconsin', 'Wyoming']
plot_df(y_test, y_pred, lc, cat_lst=cats, out_prefix="meas_vs_pred_fiatrained")

y_test = df1.agb.values[df1.agb.values < 800]
y_pred = df1.yifan_usagb1.values[df1.agb.values < 800] / 10
lc = df1.NAME_1.values[df1.agb.values < 800]
cats = ['Alabama', 'Arizona', 'Arkansas', 'California', 'Colorado',
       'Connecticut', 'Delaware', 'Florida', 'Georgia', 'Idaho',
       'Illinois', 'Indiana', 'Iowa', 'Kansas', 'Kentucky', 'Louisiana',
       'Maine', 'Maryland', 'Massachusetts', 'Michigan', 'Minnesota',
       'Mississippi', 'Missouri', 'Montana', 'Nebraska', 'Nevada',
       'New Hampshire', 'New Jersey', 'New Mexico', 'New York',
       'North Carolina', 'North Dakota', 'Ohio', 'Oklahoma', 'Oregon',
       'Pennsylvania', 'Rhode Island', 'South Carolina', 'South Dakota',
       'Tennessee', 'Texas', 'Utah', 'Vermont', 'Virginia', 'Washington',
       'West Virginia', 'Wisconsin', 'Wyoming']
plot_df(y_test, y_pred, lc, cat_lst=cats, out_prefix="meas_vs_pred_yifan")



#%% Data simulation (linear)
os.chdir('F:\Projects\\a1902alostexture\global\csvs')

# x = np.concatenate([np.random.randn(9000) * 100, np.random.randn(9000) * 360])
x = np.arange(0, 400, 0.02)
y = x.copy()
x0 = x + np.random.randn(x.shape[0]) * 0.3 * x
y0 = y + np.random.randn(y.shape[0]) * 0.3 * y

r2, rmse = density_scatter_plot(
    x0,
    y,
    x_label="Measured AGB (Mg/ha)",
    y_label="Predicted AGB (Mg/ha)",
    x_limit=[0, 800],
    y_limit=[0, 800],
    alpha=0.2,
    reg_line=True,
    file_name=f"simulation_xyscatter_xnoise.png",
)
r2, rmse = density_scatter_plot(
    y,
    x0,
    y_label="Measured AGB (Mg/ha)",
    x_label="Predicted AGB (Mg/ha)",
    x_limit=[0, 800],
    y_limit=[0, 800],
    alpha=0.2,
    reg_line=True,
    file_name=f"simulation_yxscatter_xnoise.png",
)
residual_box_plot(
    x0,
    y,
    outname=f"simulation_resid_xnoise.png",
    floating=False,
)
residual2_box_plot(
    x0,
    y,
    outname=f"simulation_resid2_xnoise.png",
    floating=False,
)

r2, rmse = density_scatter_plot(
    x0,
    y0,
    x_label="Measured AGB (Mg/ha)",
    y_label="Predicted AGB (Mg/ha)",
    x_limit=[0, 800],
    y_limit=[0, 800],
    alpha=0.2,
    reg_line=True,
    file_name=f"simulation_xyscatter_xynoise.png",
)
r2, rmse = density_scatter_plot(
    y0,
    x0,
    y_label="Measured AGB (Mg/ha)",
    x_label="Predicted AGB (Mg/ha)",
    x_limit=[0, 800],
    y_limit=[0, 800],
    alpha=0.2,
    reg_line=True,
    file_name=f"simulation_yxscatter_xynoise.png",
)
residual_box_plot(
    x0,
    y0,
    outname=f"simulation_resid_xynoise.png",
    floating=False,
)
residual2_box_plot(
    x0,
    y0,
    outname=f"simulation_resid2_xynoise.png",
    floating=False,
)

