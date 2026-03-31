# import modules
import os
import pickle
import sys
import time
import glob

import dask.dataframe as dd
import pandas as pd
import numpy as np
import xarray as xr
import xrspatial
from xrspatial.classify import reclassify
import rioxarray
import tensorflow as tf
import urllib3
import learn2map.raster_tools as rt
from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler, PowerTransformer, QuantileTransformer
)
from sklearn.model_selection import (
    train_test_split,
)
from joblib import Parallel, delayed
from tqdm import tqdm
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

sys.path.append('/work/yy/code/a2105_global100')
from a2105_global100 import gedi_functions
from a2105_global100.ml_functions import (
    regression_tfrecord_from_df,
    get_layers,
    write_tfdata_change,
    write_tfdata_nochange,
    load_tf,
    load_tf_xxy,
    data_change_prediction,
    data_xgb_prediction,
    data_train_lgbbc,
    data_train_lgb,
    data_train_rfbc,
    density_scatter_plot,
    residual_box_plot,
    residual2_box_plot,
    StackRegressor
)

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


start = time.time()


os.chdir("/work/yy/gedi_1km/new_dataset/output")

#%% 1km areamat (in ha)
from pyproj import Proj

def get_gridarea(lat_center, lon_center):
    diff_x = np.diff(lon_center)
    diff_y = np.diff(lat_center)
    x_bounds = np.concatenate([
        lon_center[0][None] - diff_x[0] / 2,
        lon_center[:-1] + diff_x / 2,
        lon_center[-1][None] + diff_x[-1] / 2,
    ])
    y_bounds = np.concatenate([
        lat_center[0][None] - diff_y[0] / 2,
        lat_center[:-1] + diff_y / 2,
        lat_center[-1][None] + diff_y[-1] / 2,
    ])
    xv, yv = np.meshgrid(x_bounds, y_bounds, indexing='xy')

    p = Proj('EPSG:6933', preserve_units=False)
    x2, y2 = p(longitude=xv, latitude=yv)
    diff_x2 = np.diff(x2, axis=1)
    diff_y2 = np.diff(y2, axis=0)
    grid_area = np.abs(diff_x2[:-1, :] * diff_y2[:, :-1])
    return grid_area


in_file = f"../xlayers/new_mask0908.tif"
da0 = rioxarray.open_rasterio(in_file)
grid_area = get_gridarea(da0.y.values, da0.x.values)  # unit in m^2
da_area = xr.DataArray(grid_area * 1e-4, coords=(da0.y, da0.x), dims=['y', 'x'])  # unit in ha
print('area matrix done.')


#%% create new AGB/BGB/TLC
print(0)
# file_pred_old = ['agb','bgb', 'carbon']
# file_pred = ['AGB','BGB','TLC']
# for ifile in range(2):
#     for iyr in range(2014, 2022):
#         in_file = f"global_032_y{iyr}_{file_pred_old[ifile]}_estimated_mosaic_filled.tif"
#         da0 = rioxarray.open_rasterio(in_file)[0, :, :]
#         da0['y'] = da_area.y
#         da0['x'] = da_area.x
#
#         # da1 = da0 * (44/12)
#         da1 = da0 * (44/12) / 2      # for AGB/BGB
#         da1 = da1.where(da0 > -1, -9999)
#
#         out_file = f"ctrees_global_{iyr}_{file_pred[ifile]}.tif"
#         da1.rio.write_crs("EPSG:4326", inplace=True)
#         da1.rio.write_nodata(-9999, encoded=True, inplace=True)
#         da1.rio.to_raster(out_file,
#                           driver='COG', dtype='float32',
#                           num_threads='all_cpus', BIGTIFF='IF_SAFER')
print(1)


#%% deforestation (agb) (old)
print(0)
# yrs = list(range(2014, 2022))
# file_lst = []
# for iyr in yrs:
#     in_file = f"global_032_y{iyr}_carbon_estimated_mosaic_filled.tif"
#     da0 = rioxarray.open_rasterio(in_file)[0,:,:]
#     in_file = f"../activities_data/gcf_1km_p_{iyr}.tif"
#     da_act0 = rioxarray.open_rasterio(in_file)[0,:,:]
#     da_act0['y'] = da0.y
#     da_act0['x'] = da0.x
#
#     iyr1 = iyr-1
#     if iyr1 < 2014:
#         iyr1 = 2014
#     in_file = f"global_032_y{iyr1}_carbon_estimated_mosaic_filled.tif"
#     da1 = rioxarray.open_rasterio(in_file)[0,:,:]
#     da1['y'] = da0.y
#     da1['x'] = da0.x
#     in_file = f"../activities_data/gcf_1km_p_{iyr1}.tif"
#     da_act1 = rioxarray.open_rasterio(in_file)[0,:,:]
#     da_act1['y'] = da0.y
#     da_act1['x'] = da0.x
#
#     da2 = xr.where(da_act1>0, da0, xr.concat([da0, da1], dim='band').max(dim='band'))
#     pix_carb = da2 * da_area.values * 1e-6  # in Tg
#     da_defor = da_act0 * pix_carb.values
#
#     out_file = f"global_034_y{iyr}_deforestation_emission_inTg.tif"
#     da_defor.rio.write_crs("EPSG:4326", inplace=True)
#     da_defor.rio.write_nodata(-9999, encoded=True, inplace=True)
#     da_defor.rio.to_raster(out_file,
#                       driver='COG', dtype='float32',
#                       num_threads='all_cpus', BIGTIFF='IF_SAFER')
#     file_lst.append(out_file)
#
# in_fname = 'merge_list.txt'
# with open(in_fname, 'w') as f:
#     f.writelines("%s\n" % i for i in file_lst)
# rt.build_stack_vrt(in_fname, "global_034_deforestation_emission_inTg_2014_2021.vrt")
print(1)


#%% New deforestation emission (in CO2)
print('deforestation emmission')

# yrs = list(range(2014, 2022))
# file_lst = []
# for iyr in yrs:
#     in_file = f"ctrees_global_{iyr}_TLC.tif"
#     da0 = rioxarray.open_rasterio(in_file)[0,:,:]
#     da0['y'] = da_area.y
#     da0['x'] = da_area.x
#     in_file = f"../activities_data/gcf_1km_p_{iyr}.tif"
#     da_act0 = rioxarray.open_rasterio(in_file)[0,:,:]
#     da_act0['y'] = da_area.y
#     da_act0['x'] = da_area.x
#
#     iyr1 = iyr-1
#     if iyr1 < 2014:
#         iyr1 = 2014
#     in_file = f"ctrees_global_{iyr1}_TLC.tif"
#     da1 = rioxarray.open_rasterio(in_file)[0,:,:]
#     da1['y'] = da_area.y
#     da1['x'] = da_area.x
#     in_file = f"../activities_data/gcf_1km_p_{iyr1}.tif"
#     da_act1 = rioxarray.open_rasterio(in_file)[0,:,:]
#     da_act1['y'] = da_area.y
#     da_act1['x'] = da_area.x
#
#     da2 = xr.where(da_act1>0, da0, xr.concat([da0, da1], dim='band').max(dim='band'))
#     pix_carb = da2 * da_area.values * 1  # in Mg
#
#     fnf_ratio = xr.open_rasterio("../activities_data/Ro_f_nf.tif")[0,:,:]
#     fnf_ratio = fnf_ratio.where((fnf_ratio>=1), 1)
#     fnf_ratio = fnf_ratio.where((fnf_ratio<10), 10)
#     vcf = xr.open_rasterio(f"../activities_data/globle_fc_{iyr}_1km.tif")[0,:,:] * 0.01
#     fnf_ratio['y'] = da_area.y
#     fnf_ratio['x'] = da_area.x
#     vcf['y'] = da_area.y
#     vcf['x'] = da_area.x
#     carb_f = pix_carb / (vcf.values + (1 - vcf.values) / fnf_ratio.values)
#     carb_nf = pix_carb / (vcf.values * fnf_ratio.values + (1 - vcf.values))
#
#     # da_defor0 = da_act0 * pix_carb.values
#     # da_defor0 = da_defor0.where(da2>-1, -9999)
#     da_defor = da_act0 * carb_f.values
#     da_defor = da_defor.where(da2>-1, -9999)
#
#     # da_defor = da_defor - da_defor0
#
#     out_file = f"ctrees_global_{iyr}_deforestation_emissions.tif"
#     da_defor.rio.write_crs("EPSG:4326", inplace=True)
#     da_defor.rio.write_nodata(-9999, encoded=True, inplace=True)
#     da_defor.rio.to_raster(out_file,
#                       driver='COG', dtype='float32',
#                       num_threads='all_cpus', BIGTIFF='IF_SAFER')
#     file_lst.append(out_file)

print(1)


#%% New fire emission (in CO2)
print('fire emmission')

# yrs = list(range(2014, 2022))
# file_lst = []
# for iyr in yrs:
#     in_file = f"ctrees_global_{iyr}_TLC.tif"
#     da0 = rioxarray.open_rasterio(in_file)[0,:,:]
#     da0['y'] = da_area.y
#     da0['x'] = da_area.x
#
#     da2 = xr.open_rasterio(f"../activities_data/firefores_1km_p_{iyr}.tif")
#     da3 = xr.open_rasterio(f"../activities_data/firenonfores_1km_p_{iyr}.tif")
#     da2['y'] = da_area.y
#     da2['x'] = da_area.x
#     da3['y'] = da_area.y
#     da3['x'] = da_area.x
#
#     pix_carb = da0 * da_area.values  # in Mg
#
#     fnf_ratio = xr.open_rasterio("../activities_data/Ro_f_nf.tif")[0,:,:]
#     fnf_ratio = fnf_ratio.where((fnf_ratio>=1), 1)
#     fnf_ratio = fnf_ratio.where((fnf_ratio<10), 10)
#     vcf = xr.open_rasterio(f"../activities_data/globle_fc_{iyr}_1km.tif")[0,:,:] * 0.01
#     fnf_ratio['y'] = da_area.y
#     fnf_ratio['x'] = da_area.x
#     vcf['y'] = da_area.y
#     vcf['x'] = da_area.x
#
#     print(pix_carb.shape)
#     print(vcf.shape)
#     print(fnf_ratio.shape)
#
#     carb_f = pix_carb / (vcf.values + (1 - vcf.values) / fnf_ratio.values)
#     carb_nf = pix_carb / (vcf.values * fnf_ratio.values + (1 - vcf.values))
#     da2 = da2 * carb_f.values * 0.3
#     da3 = da3 * carb_nf.values * 0.3
#     da_fire = da2 + da3.values
#     da_fire = da_fire.where(da0>-1, -9999)
#
#     out_file = f"ctrees_global_{iyr}_fire_emissions.tif"
#     da_fire.rio.write_crs("EPSG:4326", inplace=True)
#     da_fire.rio.write_nodata(-9999, encoded=True, inplace=True)
#     da_fire.rio.to_raster(out_file,
#                       driver='COG', dtype='float32',
#                       num_threads='all_cpus', BIGTIFF='IF_SAFER')
#     file_lst.append(out_file)
print(1)


#%% New degradation emission (in CO2)
print('degradation emmission')

# yrs = list(range(2014, 2022))
# file_lst = []
# for iyr in yrs:
#     in_file = f"ctrees_global_{iyr}_TLC.tif"
#     da0 = rioxarray.open_rasterio(in_file)[0,:,:]
#     da0['y'] = da_area.y
#     da0['x'] = da_area.x
#
#     da1 = xr.open_rasterio(f"../activities_data/degradation_1km_p{iyr}.tif")
#     da1['y'] = da_area.y
#     da1['x'] = da_area.x
#     pix_carb = da0 * da_area.values   # in Mg
#
#
#     fnf_ratio = xr.open_rasterio("../activities_data/Ro_f_nf.tif")[0,:,:]
#     fnf_ratio = fnf_ratio.where((fnf_ratio>=1), 1)
#     fnf_ratio = fnf_ratio.where((fnf_ratio<10), 10)
#     vcf = xr.open_rasterio(f"../activities_data/globle_fc_{iyr}_1km.tif")[0,:,:] * 0.01
#     fnf_ratio['y'] = da_area.y
#     fnf_ratio['x'] = da_area.x
#     vcf['y'] = da_area.y
#     vcf['x'] = da_area.x
#     carb_f = pix_carb / (vcf.values + (1 - vcf.values) / fnf_ratio.values)
#     carb_nf = pix_carb / (vcf.values * fnf_ratio.values + (1 - vcf.values))
#
#
#     # da_degrad1 = da1 * pix_carb.values * 0.075
#     da_degrad1 = da1 * carb_f.values * 0.15
#     da_degrad1 = da_degrad1.where(da_degrad1>0, 0)
#
#     age = xr.open_rasterio(f"../activities_data/forest_edge_age_1km_p{iyr}.tif")
#     fraction = xr.open_rasterio(f"../activities_data/forest_dege_class_1km_p{iyr}.tif")
#     age['y'] = da_area.y
#     age['x'] = da_area.x
#     fraction['y'] = da_area.y
#     fraction['x'] = da_area.x
#     da1 = da1.where(da1>0, 0)
#     bins = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 15, 26, np.inf]
#     new_vals = [0.233, 0.069, 0.033, 0.019, 0.013,
#                 0.009, 0.007, 0.005, 0.004, 0.003,
#                 0.002, 0.001, 0.]
#     new_ef = reclassify(age[0,:,:], bins, new_vals)
#     # da_degrad2 = fraction * pix_carb.values * new_ef.values
#     da_degrad2 = fraction * carb_f.values * new_ef.values
#     da_degrad2 = da_degrad2.where(da_degrad2>0, 0)
#
#     da_degrad = da_degrad1 + da_degrad2.values
#     da_degrad = da_degrad.where(da0>-1, -9999)
#
#     out_file = f"ctrees_global_{iyr}_degradation_emissions.tif"
#     da_degrad.rio.write_crs("EPSG:4326", inplace=True)
#     da_degrad.rio.write_nodata(-9999, encoded=True, inplace=True)
#     da_degrad.rio.to_raster(out_file,
#                       driver='COG', dtype='float32',
#                       num_threads='all_cpus', BIGTIFF='IF_SAFER')
#     file_lst.append(out_file)

print(1)


#%% New AGB (in CO2) with err
print('agb errors')

# y_cat = ['target', ]
# out_name = "global_029_kmeans_gedicesat2_noyx_0909"
# path_tfrecord_prefix = f"global_028_global_rs_agb_training/new_tfrecords_training"
# train_prefix = "global_029_kmeans_gedicesat2_noyx_0909_err_034"
# os.makedirs(f"{train_prefix}/", exist_ok=True)
#
# df = dd.read_csv(f"{path_tfrecord_prefix}_i*.csv").compute()
# idx = df.loc[:, 'X45'] >= 0  # kmeans cluster
# X = df.loc[:, 'X1':'X46'].values  # no yx locations
# estimators = [
#     ("scale", StandardScaler()),
#     ("impute", SimpleImputer()),
#     # ("pca", MiniBatchSparsePCA(n_jobs=-1)),
# ]
# pipe0 = Pipeline(estimators)
# pipe0.fit(X)
# pickle.dump([pipe0, ], open(f"{train_prefix}_x_preprocessing_mdl.pkl", "wb"))
# x_prep_lst = pickle.load(open(f"{train_prefix}_x_preprocessing_mdl.pkl", "rb"))
# pipe0 = x_prep_lst[0]
# X_new0 = pipe0.transform(X)
# print(X.shape)
#
# cases = [0, ]
#
# # for icase in cases[:1]:
# icase = 0
# start = time.time()
# y = df.loc[:, [y_cat[icase]]].values
# X_new = X_new0[idx, :]
# y = y[idx, :]
# cluster = df.loc[:, 'X45'].values
# cluster = cluster[idx]
# model_lst = []
# k_lst = []
# y0_lst = []
# yhat_lst = []
# for k in range(121):
#     out_prefix = f"{train_prefix}_model_{icase}_kmeans{k}"
#     idx1 = cluster==k
#     if np.sum(idx1) > 2000:
#         print(f"cluster: {k}")
#         model_regress, y0, yhat, X_train, y_train, X_test = \
#             data_train_lgbbc(X_new[idx1,:], y[idx1,:], outname=f"{out_prefix}_{icase}",
#                              show_plot=False,
#                              )
#         y0_lst.append(y0)
#         yhat_lst.append(yhat)
#         model_lst.append(model_regress)
#         k_lst.append(k)
# y_test = np.concatenate(y0_lst, axis=0)
# y_pred = np.concatenate(yhat_lst, axis=0)
#
# df = pd.DataFrame({'Measured': y_test.ravel(), 'Predicted': y_pred.ravel()})
# df['Residual'] = df['Predicted'] - df['Measured']
# ybins = pd.qcut(df['Predicted'], 10)
# df['y_bins'] = ybins
# df2 = df[df.isnull().sum(axis=1) < 1]
# df_group = df2.groupby('y_bins').agg({'Residual': np.var, 'Predicted': np.mean})
# y0 = np.sqrt(df_group["Residual"]) / df_group["Predicted"].values
# x0 = df_group["Predicted"]
#
#
# def func(x, a, b, c):
#     # return a * x ** b + c
#     return a * x ** b + c
#
#
# popt, pcov = curve_fit(func, x0, y0, p0=[1, 1, 10], bounds=([0, -5, 0], [25, 5, 200]))
# fig, ax = plt.subplots(figsize=(8, 4))
# plt.plot(x0, y0, 'o', label='data')
# plt.plot(x0, func(x0, *popt), '--',
#          label='fit: a=%5.3f, b=%5.3f, c=%5.3f' % tuple(popt))
# plt.xlabel('x')
# plt.ylabel('y')
# plt.legend()
# plt.savefig(f"{train_prefix}_model_{icase}_kmeans_all_mse_uncert1", dpi=300, bbox_inches='tight')
# plt.close(fig)
# print(f'pixel error est. done. time ({time.time() - start})')
#
#
# class ModelUncert1:
#     """
#     Curve fitting with 1-D input data
#     """
#     def __init__(self, model, params):
#         self.model = model
#         self.params = params
#
#     def meta_model_predict(self, X):
#         X2 = X.ravel() / (44/12) * 2
#         X2[(X2<=1e-2) & (X2>-999)] = 1e-2
#         y_hat = self.model(X2, *self.params) * X2 * (44/12) / 2
#         y_hat[X.ravel()<-999] = -9999
#         del X
#         del X2
#         return y_hat[:, None]
#
#
# # predictions
# start = time.time()
# model1 = ModelUncert1(func, popt)
# outname = "global_034_uncert_ratio.pkl"
# pickle.dump(
#     [model1], open(outname, "wb")
# )
# model1,  = pickle.load(
#     open(outname, "rb")
# )
# # model1 = ModelUncert1(func, [1.731, -0.347, 0])
#
# file_pred = ['TLC', 'BGB', 'AGB']
# for ifile in file_pred:
#     print(ifile)
#     for iyr in range(2014, 2022):
#         path_tif = f"ctrees_global_{iyr}_{ifile}.tif"
#         da_mask = rioxarray.open_rasterio(path_tif, lock=False)
#
#         chunk_size = 3000
#         ij_lst = [(i, j) for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))
#                   for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))]
#         print(ij_lst)
#
#         out_prefix = f"{train_prefix}_model_{ifile}/model_prediction_y{iyr}"
#         os.makedirs(f"{train_prefix}_model_{ifile}", exist_ok=True)
#
#         mask_band = 0
#         bands = [0]
#         Parallel(n_jobs=100, )(
#             delayed(data_xgb_prediction)(
#                 ij,
#                 chunk_size,
#                 path_tif,
#                 model1,
#                 xprep_model=None,
#                 yprep_model=None,
#                 bands=bands,
#                 mask_band=mask_band,
#                 nbands_out=1,
#                 patchsize=(1, 1),
#                 strides=(1, 1),
#                 useXY=False,
#                 scale=1,
#                 out_type=np.float32,
#                 out_name=f"{out_prefix}"
#             ) for ij in tqdm(ij_lst, desc='Main'))
#
#         # for ij in ij_lst:
#         #     data_xgb_prediction(
#         #         ij,
#         #         chunk_size,
#         #         path_tif,
#         #         model1,
#         #         xprep_model = None,
#         #         yprep_model = None,
#         #         bands = bands,
#         #         mask_band = mask_band,
#         #         nbands_out = 1,
#         #         patchsize = (1, 1),
#         #         strides = (1, 1),
#         #         useXY = False,
#         #         scale = 1,
#         #         out_type = np.float32,
#         #         out_name = f"{out_prefix}"
#         #     )
#
#         out_file = f"ctrees_global_{iyr}_{ifile}_err.vrt"
#         flist = f'{out_prefix}*.tif'
#         in_files = glob.glob(flist)
#         build_vrt_mosaic(in_files, out_file)
#
#         cog_file = out_file.replace(".vrt", ".tif")
#         cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
#                f"-co PREDICTOR=2 -co NUM_THREADS=16"
#         os.system(cmmd)
print(1)


#%% Emission errors
print('deforestation emission error')

# file_pred = ['deforestation', 'fire', 'degradation']
# for ifile in file_pred:
#     for iyr in range(2014, 2022):
#         in_file = f"ctrees_global_{iyr}_TLC.tif"
#         da0 = rioxarray.open_rasterio(in_file)[0, :, :]
#         da0['y'] = da_area.y
#         da0['x'] = da_area.x
#         in_file = f"ctrees_global_{iyr}_TLC_err.tif"
#         da0_err = rioxarray.open_rasterio(in_file)[0, :, :]
#         da0_err['y'] = da_area.y
#         da0_err['x'] = da_area.x
#         in_file = f"ctrees_global_{iyr}_{ifile}_emissions.tif"
#         da0_em = rioxarray.open_rasterio(in_file)[0, :, :]
#         da0_em['y'] = da_area.y
#         da0_em['x'] = da_area.x
#
#         da_err = da0_em * np.sqrt((da0_err/(da0+1))**2 + 0.1**2 + 0.15**2)
#         da_err = da_err.where((da0 >= 0) & (da0_em >= 0), -9999)
#
#         out_file = f"ctrees_global_{iyr}_{ifile}_emissions_err.tif"
#         da_err.rio.write_crs("EPSG:4326", inplace=True)
#         da_err.rio.write_nodata(-9999, encoded=True, inplace=True)
#         da_err.rio.to_raster(out_file,
#                              driver='COG', dtype='float32',
#                              num_threads='all_cpus', BIGTIFF='IF_SAFER')

print(1)


#%% create LC-based AGB/BGB/TLC
print(0)
lc_cls = ['forest','wetland','mangrove','shrub','grassland','cropland']
file_pred = ['AGB','BGB','TLC']
# for ilc in lc_cls:
#     for ifile in range(2, 3):
#         for iyr in range(2014, 2022):
#             in_file = f"ctrees_global_{iyr}_{file_pred[ifile]}.tif"
#             da0 = rioxarray.open_rasterio(in_file)[0, :, :]
#             da0['y'] = da_area.y
#             da0['x'] = da_area.x
#             ratio_file = f"../activities_data/newglobal_{ilc}_1km_ratiratio.tif"
#             da1 = rioxarray.open_rasterio(ratio_file)[0, :, :]
#             da1['y'] = da_area.y
#             da1['x'] = da_area.x
#
#             da2 = da0 * da_area.values * da1.values
#             da2 = da2.where(da0 > -1, -9999)
#
#             out_file = f"ctrees_global_{ilc}_{iyr}_{file_pred[ifile]}_inMg.tif"
#             da2.rio.write_crs("EPSG:4326", inplace=True)
#             da2.rio.write_nodata(-9999, encoded=True, inplace=True)
#             da2.rio.to_raster(out_file,
#                               driver='COG', dtype='float32',
#                               num_threads='all_cpus', BIGTIFF='IF_SAFER')
# print(1)

# for ifile in range(2, 3):
#     for iyr in range(2014, 2022):
#         in_file = f"ctrees_global_forest_{iyr}_{file_pred[ifile]}_inMg.tif"
#         da0 = rioxarray.open_rasterio(in_file)[0, :, :]
#         da0['y'] = da_area.y
#         da0['x'] = da_area.x
#         in_file = f"ctrees_global_mangrove_{iyr}_{file_pred[ifile]}_inMg.tif"
#         da1 = rioxarray.open_rasterio(in_file)[0, :, :]
#         da1['y'] = da_area.y
#         da1['x'] = da_area.x
#
#         da2 = da0 + da1.values
#         da2 = da2.where(da0 > -1, -9999)
#
#         out_file = f"ctrees_global_forestmangrove_{iyr}_{file_pred[ifile]}_inMg.tif"
#         da2.rio.write_crs("EPSG:4326", inplace=True)
#         da2.rio.write_nodata(-9999, encoded=True, inplace=True)
#         da2.rio.to_raster(out_file,
#                           driver='COG', dtype='float32',
#                           num_threads='all_cpus', BIGTIFF='IF_SAFER')
#
#
#         in_file = f"ctrees_global_grassland_{iyr}_{file_pred[ifile]}_inMg.tif"
#         da0 = rioxarray.open_rasterio(in_file)[0, :, :]
#         da0['y'] = da_area.y
#         da0['x'] = da_area.x
#         in_file = f"ctrees_global_shrub_{iyr}_{file_pred[ifile]}_inMg.tif"
#         da1 = rioxarray.open_rasterio(in_file)[0, :, :]
#         da1['y'] = da_area.y
#         da1['x'] = da_area.x
#
#         da2 = da0 + da1.values
#         da2 = da2.where(da0 > -1, -9999)
#
#         out_file = f"ctrees_global_shrubgrass_{iyr}_{file_pred[ifile]}_inMg.tif"
#         da2.rio.write_crs("EPSG:4326", inplace=True)
#         da2.rio.write_nodata(-9999, encoded=True, inplace=True)
#         da2.rio.to_raster(out_file,
#                           driver='COG', dtype='float32',
#                           num_threads='all_cpus', BIGTIFF='IF_SAFER')
print(1)


#%% create LC-based fire emissions
print(0)
# for iyr in range(2015, 2018):
#     in_file = f"ctrees_global_{iyr}_TLC.tif"
#     da0 = rioxarray.open_rasterio(in_file)[0,:,:]
#     da0['y'] = da_area.y
#     da0['x'] = da_area.x
#
#     da2 = xr.open_rasterio(f"../activities_data/firefores_1km_p_{iyr}.tif")
#     da3 = xr.open_rasterio(f"../activities_data/firenonfores_1km_p_{iyr}.tif")
#     da2 = da2.where(da2 > 0, 0)
#     da3 = da3.where(da3 > 0, 0)
#     da2['y'] = da_area.y
#     da2['x'] = da_area.x
#     da3['y'] = da_area.y
#     da3['x'] = da_area.x
#
#     pix_carb = da0 * da_area.values  # in Mg
#
#     fnf_ratio = xr.open_rasterio("../activities_data/Ro_f_nf.tif")[0,:,:]
#     fnf_ratio = fnf_ratio.where(fnf_ratio>=0, 100)
#     vcf = xr.open_rasterio(f"../activities_data/globle_fc_{iyr}_1km.tif")[0,:,:] * 0.01
#     vcf = vcf.where(vcf > 0, 0)
#     fnf_ratio['y'] = da_area.y
#     fnf_ratio['x'] = da_area.x
#     vcf['y'] = da_area.y
#     vcf['x'] = da_area.x
#
#     carb_f = pix_carb / (vcf.values + (1 - vcf.values) / fnf_ratio.values)
#     carb_nf = pix_carb / (vcf.values * fnf_ratio.values + (1 - vcf.values))
#     da_f = da2 * carb_f.values * 0.3
#     da_nf = da3 * carb_nf.values * 0.3
#     da_f = da_f.where(da0>-1, -9999)
#     da_nf = da_nf.where(da0>-1, -9999)
#     print(da_f.where(da_f>-9999).min())
#     print(da_nf.where(da_f>-9999).min())
#
#     out_file = f"ctrees_global_{iyr}_forest_fire_emissions.tif"
#     da_f.rio.write_crs("EPSG:4326", inplace=True)
#     da_f.rio.write_nodata(-9999, encoded=True, inplace=True)
#     da_f.rio.to_raster(out_file,
#                       driver='COG', dtype='float32',
#                        num_threads='all_cpus', BIGTIFF='IF_SAFER')
#
#
#     ws_ratio = xr.open_rasterio("../activities_data/ro_wetland_shrubgrass.tif")[0,:,:]
#     ws_ratio = ws_ratio.where(ws_ratio > 0, 0)
#     ws_ratio['y'] = da_area.y
#     ws_ratio['x'] = da_area.x
#     da_wp = xr.open_rasterio(f"../activities_data/ratio_wetland_nf_{iyr}.tif")[0,:,:]  # area fraction within NF fire
#     da_gsp = xr.open_rasterio(f"../activities_data/ratio_grassshrub_nf_{iyr}.tif")[0,:,:]
#     da_wp = da_wp.where(da_wp > 0, 0)
#     da_gsp = da_gsp.where(da_gsp > 0, 0)
#     da_wp['y'] = da_area.y
#     da_wp['x'] = da_area.x
#     da_gsp['y'] = da_area.y
#     da_gsp['x'] = da_area.x
#
#     da_gs_d = da_nf / (ws_ratio * da_wp + da_gsp)
#     da_gs = da_gs_d * da_gsp
#     da_w = da_gs_d * ws_ratio * da_wp
#     da_w = da_w.where(da0>-1, -9999)
#     da_gs = da_gs.where(da0>-1, -9999)
#
#     out_file = f"ctrees_global_{iyr}_wetland_fire_emissions.tif"
#     da_w.rio.write_crs("EPSG:4326", inplace=True)
#     da_w.rio.write_nodata(-9999, encoded=True, inplace=True)
#     da_w.rio.to_raster(out_file,
#                       driver='COG', dtype='float32',
#                        num_threads='all_cpus', BIGTIFF='IF_SAFER')
#
#     out_file = f"ctrees_global_{iyr}_shrubgrass_fire_emissions.tif"
#     da_gs.rio.write_crs("EPSG:4326", inplace=True)
#     da_gs.rio.write_nodata(-9999, encoded=True, inplace=True)
#     da_gs.rio.to_raster(out_file,
#                       driver='COG', dtype='float32',
#                        num_threads='all_cpus', BIGTIFF='IF_SAFER')

print(1)
