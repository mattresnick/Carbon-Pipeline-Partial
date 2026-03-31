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

#%% 10km areamat (in ha)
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


#%% carbon data smoothing
print('carbon smoothing')
# fnf_lc = rioxarray.open_rasterio("../activities_data/fnf_landcover.tif")[0,:,:]
# fnf_lc['y'] = da_area.y
# fnf_lc['x'] = da_area.x
#
# # for iyr in range(2020, 2021):
# #     da0 = rioxarray.open_rasterio(f'ctrees_global_real/ctrees_global_{iyr}_TLC_real.tif')[0, :, :]
# #     da0['y'] = da_area.y
# #     da0['x'] = da_area.x
# #     da1 = rioxarray.open_rasterio(f'ctrees_global_real/ctrees_global_{iyr+1}_TLC_real.tif')[0, :, :]
# #     da1['y'] = da_area.y
# #     da1['x'] = da_area.x
# #     # act_data = rioxarray.open_rasterio(f"../activities_data/gcf_1km_p_{iyr+1}.tif")[0,:,:]
# #     act_data = rioxarray.open_rasterio(f"../activities_data/Total_activites_p_{iyr+1}.tif")[0,:,:]
# #     act_data['y'] = da_area.y
# #     act_data['x'] = da_area.x
# #     diff = (da1-da0) / (da0+0.0001)
# #     # diff = xr.where((da0 <= 50/2*44/12) & (diff > 0.8) & (fnf_lc!=1), 1, diff)
# #     # diff = xr.where((da0 <= 100/2*44/12) & (diff > 0.4) & (fnf_lc==1), 0.4, diff)
# #     # diff = xr.where((da0 > 50/2*44/12) & (da0 <= 100/2*44/12) & (diff > 0.4), 0.4, diff)
# #     diff = xr.where((da0 <= 50/2*44/12) & (diff > 1), 1, diff)
# #     diff = xr.where((da0 > 50/2*44/12) & (da0 <= 100/2*44/12) & (diff > 0.5), 0.5, diff)
# #     diff = xr.where((da0 > 100/2*44/12) & (diff > 0.2), 0.2, diff)
# #     diff = xr.where((da0 > 200/2*44/12) & (diff > 0.1), 0.1, diff)
# #     diff = xr.where((da0 > 300/2*44/12) & (diff > 0.05), 0.05, diff)
# #     # # diff = xr.where((-diff < act_data) & (act_data>=0.05), -act_data, diff)
# #     # diff = xr.where((act_data < 0.05) & (da0 <= 50/2*44/12) & (diff < -0.8) & (fnf_lc!=1), -0.8, diff)
# #     # diff = xr.where((act_data < 0.05) & (da0 <= 100/2*44/12) & (diff < -0.4), -0.4, diff)
# #     diff = xr.where((act_data < 0.05) & (da0 <= 100/2*44/12) & (diff < -0.4), -0.4, diff)
# #     diff = xr.where((act_data < 0.05) & (da0 > 100/2*44/12) & (diff < -0.3), -0.3, diff)
# #     diff = xr.where((act_data < 0.05) & (da0 > 200/2*44/12) & (diff < -0.2), -0.2, diff)
# #     # diff = xr.where((act_data < 0.05) & (da0 > 100/2*44/12) & (diff < -0.2), -0.2, diff)
# #     # diff = xr.where((act_data < 0.05) & (da0 > 200/2*44/12) & (diff < -0.1), -0.1, diff)
# #     # diff = xr.where((act_data < 0.05) & (da0 > 300/2*44/12) & (diff < -0.05), -0.05, diff)
# #     da2 = da0 * diff + da0
# #     da2 = da2.where(da0>-1, -9999)
# #
# #     # out_file = f"ctrees_global_{iyr+1}_TLC_defor.tif"
# #     out_file = f"ctrees_global_{iyr+1}_TLC_temp.tif"
# #     da2.rio.write_crs("EPSG:4326", inplace=True)
# #     da2.rio.write_nodata(-9999, encoded=True, inplace=True)
# #     da2.rio.to_raster(out_file,
# #                       driver='COG', dtype='float32',
# #                       num_threads='all_cpus', BIGTIFF='IF_SAFER')
# #
# #
# # for iyr in range(2019, 2013, -1):
# #     print(iyr)
# #     da0 = rioxarray.open_rasterio(f'ctrees_global_real/ctrees_global_{iyr}_TLC_real.tif')[0, :, :]
# #     da0['y'] = da_area.y
# #     da0['x'] = da_area.x
# #     # da1 = rioxarray.open_rasterio(f'ctrees_global_{iyr+1}_TLC_defor.tif')[0, :, :]
# #     da1 = rioxarray.open_rasterio(f'ctrees_global_{iyr+1}_TLC.tif')[0, :, :]
# #     da1['y'] = da_area.y
# #     da1['x'] = da_area.x
# #     # act_data = rioxarray.open_rasterio(f"../activities_data/gcf_1km_p_{iyr+1}.tif")[0,:,:]
# #     act_data = rioxarray.open_rasterio(f"../activities_data/Total_activites_p_{iyr+1}.tif")[0,:,:]
# #     act_data['y'] = da_area.y
# #     act_data['x'] = da_area.x
# #     diff = (da1-da0) / (da0+0.0001)
# #     diff = xr.where((da0 <= 50/2*44/12) & (diff > 1), 1, diff)
# #     diff = xr.where((da0 > 50/2*44/12) & (da0 <= 100/2*44/12) & (diff > 0.5), 0.5, diff)
# #     diff = xr.where((da0 > 100/2*44/12) & (diff > 0.2), 0.2, diff)
# #     diff = xr.where((da0 > 200/2*44/12) & (diff > 0.1), 0.1, diff)
# #     diff = xr.where((da0 > 300/2*44/12) & (diff > 0.05), 0.05, diff)
# #     # diff = xr.where((-diff < act_data) & (act_data>=0.05), -act_data, diff)
# #
# #     # diff = xr.where((act_data < 0.05) & (diff < -0.2), -0.2, diff)
# #     diff = xr.where((act_data < 0.05) & (da0 <= 100 / 2 * 44 / 12) & (diff < -0.4), -0.4, diff)
# #     diff = xr.where((act_data < 0.05) & (da0 > 100 / 2 * 44 / 12) & (diff < -0.3), -0.3, diff)
# #     diff = xr.where((act_data < 0.05) & (da0 > 200 / 2 * 44 / 12) & (diff < -0.2), -0.2, diff)
# #
# #     # diff = xr.where((act_data < 0.05) & (da0 <= 50/2*44/12) & (diff < -0.8) & (fnf_lc!=1), -0.8, diff)
# #     # diff = xr.where((act_data < 0.05) & (da0 <= 100/2*44/12) & (diff < -0.4), -0.4, diff)
# #     # diff = xr.where((act_data < 0.05) & (da0 > 100/2*44/12) & (diff < -0.2), -0.2, diff)
# #     # diff = xr.where((act_data < 0.05) & (da0 > 200/2*44/12) & (diff < -0.1), -0.1, diff)
# #     # diff = xr.where((act_data < 0.05) & (da0 > 300/2*44/12) & (diff < -0.05), -0.05, diff)
# #     da2 = da1 / (diff+1)
# #     da2 = da2.where(da1>-1, -9999)
# #
# #     # out_file = f"ctrees_global_{iyr}_TLC_defor.tif"
# #     out_file = f"ctrees_global_{iyr}_TLC_temp.tif"
# #     da2.rio.write_crs("EPSG:4326", inplace=True)
# #     da2.rio.write_nodata(-9999, encoded=True, inplace=True)
# #     da2.rio.to_raster(out_file,
# #                       driver='COG', dtype='float32',
# #                       num_threads='all_cpus', BIGTIFF='IF_SAFER')
#
#
# for iyr in range(2014, 2022):
#     da1 = rioxarray.open_rasterio(f'ctrees_global_{iyr}_TLC_temp.tif')[0, :, :]
#     da1['y'] = da_area.y
#     da1['x'] = da_area.x
#     if iyr>2014:
#         da2 = rioxarray.open_rasterio(f'ctrees_global_{iyr-1}_TLC_temp.tif')[0, :, :]
#         da2['y'] = da_area.y
#         da2['x'] = da_area.x
#     else:
#         da2 = xr.full_like(da1, np.nan)
#         da2['y'] = da_area.y
#         da2['x'] = da_area.x
#     if iyr<2021:
#         da3 = rioxarray.open_rasterio(f'ctrees_global_{iyr+1}_TLC_temp.tif')[0, :, :]
#         da3['y'] = da_area.y
#         da3['x'] = da_area.x
#     else:
#         da3 = xr.full_like(da1, np.nan)
#         da3['y'] = da_area.y
#         da3['x'] = da_area.x
#     da_new = xr.concat([da1, da2, da3], dim='band').mean('band')
#     da_new = da_new.where(da1>-1, -9999)
#
#     out_file = f"ctrees_global_{iyr}_TLC.tif"
#     da_new.rio.write_crs("EPSG:4326", inplace=True)
#     da_new.rio.write_nodata(-9999, encoded=True, inplace=True)
#     da_new.rio.to_raster(out_file,
#                          driver='COG', dtype='float32',
#                          num_threads='all_cpus', BIGTIFF='IF_SAFER')

print(1)

#%% carbon time series
print(0)
# c_lst = []
# for iyr in range(2014, 2022):
#     da1 = rioxarray.open_rasterio(f'ctrees_global_{iyr}_TLC_temp.tif')[0, :, :]
#     da1['y'] = da_area.y
#     da1['x'] = da_area.x
#     pix_carb = da1 * da_area.values  # in Mg
#     c = pix_carb.where(pix_carb>0, 0).sum() * 1e-9   # in Pg
#     c_lst.append(c)
#
# plt.plot(np.arange(2014, 2022), c_lst, 'o-')
# plt.savefig('ctrees_global_co2_sum.png')
#
# print(0)
# c_lst = []
# for iyr in range(2014, 2022):
#     da1 = rioxarray.open_rasterio(f'ctrees_global_{iyr}_TLC.tif')[0, :, :]
#     da1['y'] = da_area.y
#     da1['x'] = da_area.x
#     pix_carb = da1 * da_area.values  # in Mg
#     c = pix_carb.where(pix_carb>0, 0).sum() * 1e-9   # in Pg
#     c_lst.append(c)
#
# plt.plot(np.arange(2014, 2022), c_lst, 'o-')
# plt.savefig('ctrees_global_co2_smooth.png')

print(1)

#%% create LC-based AGB/BGB/TLC
print(0)
# lc_cls = ['forest','wetland','mangrove','shrub','grassland','cropland']
# file_pred = ['AGB','BGB','TLC']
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
#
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




#%% deforestation emission (in CO2)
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
#
#     da_act0 = da_act0.where(da_act0<vcf, vcf)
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



#%% degradation emission (in CO2)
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
#     da1 = da1.where((da1<vcf) | np.isnan(da1), vcf)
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
#
#     fraction = fraction.where((fraction<vcf) | np.isnan(fraction), vcf)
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


#%% fire emission (in CO2)
print('fire emmission')

yrs = list(range(2014, 2022))
file_lst = []
for iyr in yrs:
    in_file = f"ctrees_global_{iyr}_TLC.tif"
    da0 = rioxarray.open_rasterio(in_file)[0,:,:]
    da0['y'] = da_area.y
    da0['x'] = da_area.x

    da2 = xr.open_rasterio(f"../activities_data/firefores_1km_p_{iyr}.tif")
    da3 = xr.open_rasterio(f"../activities_data/firenonfores_1km_p_{iyr}.tif")
    da2['y'] = da_area.y
    da2['x'] = da_area.x
    da3['y'] = da_area.y
    da3['x'] = da_area.x

    pix_carb = da0 * da_area.values  # in Mg

    fnf_ratio = xr.open_rasterio("../activities_data/Ro_f_nf.tif")[0,:,:]
    fnf_ratio = fnf_ratio.where((fnf_ratio>=1), 1)
    fnf_ratio = fnf_ratio.where((fnf_ratio<10), 10)
    vcf = xr.open_rasterio(f"../activities_data/globle_fc_{iyr}_1km.tif")[0,:,:] * 0.01
    fnf_ratio['y'] = da_area.y
    fnf_ratio['x'] = da_area.x
    vcf['y'] = da_area.y
    vcf['x'] = da_area.x

    print(pix_carb.shape)
    print(vcf.shape)
    print(fnf_ratio.shape)

    carb_f = pix_carb / (vcf.values + (1 - vcf.values) / fnf_ratio.values)
    carb_nf = pix_carb / (vcf.values * fnf_ratio.values + (1 - vcf.values))

    da2 = da2.where(da2<vcf, vcf)
    da3 = da3.where(da3<1-vcf, 1-vcf)
    da2 = da2 * carb_f.values * 0.3
    da3 = da3 * carb_nf.values * 0.3
    da_fire = da2 + da3.values
    da_fire = da_fire.where(da0>-1, -9999)

    out_file = f"ctrees_global_{iyr}_fire_emissions.tif"
    da_fire.rio.write_crs("EPSG:4326", inplace=True)
    da_fire.rio.write_nodata(-9999, encoded=True, inplace=True)
    da_fire.rio.to_raster(out_file,
                      driver='COG', dtype='float32',
                      num_threads='all_cpus', BIGTIFF='IF_SAFER')
    file_lst.append(out_file)
print(1)




#%% LC-based fire emissions
print(0)
for iyr in range(2015, 2022):
    in_file = f"ctrees_global_{iyr}_TLC.tif"
    da0 = rioxarray.open_rasterio(in_file)[0,:,:]
    da0['y'] = da_area.y
    da0['x'] = da_area.x

    da2 = xr.open_rasterio(f"../activities_data/firefores_1km_p_{iyr}.tif")
    da3 = xr.open_rasterio(f"../activities_data/firenonfores_1km_p_{iyr}.tif")
    da2 = da2.where(da2 > 0, 0)
    da3 = da3.where(da3 > 0, 0)
    da2['y'] = da_area.y
    da2['x'] = da_area.x
    da3['y'] = da_area.y
    da3['x'] = da_area.x

    pix_carb = da0 * da_area.values  # in Mg

    fnf_ratio = xr.open_rasterio("../activities_data/Ro_f_nf.tif")[0,:,:]
    fnf_ratio = fnf_ratio.where(fnf_ratio>=0, 100)
    vcf = xr.open_rasterio(f"../activities_data/globle_fc_{iyr}_1km.tif")[0,:,:] * 0.01
    vcf = vcf.where(vcf > 0, 0)
    fnf_ratio['y'] = da_area.y
    fnf_ratio['x'] = da_area.x
    vcf['y'] = da_area.y
    vcf['x'] = da_area.x

    carb_f = pix_carb / (vcf.values + (1 - vcf.values) / fnf_ratio.values)
    carb_nf = pix_carb / (vcf.values * fnf_ratio.values + (1 - vcf.values))

    da2 = da2.where(da2<vcf, vcf)
    da3 = da3.where(da3<1-vcf, 1-vcf)
    da_f = da2 * carb_f.values * 0.3
    da_nf = da3 * carb_nf.values * 0.3
    da_f = da_f.where(da0>-1, -9999)
    da_nf = da_nf.where(da0>-1, -9999)
    print(da_f.where(da_f>-9999).min())
    print(da_nf.where(da_f>-9999).min())

    out_file = f"ctrees_global_{iyr}_forest_fire_emissions.tif"
    da_f.rio.write_crs("EPSG:4326", inplace=True)
    da_f.rio.write_nodata(-9999, encoded=True, inplace=True)
    da_f.rio.to_raster(out_file,
                      driver='COG', dtype='float32',
                       num_threads='all_cpus', BIGTIFF='IF_SAFER')


    ws_ratio = xr.open_rasterio("../activities_data/ro_wetland_shrubgrass.tif")[0,:,:]
    ws_ratio = ws_ratio.where(ws_ratio > 0, 0)
    ws_ratio['y'] = da_area.y
    ws_ratio['x'] = da_area.x
    da_wp = xr.open_rasterio(f"../activities_data/ratio_wetland_nf_{iyr}.tif")[0,:,:]  # area fraction within NF fire
    da_gsp = xr.open_rasterio(f"../activities_data/ratio_grassshrub_nf_{iyr}.tif")[0,:,:]
    da_wp = da_wp.where(da_wp > 0, 0)
    da_gsp = da_gsp.where(da_gsp > 0, 0)
    da_wp['y'] = da_area.y
    da_wp['x'] = da_area.x
    da_gsp['y'] = da_area.y
    da_gsp['x'] = da_area.x

    da_gs_d = da_nf / (ws_ratio * da_wp + da_gsp)
    da_gs = da_gs_d * da_gsp
    da_w = da_gs_d * ws_ratio * da_wp
    da_w = da_w.where(da0>-1, -9999)
    da_gs = da_gs.where(da0>-1, -9999)

    out_file = f"ctrees_global_{iyr}_wetland_fire_emissions.tif"
    da_w.rio.write_crs("EPSG:4326", inplace=True)
    da_w.rio.write_nodata(-9999, encoded=True, inplace=True)
    da_w.rio.to_raster(out_file,
                      driver='COG', dtype='float32',
                       num_threads='all_cpus', BIGTIFF='IF_SAFER')

    out_file = f"ctrees_global_{iyr}_shrubgrass_fire_emissions.tif"
    da_gs.rio.write_crs("EPSG:4326", inplace=True)
    da_gs.rio.write_nodata(-9999, encoded=True, inplace=True)
    da_gs.rio.to_raster(out_file,
                      driver='COG', dtype='float32',
                       num_threads='all_cpus', BIGTIFF='IF_SAFER')

print(1)

#%% create C removal
print(0)
# for iyr in range(2015, 2022):
#     ishp = 0
#     defor_carb = rioxarray.open_rasterio(f"ctrees_global_{iyr}_deforestation_emissions.tif", chunks=True, lock=False)[0,:,:]
#     fire_carb = rioxarray.open_rasterio(f"ctrees_global_{iyr}_fire_emissions.tif", chunks=True, lock=False)[0,:,:]
#     degrad_carb = rioxarray.open_rasterio(f"ctrees_global_{iyr}_degradation_emissions.tif", chunks=True, lock=False)[0,:,:]
#     defor_carb['y'] = da_area.y
#     defor_carb['x'] = da_area.x
#     fire_carb['y'] = da_area.y
#     fire_carb['x'] = da_area.x
#     degrad_carb['y'] = da_area.y
#     degrad_carb['x'] = da_area.x
#     defor_carb = defor_carb.where(defor_carb > 0, 0)    # in Mg
#     fire_carb = fire_carb.where(fire_carb > 0, 0)
#     degrad_carb = degrad_carb.where(degrad_carb > 0, 0)
#
#     e_tot = degrad_carb + fire_carb + defor_carb
#
#     tlc0 = rioxarray.open_rasterio(f"ctrees_global_{iyr-1}_TLC.tif", chunks=True, lock=False)[0,:,:]
#     tlc0['y'] = da_area.y
#     tlc0['x'] = da_area.x
#     tlc = rioxarray.open_rasterio(f"ctrees_global_{iyr}_TLC.tif", chunks=True, lock=False)[0,:,:]
#     tlc['y'] = da_area.y
#     tlc['x'] = da_area.x
#     pix_carb0 = tlc0.where(tlc0 > 0, 0) * da_area   # in Mg
#     pix_carb = tlc.where(tlc > 0, 0) * da_area   # in Mg
#
#     s01 = -(pix_carb - pix_carb0 + e_tot)
#     s01 = s01.where(tlc >= 0, -9999)
#
#     out_file = f"ctrees_global_{iyr}_removal_inMg.tif"
#     s01.rio.write_crs("EPSG:4326", inplace=True)
#     s01.rio.write_nodata(-9999, encoded=True, inplace=True)
#     s01.rio.to_raster(out_file,
#                       driver='COG', dtype='float32',
#                       num_threads='all_cpus', BIGTIFF='IF_SAFER')
#
#
# lc_cls = ['forest', 'wetland', 'shrubgrass']
# lc_tlc = ['forestmangrove', 'wetland', 'shrubgrass']
# for iyr in range(2015, 2022):
#     ishp = 0
#
#     c_lst = []
#     for ilc in range(len(lc_cls)):
#         print(lc_cls[ilc])
#         tlc = rioxarray.open_rasterio(f"ctrees_global_{lc_tlc[ilc]}_{iyr}_TLC_inMg.tif", chunks=True, lock=False)[0,:,:]
#         tlc['y'] = da_area.y
#         tlc['x'] = da_area.x
#         pix_carb = tlc.where(tlc > 0, 0)
#         c_lst.append(pix_carb)
#
#     for ilc in range(len(lc_cls)):
#         if ilc == 0:
#             defor_carb = rioxarray.open_rasterio(f"ctrees_global_{iyr}_deforestation_emissions.tif", chunks=True, lock=False)[0,:,:]
#             degrad_carb = rioxarray.open_rasterio(f"ctrees_global_{iyr}_degradation_emissions.tif", chunks=True, lock=False)[0,:,:]
#             defor_carb['y'] = da_area.y
#             defor_carb['x'] = da_area.x
#             degrad_carb['y'] = da_area.y
#             degrad_carb['x'] = da_area.x
#             defor_carb = defor_carb.where(defor_carb > 0, 0)
#             degrad_carb = degrad_carb.where(degrad_carb > 0, 0)
#             c_lst.append(defor_carb)
#             c_lst.append(degrad_carb)
#         fire_carb = rioxarray.open_rasterio(f"ctrees_global_{iyr}_{lc_cls[ilc]}_fire_emissions.tif", chunks=True, lock=False)[0,:,:]
#         fire_carb['y'] = da_area.y
#         fire_carb['x'] = da_area.x
#         fire_carb = fire_carb.where(fire_carb > 0, 0)
#         c_lst.append(fire_carb)
#
#     c0_lst = []
#     for ilc in range(len(lc_cls)):
#         print(lc_cls[ilc])
#         tlc0 = rioxarray.open_rasterio(f"ctrees_global_{lc_tlc[ilc]}_{iyr - 1}_TLC_inMg.tif", chunks=True, lock=False)[
#                0, :, :]
#         tlc0['y'] = da_area.y
#         tlc0['x'] = da_area.x
#         pix_carb0 = tlc0.where(tlc0 > 0, 0)
#         c0_lst.append(pix_carb0)
#     c0 = xr.concat(c0_lst, dim='band').sum('band')
#
#     s01 = -(c_lst[0]+c_lst[1]+c_lst[2] - c0 + c_lst[3]+c_lst[4]+c_lst[5]+c_lst[6]+c_lst[7])
#
#     s01 = s01.where(tlc >= 0, -9999)
#
#     out_file = f"ctrees_global_{iyr}_naturalveg_removal_inMg.tif"
#     s01.rio.write_crs("EPSG:4326", inplace=True)
#     s01.rio.write_nodata(-9999, encoded=True, inplace=True)
#     s01.rio.to_raster(out_file,
#                       driver='COG', dtype='float32',
#                       num_threads='all_cpus', BIGTIFF='IF_SAFER')

print(1)


#%% Area country stats (updated LC country area stats)
print(0)

# country_shp = [
#     "../gadm36_shps/gadm36_0_1km.tif",
# ]
# country_csv = [
#     "../gadm36_shps/gadm36_0.csv",
# ]
# lc_cls = ['forest', 'wetland', 'shrubgrass']
# lc_tlc = ['forestmangrove', 'wetland', 'shrubgrass']
# for iyr in range(2019, 2020):
#     print(iyr)
#     ishp = 0
#     c_lst = []
#
#     forest_p = rioxarray.open_rasterio(f"../activities_data/global_forest_1km_p_2015.tif", chunks=True, lock=False)[0,:,:]
#     forest_p['y'] = da_area.y
#     forest_p['x'] = da_area.x
#     nforest_p = rioxarray.open_rasterio(f"../activities_data/global_nforest_1km_p_2015.tif", chunks=True, lock=False)[0,:,:]
#     nforest_p['y'] = da_area.y
#     nforest_p['x'] = da_area.x
#     wetland_p = rioxarray.open_rasterio(f"../activities_data/global_wetland_1km_p.tif", chunks=True, lock=False)[0,:,:]
#     wetland_p['y'] = da_area.y
#     wetland_p['x'] = da_area.x
#     forest_p = forest_p - wetland_p
#     da0 = rioxarray.open_rasterio(f'ctrees_global_2020_TLC.tif')[0, :, :]
#     da0['y'] = da_area.y
#     da0['x'] = da_area.x
#     forest_area = forest_p.where((forest_p > 0) & (da0 > 0), 0) * da_area  # in ha
#     nonforest_area = nforest_p.where((nforest_p > 0) & (da0 > 0), 0) * da_area  # in ha
#     wetland_area = wetland_p.where((wetland_p > 0) & (da0 > 0), 0) * nonforest_area  # in ha
#     c_lst.append(forest_area)
#     c_lst.append(wetland_area)
#     c_lst.append(nonforest_area)
#
#
#     country_arr = rioxarray.open_rasterio(country_shp[ishp])[0,:,:]
#     country_arr['y'] = da_area.y
#     country_arr['x'] = da_area.x
#     df0 = pd.read_csv(country_csv[ishp])
#
#     col_names = ['Country',
#                  'Forest Area (ha)',
#                  'Wetland Area (ha)',
#                  'Shrub/Grass Area (ha)',]
#     all0_lst = []
#     all1_lst = []
#     # f_area, nf_area, loss_area, tlc_f, tlc_w, tlc_nf, e_df, e_dg, e_ff, e_fw, e_nf, tlc_previous
#     for i in range(df0.shape[0]):
#         idx = df0.id.values[i]
#         print(idx)
#         area_sum = da_area.where(country_arr==idx, 0).sum()
#         if area_sum.values > 0:
#             aL = []
#             for c_i in c_lst:
#                 c0i = c_i.where(country_arr==idx, 0).sum(['y','x'])
#                 aL.append(c0i)
#             a0 = xr.concat(aL, dim='features').compute()
#
#             # output table
#             row0 = np.array([df0.NAME_0.values[i],])
#             row1 = a0.values
#             all0_lst.append(row0)
#             all1_lst.append(row1)
#
#     data0 = np.array(all0_lst)
#     data1 = np.array(all1_lst)
#
#     df0 = pd.DataFrame(data0, columns=col_names[:1])
#     df1 = pd.DataFrame(data1, columns=col_names[1:])
#     df = pd.concat([df0, df1], axis=1)
#     df.to_excel(f"gadm36_country_lcarea_stats_1km_0000.xlsx", encoding='UTF-8')

print(1)




#%% Carbon 2014 stats
print(0)


# country_shp = [
#     "../gadm36_shps/gadm36_0_1km.tif",
# ]
# country_csv = [
#     "../gadm36_shps/gadm36_0.csv",
# ]
# lc_cls = ['forest', 'wetland', 'shrubgrass']
# lc_tlc = ['forestmangrove', 'wetland', 'shrubgrass']
# for iyr in range(2014, 2015):
#     print(iyr)
#     ishp = 0
#     c_lst = []
#
#
#     for ilc in range(len(lc_cls)):
#         print(lc_cls[ilc])
#         tlc = rioxarray.open_rasterio(f"ctrees_global_{lc_tlc[ilc]}_{iyr}_TLC_inMg.tif", chunks=True, lock=False)[0,:,:]
#         tlc['y'] = da_area.y
#         tlc['x'] = da_area.x
#         pix_carb = tlc.where(tlc > 0, 0) / 10 ** 6  # in Tg
#         c_lst.append(pix_carb)
#
#
#     country_arr = rioxarray.open_rasterio(country_shp[ishp])[0,:,:]
#     country_arr['y'] = da_area.y
#     country_arr['x'] = da_area.x
#     df0 = pd.read_csv(country_csv[ishp])
#
#     col_names = ['Country',
#                  f'Forest C Yr-{iyr} (TgCO2)',
#                  f'Wetland C Yr-{iyr} (TgCO2)',
#                  f'Shrub/Grass C Yr-{iyr} (TgCO2)',]
#     all0_lst = []
#     all1_lst = []
#     # f_area, nf_area, loss_area, tlc_f, tlc_w, tlc_nf, e_df, e_dg, e_ff, e_fw, e_nf, tlc_previous
#     for i in range(df0.shape[0]):
#         idx = df0.id.values[i]
#         print(idx)
#         area_sum = da_area.where(country_arr==idx, 0).sum()
#         if area_sum.values > 0:
#             aL = []
#             for c_i in c_lst:
#                 c0i = c_i.where(country_arr==idx, 0).sum(['y','x'])
#                 aL.append(c0i)
#
#             a0 = xr.concat(aL, dim='features').compute()
#
#             # output table
#             row0 = np.array([df0.NAME_0.values[i],])
#             row1 = a0.values
#             all0_lst.append(row0)
#             all1_lst.append(row1)
#
#     data0 = np.array(all0_lst)
#     data1 = np.array(all1_lst)
#
#     df0 = pd.DataFrame(data0, columns=col_names[:1])
#     df1 = pd.DataFrame(data1, columns=col_names[1:])
#     df = pd.concat([df0, df1], axis=1)
#     df.to_excel(f"gadm36_country_lc_Conly_stats_1km_{iyr}.xlsx", encoding='UTF-8')

print(1)







#%% LC country stats
print(0)


# country_shp = [
#     "../gadm36_shps/gadm36_0_1km.tif",
# ]
# country_csv = [
#     "../gadm36_shps/gadm36_0.csv",
# ]
# lc_cls = ['forest', 'wetland', 'shrubgrass']
# lc_tlc = ['forestmangrove', 'wetland', 'shrubgrass']
# for iyr in range(2019, 2022):
#     print(iyr)
#     ishp = 0
#     c_lst = []
#
#     forest_p = rioxarray.open_rasterio(f"../activities_data/global_forest_1km_p_2015.tif", chunks=True, lock=False)[0,:,:]
#     forest_p['y'] = da_area.y
#     forest_p['x'] = da_area.x
#     nforest_p = rioxarray.open_rasterio(f"../activities_data/global_nforest_1km_p_2015.tif", chunks=True, lock=False)[0,:,:]
#     nforest_p['y'] = da_area.y
#     nforest_p['x'] = da_area.x
#     wetland_p = rioxarray.open_rasterio(f"../activities_data/global_wetland_1km_p.tif", chunks=True, lock=False)[0,:,:]
#     wetland_p['y'] = da_area.y
#     wetland_p['x'] = da_area.x
#     forest_p = forest_p - wetland_p
#     gcf_p = rioxarray.open_rasterio(f"../activities_data/gcf_1km_p_{iyr}.tif", chunks=True, lock=False)[0,:,:]
#     gcf_p['y'] = da_area.y
#     gcf_p['x'] = da_area.x
#     da0 = rioxarray.open_rasterio(f'ctrees_global_2020_TLC.tif')[0, :, :]
#     da0['y'] = da_area.y
#     da0['x'] = da_area.x
#     forest_area = forest_p.where((forest_p > 0) & (da0 > -1), 0) * da_area  # in ha
#     nonforest_area = nforest_p.where((nforest_p > 0) & (da0 > -1), 0) * da_area  # in ha
#     wetland_area = wetland_p.where((wetland_p > 0) & (da0 > -1), 0) * nonforest_area  # in ha
#     gcf_area = gcf_p.where(gcf_p > 0, 0) * da_area  # in ha
#     c_lst.append(forest_area)
#     c_lst.append(wetland_area)
#     c_lst.append(nonforest_area)
#     c_lst.append(gcf_area)
#
#     for ilc in range(len(lc_cls)):
#         print(lc_cls[ilc])
#         tlc = rioxarray.open_rasterio(f"ctrees_global_{lc_tlc[ilc]}_{iyr}_TLC_inMg.tif", chunks=True, lock=False)[0,:,:]
#         tlc['y'] = da_area.y
#         tlc['x'] = da_area.x
#         pix_carb = tlc.where(tlc > 0, 0) / 10 ** 6  # in Tg
#         c_lst.append(pix_carb)
#
#     for ilc in range(len(lc_cls)):
#         if ilc == 0:
#             defor_carb = rioxarray.open_rasterio(f"ctrees_global_{iyr}_deforestation_emissions.tif", chunks=True, lock=False)[0,:,:]
#             degrad_carb = rioxarray.open_rasterio(f"ctrees_global_{iyr}_degradation_emissions.tif", chunks=True, lock=False)[0,:,:]
#             defor_carb['y'] = da_area.y
#             defor_carb['x'] = da_area.x
#             degrad_carb['y'] = da_area.y
#             degrad_carb['x'] = da_area.x
#             defor_carb = defor_carb.where(defor_carb > 0, 0) * 1e-6   # in Tg
#             degrad_carb = degrad_carb.where(degrad_carb > 0, 0) * 1e-6
#             c_lst.append(defor_carb)
#             c_lst.append(degrad_carb)
#         fire_carb = rioxarray.open_rasterio(f"ctrees_global_{iyr}_{lc_cls[ilc]}_fire_emissions.tif", chunks=True, lock=False)[0,:,:]
#         fire_carb['y'] = da_area.y
#         fire_carb['x'] = da_area.x
#         fire_carb = fire_carb.where(fire_carb > 0, 0) * 1e-6    # in Tg
#         c_lst.append(fire_carb)
#
#
#     c0_lst = []
#     for ilc in range(len(lc_cls)):
#         print(lc_cls[ilc])
#         tlc0 = rioxarray.open_rasterio(f"ctrees_global_{lc_tlc[ilc]}_{iyr - 1}_TLC_inMg.tif", chunks=True, lock=False)[
#                0, :, :]
#         tlc0['y'] = da_area.y
#         tlc0['x'] = da_area.x
#         pix_carb0 = tlc0.where(tlc0 > 0, 0) / 10 ** 6  # in Tg
#         c0_lst.append(pix_carb0)
#     c0 = xr.concat(c0_lst, dim='band').sum('band')
#     c_lst.append(c0)
#
#
#     country_arr = rioxarray.open_rasterio(country_shp[ishp])[0,:,:]
#     country_arr['y'] = da_area.y
#     country_arr['x'] = da_area.x
#     df0 = pd.read_csv(country_csv[ishp])
#
#     col_names = ['Country',
#                  'Forest Area (ha)',
#                  'Wetland Area (ha)',
#                  'Shrub/Grass Area (ha)',
#                  f'Forest loss Yr-{iyr} (ha)',
#                  f'Forest C Yr-{iyr} (TgCO2)',
#                  f'Wetland C Yr-{iyr} (TgCO2)',
#                  f'Shrub/Grass C Yr-{iyr} (TgCO2)',
#                  f'Deforestation Emission Yr-{iyr} (TgCO2)',
#                  f'Degradation Emission Yr-{iyr} (TgCO2)',
#                  f'Forest Fire Emission Yr-{iyr} (TgCO2)',
#                  f'Wetland Fire Emission Yr-{iyr} (TgCO2)',
#                  f'Shrub/Grass Fire Emission Yr-{iyr} (TgCO2)',
#                  f'Removal Yr-{iyr} (TgCO2)']
#     all0_lst = []
#     all1_lst = []
#     # f_area, nf_area, loss_area, tlc_f, tlc_w, tlc_nf, e_df, e_dg, e_ff, e_fw, e_nf, tlc_previous
#     for i in range(df0.shape[0]):
#         idx = df0.id.values[i]
#         print(idx)
#         area_sum = da_area.where(country_arr==idx, 0).sum()
#         if area_sum.values > 0:
#             aL = []
#             for c_i in c_lst:
#                 c0i = c_i.where(country_arr==idx, 0).sum(['y','x'])
#                 aL.append(c0i)
#             s01 = -(aL[4]+aL[5]+aL[6] - aL[12] + aL[7]+aL[8]+aL[9]+aL[10]+aL[11])
#             aL = aL[:12] + [s01]
#
#             a0 = xr.concat(aL, dim='features').compute()
#
#             # output table
#             row0 = np.array([df0.NAME_0.values[i],])
#             row1 = a0.values
#             all0_lst.append(row0)
#             all1_lst.append(row1)
#
#     data0 = np.array(all0_lst)
#     data1 = np.array(all1_lst)
#
#     df0 = pd.DataFrame(data0, columns=col_names[:1])
#     df1 = pd.DataFrame(data1, columns=col_names[1:])
#     df = pd.concat([df0, df1], axis=1)
#     df.to_excel(f"gadm36_country_lc_stats_1km_{iyr}.xlsx", encoding='UTF-8')

print(1)





#%% LC state stats
print(0)


country_shp = [
    "../gadm36_shps/gadm36_1_1km.tif",
]
country_csv = [
    "../gadm36_shps/gadm36_1.csv",
]
lc_cls = ['forest', 'wetland', 'shrubgrass']
lc_tlc = ['forestmangrove', 'wetland', 'shrubgrass']
for iyr in range(2021, 2022):
    print(iyr)
    ishp = 0
    c_lst = []

    forest_p = rioxarray.open_rasterio(f"../activities_data/global_forest_1km_p_2015.tif")[0,:,:]
    forest_p['y'] = da_area.y
    forest_p['x'] = da_area.x
    nforest_p = rioxarray.open_rasterio(f"../activities_data/global_nforest_1km_p_2015.tif")[0,:,:]
    nforest_p['y'] = da_area.y
    nforest_p['x'] = da_area.x
    wetland_p = rioxarray.open_rasterio(f"../activities_data/global_wetland_1km_p.tif")[0,:,:]
    wetland_p['y'] = da_area.y
    wetland_p['x'] = da_area.x
    forest_p = forest_p - wetland_p
    da0 = rioxarray.open_rasterio(f'ctrees_global_2020_TLC.tif')[0, :, :]
    da0['y'] = da_area.y
    da0['x'] = da_area.x
    forest_area = forest_p.where((forest_p > 0) & (da0 > 0), 0) * da_area  # in ha
    nonforest_area = nforest_p.where((nforest_p > 0) & (da0 > 0), 0) * da_area  # in ha
    wetland_area = wetland_p.where((wetland_p > 0) & (da0 > 0), 0) * nonforest_area  # in ha
    c_lst.append(forest_area)
    c_lst.append(wetland_area)
    c_lst.append(nonforest_area)
    gcf_p = rioxarray.open_rasterio(f"../activities_data/gcf_1km_p_{iyr}.tif")[0,:,:]
    gcf_p['y'] = da_area.y
    gcf_p['x'] = da_area.x
    gcf_area = gcf_p.where(gcf_p > 0, 0) * da_area  # in ha
    c_lst.append(gcf_area)

    for ilc in range(len(lc_cls)):
        print(lc_cls[ilc])
        tlc = rioxarray.open_rasterio(f"ctrees_global_{lc_tlc[ilc]}_{iyr}_TLC_inMg.tif")[0,:,:]
        tlc['y'] = da_area.y
        tlc['x'] = da_area.x
        pix_carb = tlc.where(tlc > 0, 0) / 10 ** 6  # in Tg
        c_lst.append(pix_carb)

    for ilc in range(len(lc_cls)):
        if ilc == 0:
            defor_carb = rioxarray.open_rasterio(f"ctrees_global_{iyr}_deforestation_emissions.tif")[0,:,:]
            degrad_carb = rioxarray.open_rasterio(f"ctrees_global_{iyr}_degradation_emissions.tif")[0,:,:]
            defor_carb['y'] = da_area.y
            defor_carb['x'] = da_area.x
            degrad_carb['y'] = da_area.y
            degrad_carb['x'] = da_area.x
            defor_carb = defor_carb.where(defor_carb > 0, 0) * 1e-6   # in Tg
            degrad_carb = degrad_carb.where(degrad_carb > 0, 0) * 1e-6
            c_lst.append(defor_carb)
            c_lst.append(degrad_carb)
        fire_carb = rioxarray.open_rasterio(f"ctrees_global_{iyr}_{lc_cls[ilc]}_fire_emissions.tif")[0,:,:]
        fire_carb['y'] = da_area.y
        fire_carb['x'] = da_area.x
        fire_carb = fire_carb.where(fire_carb > 0, 0) * 1e-6    # in Tg
        c_lst.append(fire_carb)


    c0_lst = []
    for ilc in range(len(lc_cls)):
        print(lc_cls[ilc])
        tlc0 = rioxarray.open_rasterio(f"ctrees_global_{lc_tlc[ilc]}_{iyr - 1}_TLC_inMg.tif")[
               0, :, :]
        tlc0['y'] = da_area.y
        tlc0['x'] = da_area.x
        pix_carb0 = tlc0.where(tlc0 > 0, 0) / 10 ** 6  # in Tg
        c0_lst.append(pix_carb0)
    c0 = xr.concat(c0_lst, dim='band').sum('band')
    c_lst.append(c0)


    country_arr = rioxarray.open_rasterio(country_shp[ishp])[0,:,:]
    country_arr['y'] = da_area.y
    country_arr['x'] = da_area.x
    df0 = pd.read_csv(country_csv[ishp])

    col_names = ['Country',
                 'State',
                 'Forest Area (ha)',
                 'Wetland Area (ha)',
                 'Shrub/Grass Area (ha)',
                 f'Forest loss Yr-{iyr} (ha)',
                 f'Forest C Yr-{iyr} (TgCO2)',
                 f'Wetland C Yr-{iyr} (TgCO2)',
                 f'Shrub/Grass C Yr-{iyr} (TgCO2)',
                 f'Deforestation Emission Yr-{iyr} (TgCO2)',
                 f'Degradation Emission Yr-{iyr} (TgCO2)',
                 f'Forest Fire Emission Yr-{iyr} (TgCO2)',
                 f'Wetland Fire Emission Yr-{iyr} (TgCO2)',
                 f'Shrub/Grass Fire Emission Yr-{iyr} (TgCO2)',
                 f'Removal Yr-{iyr} (TgCO2)']
    all0_lst = []
    all1_lst = []
    # f_area, nf_area, loss_area, tlc_f, tlc_w, tlc_nf, e_df, e_dg, e_ff, e_fw, e_nf, tlc_previous
    for i in range(df0.shape[0]):
        idx = df0.id.values[i]
        print(idx)
        area_sum = da_area.where(country_arr==idx, 0).sum()
        if area_sum.values > 0:
            aL = []
            for c_i in c_lst:
                c0i = c_i.where(country_arr==idx, 0).sum(['y','x'])
                aL.append(c0i)
            s01 = -(aL[4]+aL[5]+aL[6] - aL[12] + aL[7]+aL[8]+aL[9]+aL[10]+aL[11])
            aL = aL[:12] + [s01]

            a0 = xr.concat(aL, dim='features').compute()

            # output table
            row0 = np.array([df0.NAME_0.values[i],df0.NAME_1.values[i]])
            row1 = a0.values
            all0_lst.append(row0)
            all1_lst.append(row1)

    data0 = np.array(all0_lst)
    data1 = np.array(all1_lst)

    df0 = pd.DataFrame(data0, columns=col_names[:2])
    df1 = pd.DataFrame(data1, columns=col_names[2:])
    df = pd.concat([df0, df1], axis=1)
    df.to_excel(f"gadm36_state_lc_stats_1km_{iyr}.xlsx", encoding='UTF-8')

print(1)


