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


os.chdir("/work/yy/gedi_1km/new_dataset/activities_data/global_carbon10km")

#%% 10km areamat (in ha)
from pyproj import Proj

# def get_gridarea(lat_center, lon_center):
#     diff_x = np.diff(lon_center)
#     diff_y = np.diff(lat_center)
#     x_bounds = np.concatenate([
#         lon_center[0][None] - diff_x[0] / 2,
#         lon_center[:-1] + diff_x / 2,
#         lon_center[-1][None] + diff_x[-1] / 2,
#     ])
#     y_bounds = np.concatenate([
#         lat_center[0][None] - diff_y[0] / 2,
#         lat_center[:-1] + diff_y / 2,
#         lat_center[-1][None] + diff_y[-1] / 2,
#     ])
#     xv, yv = np.meshgrid(x_bounds, y_bounds, indexing='xy')
#
#     p = Proj('EPSG:6933', preserve_units=False)
#     x2, y2 = p(longitude=xv, latitude=yv)
#     diff_x2 = np.diff(x2, axis=1)
#     diff_y2 = np.diff(y2, axis=0)
#     grid_area = np.abs(diff_x2[:-1, :] * diff_y2[:, :-1])
#     return grid_area
#
#
# in_file = f"global_cd_CO2_2000_2021.tif"
# da0 = rioxarray.open_rasterio(in_file)
# grid_area = get_gridarea(da0.y.values, da0.x.values)  # unit in m^2
# da_area = xr.DataArray(grid_area * 1e-4, coords=(da0.y, da0.x), dims=['y', 'x'])  # unit in ha
print('area matrix done.')


#%% New deforestation emission (in CO2)
print('deforestation emmission')

# in_file = f"global_cd_CO2_2000_2021.tif"
# da0 = rioxarray.open_rasterio(in_file)[15:, :, :]
# da0['y'] = da_area.y
# da0['x'] = da_area.x
#
# yrs = list(range(2015, 2022))
# file_lst = []
# for iyr in yrs:
#     in_file = f"ctrees_deforestation_10km_p_{iyr}.tif"
#     da_act0 = rioxarray.open_rasterio(in_file)[0,:,:]
#     da_act0['y'] = da_area.y
#     da_act0['x'] = da_area.x
#
#     da0a = da0[iyr-2015, :, :]
#     iyr1 = iyr-1
#     if iyr1 < 2015:
#         iyr1 = 2015
#     da0b = da0[iyr1-2015, :, :]
#
#     in_file = f"ctrees_deforestation_10km_p_{iyr1}.tif"
#     da_act1 = rioxarray.open_rasterio(in_file)[0,:,:]
#     da_act1['y'] = da_area.y
#     da_act1['x'] = da_area.x
#
#     da2 = xr.where(da_act1>0, da0a, xr.concat([da0a, da0b], dim='band').max(dim='band'))
#     pix_carb = da2 * da_area.values * 1  # in Mg
#
#     da_defor = da_act0 * pix_carb.values
#     da_defor = da_defor.where(da2>-1, -9999)
#
#     out_file = f"output/global_10km_{iyr}_deforestation_emissions.tif"
#     da_defor.rio.write_crs("EPSG:4326", inplace=True)
#     da_defor.rio.write_nodata(-9999, encoded=True, inplace=True)
#     da_defor.rio.to_raster(out_file,
#                       driver='COG', dtype='float32',
#                       num_threads='all_cpus', BIGTIFF='IF_SAFER')
#     file_lst.append(out_file)

print(1)


#%% New fire emission (in CO2)
print('fire emmission')

# in_file = f"global_cd_CO2_2000_2021.tif"
# da00 = rioxarray.open_rasterio(in_file)[15:, :, :]
# da00['y'] = da_area.y
# da00['x'] = da_area.x
# vcf0 = xr.open_rasterio(f"globe_lc_vcf_10km_2000-2021.tif")[15:,:,:]
# vcf0['y'] = da_area.y
# vcf0['x'] = da_area.x
#
# yrs = list(range(2015, 2022))
# file_lst = []
# for iyr in yrs:
#     da0 = da00[iyr-2015, :, :]
#     vcf = vcf0[iyr-2015, :, :]
#
#     pix_carb = da0 * da_area.values  # in Mg
#
#     da2 = xr.open_rasterio(f"firefores_10km_p_{iyr}.tif")
#     da3 = xr.open_rasterio(f"firenonfores_10km_p_{iyr}.tif")
#     da2['y'] = da_area.y
#     da2['x'] = da_area.x
#     da3['y'] = da_area.y
#     da3['x'] = da_area.x
#
#     fnf_ratio = xr.open_rasterio("globe0061_fnfro_1-10.tif")[0,:,:]
#     fnf_ratio = fnf_ratio.where((fnf_ratio>=1), 1)
#     fnf_ratio = fnf_ratio.where((fnf_ratio<10), 10)
#     fnf_ratio['y'] = da_area.y
#     fnf_ratio['x'] = da_area.x
#
#     carb_f = pix_carb / (vcf.values + (1 - vcf.values) / fnf_ratio.values)
#     carb_nf = pix_carb / (vcf.values * fnf_ratio.values + (1 - vcf.values))
#     da2 = da2 * carb_f.values * 0.3
#     da3 = da3 * carb_nf.values * 0.3
#     # da_fire = da2 + da3.values
#     # da_fire = da_fire.where(da0>-1, -9999)
#     da2=da2.where(da0>-1, -9999)
#     da3 = da3.where(da0 > -1, -9999)
#
#     out_file = f"output/global_10km_{iyr}_ffire_emissions.tif"
#     da2.rio.write_crs("EPSG:4326", inplace=True)
#     da2.rio.write_nodata(-9999, encoded=True, inplace=True)
#     da2.rio.to_raster(out_file,
#                       driver='COG', dtype='float32',
#                       num_threads='all_cpus', BIGTIFF='IF_SAFER')
#     file_lst.append(out_file)
#
#     out_file1 = f"output/global_10km_{iyr}_nffire_emissions.tif"
#     da3.rio.write_crs("EPSG:4326", inplace=True)
#     da3.rio.write_nodata(-9999, encoded=True, inplace=True)
#     da3.rio.to_raster(out_file1,
#                       driver='COG', dtype='float32',
#                       num_threads='all_cpus', BIGTIFF='IF_SAFER')
#     file_lst.append(out_file1)
#
#     # out_file = f"output/global_10km_{iyr}_fire_emissions.tif"
#     # da_fire.rio.write_crs("EPSG:4326", inplace=True)
#     # da_fire.rio.write_nodata(-9999, encoded=True, inplace=True)
#     # da_fire.rio.to_raster(out_file,
#     #                   driver='COG', dtype='float32',
#     #                   num_threads='all_cpus', BIGTIFF='IF_SAFER')
#     # file_lst.append(out_file)
print(1)


#%% New degradation emission (in CO2)
print('degradation emmission')

# in_file = f"global_cd_CO2_2000_2021.tif"
# da00 = rioxarray.open_rasterio(in_file)[15:, :, :]
# da00['y'] = da_area.y
# da00['x'] = da_area.x
# vcf0 = xr.open_rasterio(f"globe_lc_vcf_10km_2000-2021.tif")[15:,:,:]
# vcf0['y'] = da_area.y
# vcf0['x'] = da_area.x
#
# yrs = list(range(2015, 2022))
# file_lst = []
# for iyr in yrs:
#     da0 = da00[iyr-2015, :, :]
#     vcf = vcf0[iyr-2015, :, :]
#     pix_carb = da0 * da_area.values   # in Mg
#
#     da1 = xr.open_rasterio(f"degradation_10km_p_{iyr}.tif")
#     da1['y'] = da_area.y
#     da1['x'] = da_area.x
#
#     fnf_ratio = xr.open_rasterio("globe0061_fnfro_1-10.tif")[0,:,:]
#     fnf_ratio = fnf_ratio.where((fnf_ratio>=1), 1)
#     fnf_ratio = fnf_ratio.where((fnf_ratio<10), 10)
#     fnf_ratio['y'] = da_area.y
#     fnf_ratio['x'] = da_area.x
#     carb_f = pix_carb / (vcf.values + (1 - vcf.values) / fnf_ratio.values)
#     carb_nf = pix_carb / (vcf.values * fnf_ratio.values + (1 - vcf.values))
#
#     # da_degrad1 = da1 * pix_carb.values * 0.075
#     da_degrad1 = da1 * carb_f.values * 0.15
#     da_degrad1 = da_degrad1.where(da_degrad1>0, 0)
#
#     age = xr.open_rasterio(f"forest_edge_age_10km_p{iyr}.tif")
#     fraction = xr.open_rasterio(f"forest_edge_class_10km_p{iyr}.tif")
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
#     out_file = f"output/global_10km_{iyr}_degradation_emissions.tif"
#     da_degrad.rio.write_crs("EPSG:4326", inplace=True)
#     da_degrad.rio.write_nodata(-9999, encoded=True, inplace=True)
#     da_degrad.rio.to_raster(out_file,
#                       driver='COG', dtype='float32',
#                       num_threads='all_cpus', BIGTIFF='IF_SAFER')
#     file_lst.append(out_file)

print(1)




#%% carbon data smoothing
print(0)
da_area = xr.open_rasterio("global_areamat.tif")[0,:,:].drop('band')

in_file = f"global_cd_CO2_2000_2021.tif"
pix_carb0 = rioxarray.open_rasterio(in_file)
pix_carb0['y'] = da_area.y
pix_carb0['x'] = da_area.x

c_lst = []
for iyr in range(2018, 2021):
    da0 = pix_carb0[iyr-2000, :, :]
    da1 = pix_carb0[iyr-1999, :, :]

    f1 = rioxarray.open_rasterio(f"ctrees_deforestation_10km_p_{iyr+1}.tif")[0,:,:]
    f2 = rioxarray.open_rasterio(f"degradation_10km_p_{iyr+1}.tif")[0,:,:]
    f3 = rioxarray.open_rasterio(f"firefores_10km_p_{iyr+1}.tif")[0,:,:]
    f4 = rioxarray.open_rasterio(f"firenonfores_10km_p_{iyr+1}.tif")[0,:,:]
    f1['y'] = da_area.y
    f1['x'] = da_area.x
    f2['y'] = da_area.y
    f2['x'] = da_area.x
    f3['y'] = da_area.y
    f3['x'] = da_area.x
    f4['y'] = da_area.y
    f4['x'] = da_area.x
    act_data = f1+f2+f3+f4
    diff = (da1-da0) / (da0+0.0001)
    diff = xr.where((da0 <= 50/2*44/12) & (diff > 1), 1, diff)
    diff = xr.where((da0 > 50/2*44/12) & (da0 <= 100/2*44/12) & (diff > 0.5), 0.5, diff)
    diff = xr.where((da0 > 100/2*44/12) & (diff > 0.2), 0.2, diff)
    diff = xr.where((da0 > 200/2*44/12) & (diff > 0.1), 0.1, diff)
    diff = xr.where((da0 > 300/2*44/12) & (diff > 0.05), 0.05, diff)
    diff = xr.where((act_data < 0.05) & (da0 <= 100/2*44/12) & (diff < -0.4), -0.4, diff)
    diff = xr.where((act_data < 0.05) & (da0 > 100/2*44/12) & (diff < -0.3), -0.3, diff)
    diff = xr.where((act_data < 0.05) & (da0 > 200/2*44/12) & (diff < -0.2), -0.2, diff)
    da2 = da0 * diff + da0
    # da2 = da2.where(da0>-1, -9999)
    c_lst.append(da2)
pix_carb1 = xr.concat(c_lst, dim='band')


pixc_lst = []
for iyr in range(2019, 2022):
    da1 = pix_carb1[iyr-2019, :, :]
    if iyr>2019:
        da2 = pix_carb1[iyr - 2020, :, :]
    else:
        da2 = xr.full_like(da1, np.nan)
    if iyr<2021:
        da3 = pix_carb1[iyr - 2018, :, :]
    else:
        da3 = xr.full_like(da1, np.nan)
    da_new = xr.concat([da1, da2, da3], dim='band').mean('band')
    # da_new = da_new.where(da1>-1, -9999)
    pixc_lst.append(da_new)
pix_carb = xr.concat(pixc_lst, dim='band')

print(1)

#%% create country stats
print(0)
da00 = pix_carb.copy()

# # in_file = f"global_cd_CO2_2000_2021.tif"
# # da00 = rioxarray.open_rasterio(in_file)[14:, :, :]
# # da00['y'] = da_area.y
# # da00['x'] = da_area.x
# area_f = xr.open_rasterio("gfc_cover2000_v17_forest_area_km2.tif")[0, :, :] * 100
# area_nfw = xr.open_rasterio("gfc_cover2000_v17_nonforest_woody_area_km2.tif")[0, :,
#            :] * 100
# area_f['y'] = da_area.y
# area_f['x'] = da_area.x
# area_nfw['y'] = da_area.y
# area_nfw['x'] = da_area.x
# vcf0 = xr.open_rasterio(f"globe_lc_vcf_10km_2000-2021.tif")[14:,:,:]
# vcf0['y'] = da_area.y
# vcf0['x'] = da_area.x
# # fnf_ratio = xr.open_rasterio("globe0061_fnfro_1-10.tif")[0,:,:]
# fnf_ratio = xr.open_rasterio("global_fnfro_v933b_10km_gfc.tif")[0,:,:]
# fnf_ratio = fnf_ratio.where((fnf_ratio>=1), 1)
# fnf_ratio = fnf_ratio.where((fnf_ratio<100), 100)
# fnf_ratio['y'] = da_area.y
# fnf_ratio['x'] = da_area.x
#
# country_shp = [
#     "../../gadm36_shps/gadm36_0_10km.tif",
# ]
# country_csv = [
#     "../../gadm36_shps/gadm36_0.csv",
# ]
# for iyr in range(2020, 2022):
#     ishp = 0
#     defor_carb = rioxarray.open_rasterio(f"output/global_10km_{iyr}_deforestation_emissions.tif")[0,:,:]
#     fire_carb = rioxarray.open_rasterio(f"output/global_10km_{iyr}_fire_emissions.tif")[0,:,:]
#     ffire_carb = rioxarray.open_rasterio(f"output/global_10km_{iyr}_ffire_emissions.tif")[0,:,:]
#     nffire_carb = rioxarray.open_rasterio(f"output/global_10km_{iyr}_nffire_emissions.tif")[0,:,:]
#     degrad_carb = rioxarray.open_rasterio(f"output/global_10km_{iyr}_degradation_emissions.tif")[0,:,:]
#     defor_carb['y'] = da_area.y
#     defor_carb['x'] = da_area.x
#     fire_carb['y'] = da_area.y
#     fire_carb['x'] = da_area.x
#     ffire_carb['y'] = da_area.y
#     ffire_carb['x'] = da_area.x
#     nffire_carb['y'] = da_area.y
#     nffire_carb['x'] = da_area.x
#     degrad_carb['y'] = da_area.y
#     degrad_carb['x'] = da_area.x
#     defor_carb = defor_carb.where(defor_carb > 0, 0) * 1e-6   # in Tg
#     fire_carb = fire_carb.where(fire_carb > 0, 0) * 1e-6
#     ffire_carb = ffire_carb.where(ffire_carb > 0, 0) * 1e-6
#     nffire_carb = nffire_carb.where(nffire_carb > 0, 0) * 1e-6
#     degrad_carb = degrad_carb.where(degrad_carb > 0, 0) * 1e-6
#
#     e_tot = degrad_carb + fire_carb + defor_carb
#     fe_tot = degrad_carb + ffire_carb + defor_carb
#
#     # tlc0 = da00[iyr-2014-1, :, :]
#     # tlc = da00[iyr-2014, :, :]
#     tlc0 = da00[iyr-2019-1, :, :]
#     tlc = da00[iyr-2019, :, :]
#     vcf = vcf0[iyr-2014, :, :]
#     pix_carb0 = tlc0.where(tlc0 > 0, 0) * da_area / 10 ** 6  # in Tg
#     pix_carb = tlc.where(tlc > 0, 0) * da_area / 10 ** 6  # in Tg
#
#     carb_f0 = pix_carb0 / (vcf + (1 - vcf) / fnf_ratio) * vcf
#     carb_f = pix_carb / (vcf + (1 - vcf) / fnf_ratio) * vcf
#     carb_nf = pix_carb / (vcf * fnf_ratio + (1 - vcf)) * (1 - vcf)
#
#     defor_frac = xr.open_rasterio(f"ctrees_deforestation_10km_p_{iyr}.tif")[0,:,:]
#     defor_frac['y'] = da_area.y
#     defor_frac['x'] = da_area.x
#     defor_area = defor_frac * da_area
#
#     country_arr = rioxarray.open_rasterio(country_shp[ishp])[0,:,:]
#     country_arr['y'] = da_area.y
#     country_arr['x'] = da_area.x
#     df0 = pd.read_csv(country_csv[ishp])
#
#     col_names = ['Country',
#                  'Forest Area (ha)', 'Nonforest Area (ha)', f'Forest loss Yr-{iyr} (ha)',
#                  f'Forest C Yr-{iyr} (TgCO2)',
#                  f'Nonforest C Yr-{iyr} (TgCO2)',
#                  f'Total C Yr-{iyr} (TgCO2)',
#                  f'Deforestation Emission Yr-{iyr} (TgCO2)',
#                  f'Degradation Emission Yr-{iyr} (TgCO2)',
#                  f'Forest Fire Emission Yr-{iyr} (TgCO2)',
#                  f'NonForest Fire Emission Yr-{iyr} (TgCO2)',
#                  f'Forest Removal Yr-{iyr} (TgCO2)',
#                  f'NonForest Removal Yr-{iyr} (TgCO2)',
#                  f'Total Removal Yr-{iyr} (TgCO2)'
# ]
#     all0_lst = []
#     all1_lst = []
#     for i in range(df0.shape[0]):
#         idx = df0.id.values[i]
#         print(idx)
#         area_sum = da_area.where(country_arr==idx, 0).sum()
#         if area_sum.values > 0:
#             c01a = pix_carb0.where(country_arr==idx, 0).sum(['y','x'])
#             c01 = pix_carb.where(country_arr==idx, 0).sum(['y','x'])
#             c02a = carb_f0.where(country_arr == idx, 0).sum(['y', 'x'])
#             c02 = carb_f.where(country_arr==idx, 0).sum(['y','x'])
#             c03 = carb_nf.where(country_arr==idx, 0).sum(['y','x'])
#
#             e01 = defor_carb.where(country_arr==idx, 0).sum(['y','x'])
#             e02 = degrad_carb.where(country_arr==idx, 0).sum(['y','x'])
#             e03 = fire_carb.where(country_arr==idx, 0).sum(['y','x'])
#             e03f = ffire_carb.where(country_arr == idx, 0).sum(['y', 'x'])
#             e03nf = nffire_carb.where(country_arr == idx, 0).sum(['y', 'x'])
#             s01 = -(c01 - c01a + e01+e02+e03)
#             s01f= -(c02 - c02a + e01+e02+e03f)
#             s01nf= s01 - s01f
#
#             a01 = area_f.where(country_arr==idx, 0).sum(['y','x'])
#             a02 = area_nfw.where(country_arr==idx, 0).sum(['y','x'])
#             a03 = defor_area.where(country_arr==idx, 0).sum(['y','x'])
#
#             a01 = a01.drop('band')
#             a02 = a02.drop('band')
#             a03 = a03.drop('band')
#             e01 = e01.drop('band')
#             e02 = e02.drop('band')
#             e03 = e03.drop('band')
#             s01 = s01.drop('band')
#             a0 = xr.concat([a01, a02, a03, c02, c03, c01, e01, e02, e03f,e03nf, s01f, s01nf, s01], dim='features').compute()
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
#     # df = df[df[['Forest Area (ha)', 'Nonforest Area (ha)']].sum(axis=1) > 100000]
#
#     df.to_excel(f"gadm00_stats_fnf_carbon_{iyr}_smooth.xlsx", encoding='UTF-8')

print(1)


#%% create country stats (gadm01)
print(0)

da_area = xr.open_rasterio("global_areamat.tif")[0,:,:].drop('band') * 100

# in_file = f"global_cd_CO2_2000_2021.tif"
# da00 = rioxarray.open_rasterio(in_file)[14:, :, :]
# da00['y'] = da_area.y
# da00['x'] = da_area.x
area_f = xr.open_rasterio("gfc_cover2000_v17_forest_area_km2.tif")[0, :, :] * 100
area_nfw = xr.open_rasterio("gfc_cover2000_v17_nonforest_woody_area_km2.tif")[0, :,
           :] * 100
area_f['y'] = da_area.y
area_f['x'] = da_area.x
area_nfw['y'] = da_area.y
area_nfw['x'] = da_area.x
vcf0 = xr.open_rasterio(f"globe_lc_vcf_10km_2000-2021.tif")[14:,:,:]
vcf0['y'] = da_area.y
vcf0['x'] = da_area.x
# fnf_ratio = xr.open_rasterio("globe0061_fnfro_1-10.tif")[0,:,:]
fnf_ratio = xr.open_rasterio("global_fnfro_v933b_10km_gfc.tif")[0,:,:]
fnf_ratio = fnf_ratio.where((fnf_ratio>=1), 1)
fnf_ratio = fnf_ratio.where((fnf_ratio<100), 100)
fnf_ratio['y'] = da_area.y
fnf_ratio['x'] = da_area.x

country_shp = [
    "../../gadm36_shps/gadm36_1_10km.tif",
]
country_csv = [
    "../../gadm36_shps/gadm36_1.csv",
]
for iyr in range(2020, 2022):
    ishp = 0
    defor_carb = rioxarray.open_rasterio(f"output/global_10km_{iyr}_deforestation_emissions.tif")[0,:,:]
    fire_carb = rioxarray.open_rasterio(f"output/global_10km_{iyr}_fire_emissions.tif")[0,:,:]
    ffire_carb = rioxarray.open_rasterio(f"output/global_10km_{iyr}_ffire_emissions.tif")[0, :, :]
    nffire_carb = rioxarray.open_rasterio(f"output/global_10km_{iyr}_nffire_emissions.tif")[0, :, :]
    degrad_carb = rioxarray.open_rasterio(f"output/global_10km_{iyr}_degradation_emissions.tif")[0,:,:]
    defor_carb['y'] = da_area.y
    defor_carb['x'] = da_area.x
    fire_carb['y'] = da_area.y
    fire_carb['x'] = da_area.x
    ffire_carb['y'] = da_area.y
    ffire_carb['x'] = da_area.x
    nffire_carb['y'] = da_area.y
    nffire_carb['x'] = da_area.x
    degrad_carb['y'] = da_area.y
    degrad_carb['x'] = da_area.x
    defor_carb = defor_carb.where(defor_carb > 0, 0) * 1e-6   # in Tg
    fire_carb = fire_carb.where(fire_carb > 0, 0) * 1e-6
    ffire_carb = ffire_carb.where(ffire_carb > 0, 0) * 1e-6
    nffire_carb = nffire_carb.where(nffire_carb > 0, 0) * 1e-6
    degrad_carb = degrad_carb.where(degrad_carb > 0, 0) * 1e-6

    e_tot = degrad_carb + fire_carb + defor_carb
    fe_tot = degrad_carb + ffire_carb + defor_carb

    # tlc0 = da00[iyr-2014-1, :, :]
    # tlc = da00[iyr-2014, :, :]
    tlc0 = da00[iyr-2019-1, :, :]
    tlc = da00[iyr-2019, :, :]
    vcf = vcf0[iyr-2014, :, :]
    pix_carb0 = tlc0.where(tlc0 > 0, 0) * da_area / 10 ** 6  # in Tg
    pix_carb = tlc.where(tlc > 0, 0) * da_area / 10 ** 6  # in Tg

    carb_f0 = pix_carb0 / (vcf + (1 - vcf) / fnf_ratio) * vcf
    carb_f = pix_carb / (vcf + (1 - vcf) / fnf_ratio) * vcf
    carb_nf = pix_carb / (vcf * fnf_ratio + (1 - vcf)) * (1 - vcf)

    defor_frac = xr.open_rasterio(f"ctrees_deforestation_10km_p_{iyr}.tif")[0,:,:]
    defor_frac['y'] = da_area.y
    defor_frac['x'] = da_area.x
    defor_area = defor_frac * da_area

    country_arr = rioxarray.open_rasterio(country_shp[ishp])[0,:,:]
    country_arr['y'] = da_area.y
    country_arr['x'] = da_area.x
    df0 = pd.read_csv(country_csv[ishp])

    col_names = ['Country', 'Province',
                 'Forest Area (ha)', 'Nonforest Area (ha)', f'Forest loss Yr-{iyr} (ha)',
                 f'Forest C Yr-{iyr} (TgCO2)',
                 f'Nonforest C Yr-{iyr} (TgCO2)',
                 f'Total C Yr-{iyr} (TgCO2)',
                 f'Deforestation Emission Yr-{iyr} (TgCO2)',
                 f'Degradation Emission Yr-{iyr} (TgCO2)',
                 f'Forest Fire Emission Yr-{iyr} (TgCO2)',
                 f'NonForest Fire Emission Yr-{iyr} (TgCO2)',
                 f'Forest Removal Yr-{iyr} (TgCO2)',
                 f'NonForest Removal Yr-{iyr} (TgCO2)',
                 f'Total Removal Yr-{iyr} (TgCO2)']
    all0_lst = []
    all1_lst = []
    for i in range(df0.shape[0]):
        idx = df0.id.values[i]
        print(idx)
        area_sum = da_area.where(country_arr==idx, 0).sum()
        if area_sum.values > 0:
            c01a = pix_carb0.where(country_arr==idx, 0).sum(['y','x'])
            c01 = pix_carb.where(country_arr==idx, 0).sum(['y','x'])
            c02a = carb_f0.where(country_arr == idx, 0).sum(['y', 'x'])
            c02 = carb_f.where(country_arr==idx, 0).sum(['y','x'])
            c03 = carb_nf.where(country_arr==idx, 0).sum(['y','x'])

            e01 = defor_carb.where(country_arr==idx, 0).sum(['y','x'])
            e02 = degrad_carb.where(country_arr==idx, 0).sum(['y','x'])
            e03 = fire_carb.where(country_arr==idx, 0).sum(['y','x'])
            e03f = ffire_carb.where(country_arr == idx, 0).sum(['y', 'x'])
            e03nf = nffire_carb.where(country_arr == idx, 0).sum(['y', 'x'])
            s01 = -(c01 - c01a + e01 + e02 + e03)
            s01f = -(c02 - c02a + e01 + e02 + e03f)
            s01nf = s01 - s01f


            a01 = area_f.where(country_arr==idx, 0).sum(['y','x'])
            a02 = area_nfw.where(country_arr==idx, 0).sum(['y','x'])
            a03 = defor_area.where(country_arr==idx, 0).sum(['y','x'])

            # print(a01)
            # print(a02)
            # print(a03)
            # print(c01)
            # print(e01)
            # print(e02)
            # print(e03)
            # print(s01)
            a01 = a01.drop('band')
            a02 = a02.drop('band')
            a03 = a03.drop('band')
            e01 = e01.drop('band')
            e02 = e02.drop('band')
            e03 = e03.drop('band')
            s01 = s01.drop('band')
            a0 = xr.concat([a01, a02, a03, c02, c03, c01, e01, e02, e03f, e03nf, s01f, s01nf, s01], dim='features').compute()

            # output table
            row0 = np.array([df0.NAME_0.values[i], df0.NAME_1.values[i]])
            # row1 = np.array([f01, f02, c01, c02, c03, e01, e02, e03, s01])
            row1 = a0.values
            all0_lst.append(row0)
            all1_lst.append(row1)

    data0 = np.array(all0_lst)
    data1 = np.array(all1_lst)

    df0 = pd.DataFrame(data0, columns=col_names[:2])
    df1 = pd.DataFrame(data1, columns=col_names[2:])
    df = pd.concat([df0, df1], axis=1)
    # df = df[df[['Forest Area (ha)', 'Nonforest Area (ha)']].sum(axis=1) > 30000]

    df.to_excel(f"gadm01_stats_fnf_carbon_{iyr}_smooth.xlsx", encoding='UTF-8')

print(1)
