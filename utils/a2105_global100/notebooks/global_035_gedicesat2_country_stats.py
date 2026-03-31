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
# import xrspatial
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
da_area = xr.DataArray(grid_area * 1e-4, coords=(da0.y, da0.x), dims=['y', 'x']).chunk(chunks='auto')    # unit in ha
print('area matrix done.')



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

#%% create country stats
print(0)

# country_shp = [
#     "../gadm36_shps/gadm36_0_1km.tif",
# ]
# country_csv = [
#     "../gadm36_shps/gadm36_0.csv",
# ]
# for iyr in range(2016, 2022):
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
#     defor_carb = defor_carb.where(defor_carb > 0, 0) * 1e-6   # in Tg
#     fire_carb = fire_carb.where(fire_carb > 0, 0) * 1e-6
#     degrad_carb = degrad_carb.where(degrad_carb > 0, 0) * 1e-6
#
#     e_tot = degrad_carb + fire_carb + defor_carb
#
#     tlc0 = rioxarray.open_rasterio(f"ctrees_global_{iyr-1}_TLC.tif", chunks=True, lock=False)[0,:,:]
#     tlc0['y'] = da_area.y
#     tlc0['x'] = da_area.x
#     tlc = rioxarray.open_rasterio(f"ctrees_global_{iyr}_TLC.tif", chunks=True, lock=False)[0,:,:]
#     tlc['y'] = da_area.y
#     tlc['x'] = da_area.x
#     agc = rioxarray.open_rasterio(f"ctrees_global_{iyr}_AGB.tif", chunks=True, lock=False)[0,:,:]
#     agc['y'] = da_area.y
#     agc['x'] = da_area.x
#     bgc = rioxarray.open_rasterio(f"ctrees_global_{iyr}_BGB.tif", chunks=True, lock=False)[0,:,:]
#     bgc['y'] = da_area.y
#     bgc['x'] = da_area.x
#     pix_carb0 = tlc0.where(tlc0 > 0, 0) * da_area / 10 ** 6  # in Tg
#     pix_carb = tlc.where(tlc > 0, 0) * da_area / 10 ** 6  # in Tg
#     pix_agc = agc.where(agc > 0, 0) * da_area / 10 ** 6  # in Tg
#     pix_bgc = bgc.where(bgc > 0, 0) * da_area / 10 ** 6  # in Tg
#
#     tree_cover = rioxarray.open_rasterio(f"../activities_data/globle_fc_{iyr}_1km.tif", chunks=True, lock=False)[0,:,:] / 100
#     tree_cover['y'] = da_area.y
#     tree_cover['x'] = da_area.x
#     forest_area = tree_cover.where(tree_cover > 0, 0) * da_area  # in ha
#     nonforest_area = (1 - tree_cover.where(tree_cover > 0, 0)) * da_area  # in ha
#
#     # country_arr = rioxarray.open_rasterio(country_shp[ishp], chunks=True, lock=False)[0,:,:]
#     # country_arr['y'] = da_area.y
#     # country_arr['x'] = da_area.x
#     # df0 = pd.read_csv(country_csv[ishp])
#     #
#     # col_names = ['Country',
#     #              f'Forest Area Yr-{iyr} (ha)',
#     #              f'Nonforest Area Yr-{iyr} (ha)',
#     #              f'Total C Yr-{iyr} (TgCO2)',
#     #              f'AGC Yr-{iyr} (TgCO2)',
#     #              f'BGC Yr-{iyr} (TgCO2)',
#     #              f'Deforestation Emission Yr-{iyr} (TgCO2)',
#     #              f'Degradation Emission Yr-{iyr} (TgCO2)',
#     #              f'Fire Emission Yr-{iyr} (TgCO2)',
#     #              f'Removal Yr-{iyr} (TgCO2)']
#     # all0_lst = []
#     # all1_lst = []
#     # for i in range(df0.shape[0]):
#     #     idx = df0.id.values[i]
#     #     print(idx)
#     #     area_sum = da_area.where(country_arr==idx, 0).sum()
#     #     if area_sum.values > 0:
#     #         c01a = pix_carb0.where(country_arr==idx, 0).sum(['y','x'])
#     #         c01 = pix_carb.where(country_arr==idx, 0).sum(['y','x'])
#     #         c02 = pix_agc.where(country_arr==idx, 0).sum(['y','x'])
#     #         c03 = pix_bgc.where(country_arr==idx, 0).sum(['y','x'])
#     #
#     #         e01 = defor_carb.where(country_arr==idx, 0).sum(['y','x'])
#     #         e02 = degrad_carb.where(country_arr==idx, 0).sum(['y','x'])
#     #         e03 = fire_carb.where(country_arr==idx, 0).sum(['y','x'])
#     #         s01 = -(c01 - c01a + e01+e02+e03)
#     #
#     #         f01 = forest_area.where(country_arr==idx, 0).sum(['y','x'])
#     #         f02 = nonforest_area.where(country_arr==idx, 0).sum(['y','x'])
#     #
#     #         a0 = xr.concat([f01, f02, c01, c02, c03, e01, e02, e03, s01], dim='features').compute()
#     #
#     #         # output table
#     #         row0 = np.array([df0.NAME_0.values[i],])
#     #         # row1 = np.array([f01, f02, c01, c02, c03, e01, e02, e03, s01])
#     #         row1 = a0.values
#     #         all0_lst.append(row0)
#     #         all1_lst.append(row1)
#     #
#     # data0 = np.array(all0_lst)
#     # data1 = np.array(all1_lst)
#     #
#     # df0 = pd.DataFrame(data0, columns=col_names[:1])
#     # df1 = pd.DataFrame(data1, columns=col_names[1:])
#     # df = pd.concat([df0, df1], axis=1)
#     # df.to_excel(f"gadm36_country_stats_1km_{iyr}.xlsx", encoding='UTF-8')
print(1)


#%% LC stats
print(0)


country_shp = [
    "../gadm36_shps/gadm36_0_1km.tif",
]
country_csv = [
    "../gadm36_shps/gadm36_0.csv",
]
lc_cls = ['forest', 'wetland', 'shrubgrass']
lc_tlc = ['forestmangrove', 'wetland', 'shrubgrass']
for iyr in range(2015, 2022):
    print(iyr)
    ishp = 0
    c_lst = []

    forest_p = rioxarray.open_rasterio(f"../activities_data/global_forest_1km_p_2015.tif", chunks=True, lock=False)[0,:,:]
    forest_p['y'] = da_area.y
    forest_p['x'] = da_area.x
    nforest_p = rioxarray.open_rasterio(f"../activities_data/global_nforest_1km_p_2015.tif", chunks=True, lock=False)[0,:,:]
    nforest_p['y'] = da_area.y
    nforest_p['x'] = da_area.x
    wetland_p = rioxarray.open_rasterio(f"../activities_data/ratio_wetland_nf_2015.tif", chunks=True, lock=False)[0,:,:]
    wetland_p['y'] = da_area.y
    wetland_p['x'] = da_area.x
    grassshrub_p = rioxarray.open_rasterio(f"../activities_data/ratio_grassshrub_nf_2015.tif", chunks=True, lock=False)[0,:,:]
    grassshrub_p['y'] = da_area.y
    grassshrub_p['x'] = da_area.x
    gcf_p = rioxarray.open_rasterio(f"../activities_data/gcf_1km_p_{iyr}.tif", chunks=True, lock=False)[0,:,:]
    gcf_p['y'] = da_area.y
    gcf_p['x'] = da_area.x
    forest_area = forest_p.where(forest_p > 0, 0) * da_area  # in ha
    nonforest_area = nforest_p.where(nforest_p > 0, 0) * da_area  # in ha
    wetland_area = wetland_p.where(wetland_p > 0, 0) * nonforest_area  # in ha
    grassshrub_area = grassshrub_p.where(grassshrub_p > 0, 0) * nonforest_area  # in ha
    gcf_area = gcf_p.where(gcf_p > 0, 0) * da_area  # in ha
    c_lst.append(forest_area)
    c_lst.append(wetland_area)
    c_lst.append(grassshrub_area)
    c_lst.append(gcf_area)

    for ilc in range(len(lc_cls)):
        print(lc_cls[ilc])
        tlc = rioxarray.open_rasterio(f"ctrees_global_{lc_tlc[ilc]}_{iyr}_TLC_inMg.tif", chunks=True, lock=False)[0,:,:]
        tlc['y'] = da_area.y
        tlc['x'] = da_area.x
        pix_carb = tlc.where(tlc > 0, 0) / 10 ** 6  # in Tg
        c_lst.append(pix_carb)

    for ilc in range(len(lc_cls)):
        if ilc == 0:
            defor_carb = rioxarray.open_rasterio(f"ctrees_global_{iyr}_deforestation_emissions.tif", chunks=True, lock=False)[0,:,:]
            degrad_carb = rioxarray.open_rasterio(f"ctrees_global_{iyr}_degradation_emissions.tif", chunks=True, lock=False)[0,:,:]
            defor_carb['y'] = da_area.y
            defor_carb['x'] = da_area.x
            degrad_carb['y'] = da_area.y
            degrad_carb['x'] = da_area.x
            defor_carb = defor_carb.where(defor_carb > 0, 0) * 1e-6   # in Tg
            degrad_carb = degrad_carb.where(degrad_carb > 0, 0) * 1e-6
            c_lst.append(defor_carb)
            c_lst.append(degrad_carb)
        fire_carb = rioxarray.open_rasterio(f"ctrees_global_{iyr}_{lc_cls[ilc]}_fire_emissions.tif", chunks=True, lock=False)[0,:,:]
        fire_carb['y'] = da_area.y
        fire_carb['x'] = da_area.x
        fire_carb = fire_carb.where(fire_carb > 0, 0) * 1e-6    # in Tg
        c_lst.append(fire_carb)


    c0_lst = []
    for ilc in range(len(lc_cls)):
        print(lc_cls[ilc])
        tlc0 = rioxarray.open_rasterio(f"ctrees_global_{lc_tlc[ilc]}_{iyr - 1}_TLC_inMg.tif", chunks=True, lock=False)[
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
            row0 = np.array([df0.NAME_0.values[i],])
            row1 = a0.values
            all0_lst.append(row0)
            all1_lst.append(row1)

    data0 = np.array(all0_lst)
    data1 = np.array(all1_lst)

    df0 = pd.DataFrame(data0, columns=col_names[:1])
    df1 = pd.DataFrame(data1, columns=col_names[1:])
    df = pd.concat([df0, df1], axis=1)
    df.to_excel(f"gadm36_country_lc_stats_1km_{iyr}.xlsx", encoding='UTF-8')

print(1)


