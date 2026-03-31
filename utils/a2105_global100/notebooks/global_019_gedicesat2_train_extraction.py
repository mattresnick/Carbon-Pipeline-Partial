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
import rioxarray
import tensorflow as tf
import urllib3
import learn2map.raster_tools as rt
from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler, PowerTransformer, QuantileTransformer
)
from sklearn.model_selection import (
    train_test_split,
)
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.append('/work/yy/code/a2105_global100')
from a2105_global100.ml_functions import (
    regression_tfrecord_from_df,
    load_tf,
    data_catest_prediction,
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
os.chdir("/work/yy/gedi_1km/new_dataset")
# os.chdir("F:\Projects\\a1902alostexture\global\gedi_1km\\input/new_dataset")



#%% build stacked layers
print(0)
# in_file = [
#     'globe_fc_2019.tif',
#     'l8sr_1km2019_2021_gedi_median.vrt',
#     'l8sr_1km2019_2021_gedi_q1q3.vrt',
#     'study_alos_1km_median_2019_2020_hhhv.vrt',
#     'alos_1km2020_q1_rs.tif',
#     'alos_1km2020_q3_rs.tif',
#     'globe_DEM_1km_mean.tif',
#     'globe_DEM_1km_q1.tif',
#     'globe_DEM_1km_q3.tif',
#     'mod11a2v6_day_1km_mean_1920.vrt',
#     'mod11a2v6_day_1km_median_1920.vrt',
#     'mod11a2v6_day_1km_std_1920.vrt',
#     'NBAR_b1_1km_mstd_2019_2021.vrt',
#     'NBAR_b1_1km_sw_2019_2021.vrt',
#     'NBAR_b2_1km_mstd_2019_2021.vrt',
#     'NBAR_b2_1km_sw_2019_2021.vrt',
#     'NBAR_b5_1km_mstd_2019_2021.vrt',
#     'NBAR_b5_1km_sw_2019_2021.vrt',
#     'NBAR_b6_1km_mstd_2019_2021.vrt',
#     'NBAR_b6_1km_sw_2019_2021.vrt',
#     'NBAR_b7_1km_mstd_2019_2021.vrt',
#     'NBAR_b7_1km_sw_2019_2021.vrt',
# ]

# path_tif = "global_rs_xlayers.vrt"
# in_fname = 'merge_list.txt'
# with open(in_fname, 'w') as f:
#     f.writelines("%s\n" % i for i in in_file)
# rt.build_stack_vrt(in_fname, path_tif)

# combine gedi and icesat2
# num_shots_ices = rioxarray.open_rasterio('gedi_1km/icesat_1km_2019_2021.tif')[-1:, :, :]
# num_shots_ices.rio.to_raster('gedi_1km/icesat_1km_2019_2021_numshots.tif')

# os.chdir('gedi_1km/')
# file_lst = [
#     'icesat_1km_2019_2021_numshots.tif',
#     'globe_gedicesat2_agb_lgbbc_prediction_mosaic_flt.tif',
#     'gedi_biomass_1km_mu_corrected_wd.tif',
#     'biomass_corrected_wd_af.tif',
#     'gedi_biomass_1km_qf.tif'
# ]
#
# path_tif = "gedi_icesat2_agb_layers.vrt"
# in_fname = 'merge_list.txt'
# with open(in_fname, 'w') as f:
#     f.writelines("%s\n" % i for i in file_lst)
# rt.build_stack_vrt(in_fname, path_tif)
# os.chdir('..')
print(1)


#%% get final agb raster for GEDI + ICESAT2
print(0)
path_tif = "gedi_1km/gedi_icesat2_agb_layers.vrt"

da0 = rioxarray.open_rasterio(path_tif)
# da1 = da0[1,:,:].where(da0[0,:,:] >= 10, np.nan)
da1 = da0[1,:,:]
da2 = da0[2,:,:].where(da0[4,:,:] == 2, np.nan)
da3 = da0[3,:,:].where(da0[4,:,:] == 2, np.nan)
# da2a = xr.where(np.isnan(da2), da1, da2)
# da3a = xr.where(np.isnan(da3), da1, da3)
# da23 = xr.concat([da2a, da3a], dim='band')
# da23.rio.write_crs('EPSG:4326', inplace=True)
# da23.rio.to_raster("gedi_icesat2_final_agb_20220530.tif")

da23 = xr.concat([da2, da3], dim='band')
da23.rio.write_crs('EPSG:4326', inplace=True)
da23.rio.to_raster("gedi_final_agb_20220608.tif")


print(1)

#%% get training

path_tif = "global_rs_agb_xs.vrt"

# file_lst = [
#     'gedi_icesat2_final_agb_20220530.tif',
#     'global_rs_xlayers.vrt',
# ]
# in_fname = 'merge_list.txt'
# with open(in_fname, 'w') as f:
#     f.writelines("%s\n" % i for i in file_lst)
# rt.build_stack_vrt(in_fname, path_tif)

# da0 = rioxarray.open_rasterio(path_tif, lock=False, chunks=(1, 3000, 3000))[0:1, :, :]
# da_sample = da0.stack(sample=("y", "x")).transpose("sample", "band")
# da_valid = da_sample.where(da_sample[:, 0] > -999, drop=True)
# df = da_valid.to_pandas()
# df.reset_index(inplace=True)
# df.columns = ['y', 'x', 'target']
# df.to_parquet('output/global_rs_agb_training_samples.pqt')


fname = 'output/global_rs_agb_training_samples.pqt'
df0 = pd.read_parquet(fname).astype(float)
dim0 = df0.shape[0]
print(df0.shape)
path_tfrecord_prefix = f"output/tfrecords/training_agblc"

pix_size = 0.009  # ~1000m resolution
offsets = 0.0000 + pix_size * np.array([0.01])
width = np.array([1])
bands = np.arange(47)

print(f"number of records: {dim0}")
nchunks = 200

k = 0
i_lst = np.linspace(0, dim0, nchunks, dtype=int).tolist()
Parallel(n_jobs=-1)(
    delayed(regression_tfrecord_from_df)(
        df0.iloc[i_lst[i]:i_lst[i + 1], :],
        path_tif,
        f"{path_tfrecord_prefix}_i{i_lst[i]}.tfrecord",
        bands=bands,
        x_cols="xvar",
        y_cols="yvar",
        response=['target',],
        loc=("y", "x"),
        offset=(-offsets[k], offsets[k]),
        blocksize=(width[k], width[k]),
        pix_size=pix_size,
        partition_info={'number': i},
    ) for i in range(len(i_lst) - 1))

print(time.time() - start)

path_tfrecord = f"{path_tfrecord_prefix}_i*.tfrecord"



def tf_to_csv(j, element, outname):
    arr = np.concatenate([element[1], element[0].reshape(element[1].shape[0], -1)], axis=1)
    col_names = ['target', ] + \
                [f'X{i}' for i in range(len(bands) + 2)]
    df1 = pd.DataFrame(arr, columns=col_names)
    df1.to_csv(f"{outname}_i{j}.csv")


k = 0
ds = load_tf(
    path_tfrecord,
    x_features="xvar",
    y_feature="yvar",
    x_width=(width[k], width[k], len(bands) + 2),
    y_width=(1,),
    # compression="ZLIB",
    compression="",
    n_jobs=-1
)
list_n = Parallel(n_jobs=-1, prefer="threads")(
    delayed(int)(1) for _ in tqdm(ds))
print(f'number of records: {sum(list_n)}')

ds1 = ds.batch(77000).prefetch(AUTOTUNE)

Parallel(n_jobs=-1)(
    delayed(tf_to_csv)(
        ituple[0],
        ituple[1],
        f'{path_tfrecord_prefix}_',
    ) for ituple in enumerate(ds1.as_numpy_iterator())
)

