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
    data_xgbbc_prediction,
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
print(1)


#%% predictions
print(0)
cases = [1, 0]

chunk_size = 1500
mask_band = 3
bands = np.arange(45)
path_tfrecord_prefix = f"output/tfrecords/training_agblc"

# train_prefix = "output/global_020_gedicesat2"
train_prefix = "output/global_020_gedicesat2_noxy_n51"
os.makedirs(f"{train_prefix}/", exist_ok=True)
df = dd.read_csv(f"{path_tfrecord_prefix}__i0.csv").compute()
# X = df.loc[:, 'X2':'X48'].values
X = df.loc[:, 'X2':'X46'].values
y = df.loc[:, ['X0']].values

x_prep_lst = pickle.load(open(f"{train_prefix}_x_preprocessing_mdl.pkl", "rb"))
path_tif = "global_rs_xlayers_flt32.vrt"
for icase in cases[1:]:
    start = time.time()

    da_mask = rioxarray.open_rasterio(path_tif, lock=False)
    ij_lst = [(i, j) for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))
              for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))]
    print(ij_lst)

    out_prefix = f"{train_prefix}/model_prediction"
    model_regress = StackRegressor(X, y)
    model_regress.load_models(f"{train_prefix}_model_{icase}_training.pkl")

    # Parallel(n_jobs=-1, prefer="threads")(
    Parallel(n_jobs=-1, )(
        delayed(data_xgbbc_prediction)(
            ij,
            chunk_size,
            path_tif,
            model_regress,
            x_prep_lst[0],
            yprep_model=None,
            bands=bands,
            mask_band=mask_band,
            nbands_out=1,
            patchsize=(1, 1),
            strides=(1, 1),
            # useXY=True,
            useXY=False,
            scale=1,
            out_type=np.float32,
            out_name=f"{out_prefix}_{icase}",
        ) for ij in tqdm(ij_lst, desc='Main'))

    out_file = f"{train_prefix}_{icase}_model_prediction_mosaic.vrt"
    flist = f'{out_prefix}_{icase}*.tif'
    in_files = glob.glob(flist)
    build_vrt_mosaic(in_files, out_file)

    cog_file = out_file.replace(".vrt", ".tif")
    cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
           f"-co PREDICTOR=2 -co NUM_THREADS=16"
    os.system(cmmd)

    # cmmd = f"aws configure set default.s3.max_concurrent_requests 64"
    # os.system(cmmd)
    # cmmd = f"aws s3 cp {cog_file} " \
    #        f"s3://access-jpl-xu-sagemaker-01/global_100m/{cog_file}"
    # os.system(cmmd)

    print(f'prediction done. time ({time.time()-start})')


#%% post predictions
print(0)

os.chdir("F:\Projects\\a1902alostexture\global\gedi_1km\input\\new_dataset")
# agb_file = 'output/global_020_gedicesat2_noxy_n51_0_model_prediction_mosaic.tif'
# vcf_file = 'global_rs_xlayers_flt32.vrt'
#
# agb = rioxarray.open_rasterio(agb_file)
# vcf = rioxarray.open_rasterio(vcf_file)[0,:,:]
# vcf['y'] = agb.y.values
# vcf['x'] = agb.x.values
#
# agb2 = agb.where(vcf>=0, np.nan)
# agb2.rio.to_raster('output/global_020_gedicesat2_noxy_n51_0_model_prediction_mosaic_land.tif')

file_lst = [
    'global_rs_xlayers_flt32.vrt',
    'gedi_1km_kmeans_120_flt.tif',
]
path_tif = 'global_rs_xlayers_flt32_kmeans.vrt'
in_fname = 'merge_list.txt'
with open(in_fname, 'w') as f:
    f.writelines("%s\n" % i for i in file_lst)
rt.build_stack_vrt(in_fname, path_tif)
