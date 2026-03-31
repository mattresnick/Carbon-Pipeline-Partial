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


def tf_to_csv(j, element, outname, responses=['z0', 'z1']):
    arr = np.concatenate(
        [
            element[1]['dy_output'],
            element[0]['cnn_input'].reshape(element[1]['dy_output'].shape[0], -1),
            element[0]['y0_input'].reshape(element[1]['dy_output'].shape[0], -1),
        ],
        axis=1
    )
    col_names = responses + \
                [f'X{iloop}' for iloop in range(arr.shape[1] - len(responses))]
    df1_out = pd.DataFrame(arr, columns=col_names)
    df1_out.to_csv(f"{outname}_i{j}.csv")


start = time.time()


#%% training
os.chdir("/work/yy/gedi_1km/new_dataset")
train_dir = "output/global_030_gedi_rs_agb_training_0909"
output_dir = 'output/global_031_change_0909'
os.makedirs(output_dir, exist_ok=True)
z0_file = "output/global_029_kmeans_gedicesat2_noyx_0909_model_0_prediction_mosaic_reg_mskd.tif"

pix_size = 0.009  # ~1km resolution
offsets = 0.0000 + pix_size * np.array([0.01])
width = np.array([1])
bands1 = np.arange(1, 47)
bands2 = np.arange(44)
responses = ['z1', ]
mask_band = 45
batch_size = 50000

yrs = list(range(2020, 2014, -1))
for iyr in yrs:
    train_tfrecord = f"{train_dir}/training_XrefXobjYref_y{iyr}*.tfrecord"
    ds = load_tf_xxy(
        train_tfrecord,
        x1_features="cnn_input",
        x2_features="y0_input",
        y_feature="dy_output",
        x_width=(width[0], width[0], len(bands1) + 2 + len(bands2)),
        y_width=(len(responses),),
        compression="",
        n_jobs=-1
    )
    ds1 = ds.batch(batch_size=batch_size).prefetch(AUTOTUNE)
    Parallel(n_jobs=-1)(
        delayed(tf_to_csv)(
            ituple[0],
            ituple[1],
            f"{train_dir}/training_XrefXobjYref_y{iyr}",
            responses=['agb', ],
        ) for ituple in enumerate(ds1.as_numpy_iterator())
    )

    df = dd.read_csv(f"{train_dir}/training_XrefXobjYref_y{iyr}*.csv").compute()
    y = df.loc[:, ['agb']].values
    X = df.loc[:, 'X0':].values
    # X = df.drop(['agb'], axis=1).values
    print(X.shape)

    estimators = [
        ("scale", StandardScaler()),
        ("impute", SimpleImputer()),
        ("pca", MiniBatchSparsePCA(n_jobs=-1)),
    ]
    pipe0 = Pipeline(estimators)
    pipe0.fit(X)
    pickle.dump([pipe0, ], open(f"{output_dir}/global_031_x_preprocessing_y{iyr}_mdl.pkl", "wb"))
    x_prep_lst = pickle.load(open(f"{output_dir}/global_031_x_preprocessing_y{iyr}_mdl.pkl", "rb"))
    X_new = pipe0.transform(X)

    out_prefix = f"{output_dir}/global_031_agb_y{iyr}_model"
    model_regress, y0, yhat, _, _, _ = data_train_lgbbc(X_new, y, outname=f"{out_prefix}",
                                                        show_plot=True,
                                                        )
    # model_regress = StackRegressor(X_new, y)
    # model_regress.load_models(outname=f"{out_prefix}_training.pkl")
    # model_regress.meta_model_biascorr(X=X_new, y=y, k=3)
    # model_regress.save_models(outname=f"{out_prefix}_X.pkl")
    # model_regress.load_models(outname=f"{out_prefix}_X.pkl")


    # predictions
    chunk_size = 1500
    pred_prefix = f"{out_prefix}/global_031_agb_y{iyr}_model_prediction"
    os.makedirs(f"{out_prefix}", exist_ok=True)

    path_tif_15 = "global_026_icesat2gedi_xlayers_kmeans121_senth.vrt"
    path_tif_20 = f"xlayers/X_data_{iyr}.vrt"
    da_mask = rioxarray.open_rasterio(path_tif_15, lock=False)
    ij_lst = [(i, j) for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))
              for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))]
    print(ij_lst)

    # Parallel(n_jobs=-1, prefer="threads")(
    Parallel(n_jobs=100, )(
        delayed(data_change_prediction)(
            ij,
            chunk_size,
            path_tif_15,
            path_tif_20,
            z0_file,
            x_prep_lst,
            model_regress,
            bands1=bands1,
            bands2=bands2,
            bands3=list(range(len(responses))),
            mask_band=mask_band,
            nbands_out=1,
            patchsize=(1, 1),
            strides=(1, 1),
            scale=10,
            out_name=pred_prefix
        ) for ij in tqdm(ij_lst, desc='Pred'))

    out_file = f"output/global_031_y{iyr}_agb_0909_model_prediction_mosaic.vrt"
    flist = f'{pred_prefix}*.tif'
    in_files = glob.glob(flist)
    build_vrt_mosaic(in_files, out_file)

    cog_file = out_file.replace(".vrt", ".tif")
    cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
           f"-co PREDICTOR=2 -co NUM_THREADS=32"
    os.system(cmmd)






