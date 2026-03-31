import os
import pickle
import sys
import time
import glob

import dask.dataframe as dd
import pandas as pd
import numpy as np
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


if __name__ == "__main__":
    start = time.time()
    # os.chdir("/work/yy")
    os.chdir("F:\Projects\\a1902alostexture\global\gedi_1km\\new_gedi_icesat2")

    in_file = [
        "input/icesat_1km_2019_2021.tif",
        "input/globe_lc_3class_rs_flt.tif",
    ]
    path_tif = "input/global_xlayers_gedicesat2.vrt"  # manually remove the last band in the 1st layer
    in_fname = 'merge_list.txt'
    with open(in_fname, 'w') as f:
        f.writelines("%s\n" % i for i in in_file)
    rt.build_stack_vrt(in_fname, path_tif)

    out_name = "output/globe_gedicesat2_agb"
    out_prefix = f"{out_name}_model"

    X_lst = []
    for k in np.arange(1, 4):
        df = dd.read_csv(f"input/training_class{k}.csv").compute()
        X = df.iloc[:, :-1].values
        cls = np.full([len(X), 1], k)
        X = np.concatenate([X, cls], axis=1)
        X_lst.append(X)
    X = np.concatenate(X_lst, axis=0)
    estimators = [
        ("scale", StandardScaler()),
        ("impute", SimpleImputer()),
        ("pca", MiniBatchSparsePCA(n_jobs=-1)),
    ]
    pipe0 = Pipeline(estimators)
    pipe0.fit(X)
    pickle.dump([pipe0, ], open(f"{out_name}_x_preprocessing_mdl.pkl", "wb"))
    x_prep_lst = pickle.load(open(f"{out_name}_x_preprocessing_mdl.pkl", "rb"))

    y_thresh = [400, 400, 75]
    rh98_thresh = [60, 60, 25]
    cat_lst = np.arange(1, 4)
    model_lst = []
    y0_lst = []
    yhat_lst = []
    X_train_lst = []
    X_test_lst = []
    y_train_lst = []
    k_lst = []
    y_scale_lst = []
    for k in cat_lst:
        df = pd.read_csv(f"input/training_class{k}.csv")
        X = df.iloc[:, :-1].values
        cls = np.full([len(X), 1], k)
        X = np.concatenate([X, cls], axis=1)
        y = df.iloc[:, -1:].values
        X = X[(y[:,-1]<y_thresh[k-1]), :]
        y = y[(y[:,-1]<y_thresh[k-1]), :]
        y = y[(X[:,-2]<rh98_thresh[k-1]), :]
        X = X[(X[:,-2]<rh98_thresh[k-1]), :]

        X_new = x_prep_lst[0].transform(X)

        # scale_y = PowerTransformer()
        # y = scale_y.fit_transform(y)
        # pickle.dump(scale_y, open(f"{out_name}_cat{k}_y_preprocessing_mdl.pkl", "wb"))
        # scale_y = pickle.load(open(f"{out_name}_cat{k}_y_preprocessing_mdl.pkl", "rb"))
        # y_scale_lst.append(scale_y)

        # model_regress = StackRegressor(X_new, y)
        # model_regress.load_models("{}_training.pkl".format(f"{out_prefix}_cat{k}"))
        model_regress, y0, yhat, X_train, y_train, X_test = data_train_lgbbc(
            X_new, y, outname=f"{out_prefix}", scale_y=None)

        y0_lst.append(y0)
        yhat_lst.append(yhat)
        X_train_lst.append(X_train)
        X_test_lst.append(X_test)
        y_train_lst.append(y_train)
        model_lst.append(model_regress)

    print('training done')

    y_test = np.concatenate(y0_lst, axis=0)
    y_pred = np.concatenate(yhat_lst, axis=0)

    for i in range(y_test.shape[1]):
        y0 = y_test[:, i]
        if isinstance(y0, pd.core.series.Series):
            y0 = y0.values
        r2, rmse = density_scatter_plot(
            y0[~np.isnan(y0)],
            y_pred[~np.isnan(y0), i],
            x_limit=[0, 300],
            y_limit=[0, 300],
            file_name=f"{out_prefix}_all_scatter_i{i}.png",
        )
        residual_box_plot(
            y0[~np.isnan(y0)],
            y_pred[~np.isnan(y0), i],
            outname=f"{out_prefix}_all_resid_i{i}.png",
            floating=False,
        )
        residual2_box_plot(
            y0[~np.isnan(y0)],
            y_pred[~np.isnan(y0), i],
            outname=f"{out_prefix}_all_resid2_i{i}.png",
            floating=False,
        )

    print(k_lst)


    # # predictions
    # chunk_size = 1000
    # mask_band = 19
    # lc_band = 20
    # out_prefix = f"{out_name}_lgbbc_prediction"
    # os.makedirs(out_prefix, exist_ok=True)
    #
    # da_mask = rioxarray.open_rasterio(path_tif, lock=False)
    # ij_lst = [(i, j) for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))
    #           for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))]
    # # ij_lst = [(1, 30), (8, 114)]
    # print(ij_lst)
    #
    # Parallel(n_jobs=-1, prefer="threads")(
    # # Parallel(n_jobs=4, )(
    #     delayed(data_catest_prediction)(
    #         ij,
    #         chunk_size,
    #         path_tif,
    #         x_prep_lst,
    #         cat_lst,
    #         model_lst,
    #         bands=np.arange(21),
    #         mask_band=mask_band,
    #         lc_band=lc_band,
    #         nbands_out=1,
    #         patchsize=(1, 1),
    #         strides=(1, 1),
    #         yprep_model=None,
    #         out_name=f"{out_prefix}/tile"
    #     ) for ij in tqdm(ij_lst, desc='Main'))
    #
    # out_file = f"{out_prefix}_mosaic.vrt"
    # flist = f'{out_prefix}/tile*.tif'
    # in_files = glob.glob(flist)
    # build_vrt_mosaic(in_files, out_file)
    #
    # cog_file = out_file.replace(".vrt", ".tif")
    # cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
    #        f"-co PREDICTOR=2 -co NUM_THREADS=16"
    # os.system(cmmd)

