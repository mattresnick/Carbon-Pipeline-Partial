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
    StandardScaler,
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
    os.chdir('F:\Projects\\a1902alostexture\global\gedi_1km')

    in_file = [
        "input/globe_xlayer.vrt",
        "input/gedi_1km_kmeans_120_flt.tif",
    ]
    path_tif = "input/global_xlayers_kmeans.vrt"
    in_fname = 'merge_list.txt'
    with open(in_fname, 'w') as f:
        f.writelines("%s\n" % i for i in in_file)
    rt.build_stack_vrt(in_fname, path_tif)

    out_name = "output/globe_RH_kmeans"
    df = pd.read_csv(f"input/train005_kmeans/iceat_training25_withxlays_kmean.csv")
    df = df.append(pd.read_csv(f"input/train005_kmeans/gedi_training50_withxlays_kmean.csv"))
    df = df[df.RH98 > 0]
    x_bands = [f'X{iX}' for iX in range(31)] + ['lat', 'lon']
    X = df.loc[:, x_bands].values
    y = df.loc[:, ['RH50','RH75','RH90','RH95','RH98']].values
    print(X.shape)

    estimators = [
        ("scale", StandardScaler()),
        ("impute", SimpleImputer()),
        ("pca", MiniBatchSparsePCA(n_jobs=-1)),
    ]
    pipe0 = Pipeline(estimators)
    # pipe0.fit(X)
    # pickle.dump([pipe0, ], open(f"{out_name}_x_preprocessing_mdl.pkl", "wb"))
    x_prep_lst = pickle.load(open(f"{out_name}_x_preprocessing_mdl.pkl", "rb"))
    X_new = x_prep_lst[0].transform(X)
    scale_y = StandardScaler()
    y_new = scale_y.fit_transform(y)
    pickle.dump(scale_y, open(f"{out_name}_y_preprocessing_mdl.pkl", "wb"))
    # scale_y = pickle.load(open(f"{out_name}_y_preprocessing_mdl.pkl", "rb"))

    out_prefix = f"{out_name}_model"
    X_lc = df['X30'].values.astype(int)
    cat_lst = np.arange(120)
    model_lst = []
    y0_lst = []
    yhat_lst = []
    X_train_lst = []
    X_test_lst = []
    y_train_lst = []
    k_lst = []
    for k in cat_lst:
        X1 = X_new[X_lc == k, :]
        y1 = y_new[X_lc == k, :]
        if X1.shape[0] > 20:
            print(k)
            print(X1.shape[0])
            k_lst.append(k)
            # model_regress = StackRegressor(X1, y1)
            # model_regress.load_models(f"{out_prefix}_cat{k}_training.pkl")
            model_regress, y0, yhat, X_train, y_train, X_test = data_train_lgbbc(X1, y1, outname=f"{out_prefix}_cat{k}", scale_y=scale_y)
            y0_lst.append(y0)
            yhat_lst.append(yhat)
            X_train_lst.append(X_train)
            X_test_lst.append(X_test)
            y_train_lst.append(y_train)
            model_lst.append(model_regress)

    print('training done')

    y_test = np.concatenate(y0_lst, axis=0)
    y_pred = np.concatenate(yhat_lst, axis=0)

    X_train = np.concatenate(X_train_lst, axis=0)
    y_train = np.concatenate(y_train_lst, axis=0)
    X_test = np.concatenate(X_test_lst, axis=0)

    _, X_cv, _, y_cv = train_test_split(
        X_train, y_train, test_size=8000, random_state=77
    )
    mdl = StackRegressor(X_cv, y_cv)
    model_pipe, params_grid = mdl.setup_lgb_model(
        param_grid={
            "learn__estimator__n_estimators": [600],
            "learn__estimator__num_leaves": [60],
            "learn__estimator__learning_rate": [0.001],
        }
    )
    mdl.grid_opts(model_pipe, params_grid, k=3, n_jobs=-1)
    mdl.meta_model_biascorr(X=X_train, y=y_train, k=3)
    model_y_pred = mdl.meta_model_predict_biascorr(X_test, y_test)
    model_y_pred = scale_y.inverse_transform(model_y_pred)

    for i in range(y_test.shape[1]):
        y0 = y_test[:, i]
        if isinstance(y0, pd.core.series.Series):
            y0 = y0.values
        r2, rmse = density_scatter_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            file_name=f"{out_prefix}_old_scatter_i{i}.png",
        )
        residual_box_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            outname=f"{out_prefix}_old_resid_i{i}.png",
            floating=False,
        )
        residual2_box_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            outname=f"{out_prefix}_old_resid2_i{i}.png",
            floating=False,
        )

    for i in range(y_test.shape[1]):
        y0 = y_test[:, i]
        if isinstance(y0, pd.core.series.Series):
            y0 = y0.values
        r2, rmse = density_scatter_plot(
            y0[~np.isnan(y0)],
            y_pred[~np.isnan(y0), i],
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


    # predictions
    chunk_size = 3000
    mask_band = 27
    lc_band = -3
    out_prefix = f"{out_name}_prediction_2020"
    os.makedirs(out_prefix, exist_ok=True)

    da_mask = rioxarray.open_rasterio(path_tif, lock=False)
    ij_lst = [(i, j) for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))
              for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))]
    # ij_lst = [(1, 30), (8, 114)]
    print(ij_lst)

    # Parallel(n_jobs=-1, prefer="threads")(
    Parallel(n_jobs=-1, )(
        delayed(data_catest_prediction)(
            ij,
            chunk_size,
            path_tif,
            x_prep_lst,
            k_lst,
            model_lst,
            bands=np.arange(31),
            mask_band=mask_band,
            lc_band=lc_band,
            nbands_out=5,
            patchsize=(1, 1),
            strides=(1, 1),
            yprep_model=scale_y,
            out_name=f"{out_prefix}/tile"
        ) for ij in tqdm(ij_lst, desc='Main'))

    out_file = f"{out_prefix}_mosaic.vrt"
    flist = f'{out_prefix}/tile*.tif'
    in_files = glob.glob(flist)
    build_vrt_mosaic(in_files, out_file)

    cog_file = out_file.replace(".vrt", ".tif")
    cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
           f"-co PREDICTOR=2 -co NUM_THREADS=16"
    os.system(cmmd)

