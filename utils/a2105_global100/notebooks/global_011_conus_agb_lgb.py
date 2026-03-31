# conus agb using FIA data only

import os
import pickle
import sys
import time
import glob
import xarray as xr
from tqdm import tqdm
import matplotlib.pyplot as plt
import missingno as msno
import dask.dataframe as dd
import numpy as np
import pandas as pd
import tensorflow as tf
import rioxarray
import urllib3
from joblib import Parallel, delayed
from sklearn.model_selection import (
    train_test_split,
)
import seaborn as sns
from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
)
import learn2map.raster_tools as rt

sys.path.append('/access-jpl-xu-sagemaker-01/codes/a2105_global100')
from a2105_global100 import gedi_functions
from a2105_global100.ml_functions import (
    CategoryEstimator,
    regression_tfrecord_from_df,
    load_tf,
    data_catest_prediction,
    data_train_lgbbc,
    StackRegressor,
    density_scatter_plot,
    residual_box_plot,
    residual2_box_plot,
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE



if __name__ == "__main__":
    start = time.time()
    # os.chdir("/work/x_layers")
    #
    # out_file = 'conus_Xlc_VIs_2015.vrt'
    # in_file = [
    #     'conus_Xlc_2015.tif',
    #     'conus_l8_ndvi_2015.tif',
    #     'conus_l8_qdvi_2015.tif',
    # ]
    # in_fname = 'merge_list.txt'
    # with open(in_fname, 'w') as f:
    #     f.writelines("%s\n" % i for i in in_file)
    # rt.build_stack_vrt(in_fname, out_file)

    os.chdir("/work")
    path_tif = f"x_layers/conus_Xlc_VIs_2015.vrt"
    fname = f"glas_lidar/source/agb_combined/agb_all_20211006_corrected_mangrove10pct_conus.csv"   # correction of woodlands
    pix_size = 0.0009  # ~100m resolution
    offsets = 0.0000 + pix_size * np.array([0.01])
    width = np.array([1])
    res = [100]
    bands = list(range(11))
    lc_band = -5

    train_prefix = "training_011_agblc"
    # df0 = pd.read_csv(fname).astype(float)
    # dim0 = df0.shape[0]
    # print(df0.shape)
    # path_tfrecord_prefix = f"glas_lidar/tfrecords/{train_prefix}"
    #
    # print(f"number of records: {dim0}")
    # nchunks = 50
    #
    # k = 0
    # i_lst = np.linspace(0, dim0, nchunks, dtype=int).tolist()
    # Parallel(n_jobs=16)(
    #     delayed(regression_tfrecord_from_df)(
    #         df0.iloc[i_lst[i]:i_lst[i + 1], :],
    #         path_tif,
    #         f"{path_tfrecord_prefix}_i{i_lst[i]}.tfrecord",
    #         bands=bands,
    #         x_cols="xvar",
    #         y_cols="yvar",
    #         response=['agb', 'weight'],
    #         loc=("lat", "lon"),
    #         offset=(-offsets[k], offsets[k]),
    #         blocksize=(width[k], width[k]),
    #         pix_size=pix_size,
    #     ) for i in range(len(i_lst) - 1))

    # print(time.time() - start)
    #
    # # pretrain lightgbm
    # path_tfrecord = f"glas_lidar/tfrecords/{train_prefix}_i*.tfrecord"
    #
    # def tf_to_csv(j, element, outname):
    #     arr = np.concatenate([element[1], element[0].reshape(element[1].shape[0], -1)], axis=1)
    #     col_names = ['agb', 'weight'] + \
    #                 [f'X{i}' for i in range(len(bands) + 2)]
    #     df1 = pd.DataFrame(arr, columns=col_names)
    #     df1.to_csv(f"{outname}_i{j}.csv")
    #
    #
    # k = 0
    # ds = load_tf(
    #     path_tfrecord,
    #     x_features="xvar",
    #     y_feature="yvar",
    #     x_width=(width[k], width[k], len(bands) + 2),
    #     y_width=(2,),
    #     # compression="ZLIB",
    #     compression="",
    #     n_jobs=-1
    # )
    # list_n = Parallel(n_jobs=-1, prefer="threads")(
    #     delayed(int)(1) for _ in tqdm(ds))
    # print(f'number of records: {sum(list_n)}')
    #
    # ds1 = ds.batch(45000).prefetch(AUTOTUNE)
    #
    # Parallel(n_jobs=-1)(
    #     delayed(tf_to_csv)(
    #         ituple[0],
    #         ituple[1],
    #         f'glas_lidar/csvs/{train_prefix}',
    #     ) for ituple in enumerate(ds1.as_numpy_iterator())
    # )


    # train lightgbm
    # df = dd.read_csv(f"glas_lidar/csvs/{train_prefix}_*.csv").compute()
    # print(df.columns)
    #
    # # fig, ax = plt.subplots(figsize=[8, 3])
    # # msno.matrix(df)
    # # plt.savefig("output/global_006d_agbxlc_missing_info_plot.png", dpi=300, bbox_inches='tight')
    #
    # # get FIA only
    # X = df.loc[:, 'X0':'X12'].values[df.weight==3]
    # y = df.loc[:, ['agb', 'weight']].values[df.weight==3]
    # print(X.shape)
    #
    # gain_loss = f"/work/x_layers/conus_gfc_lossgain.tif"
    # da_mask = rioxarray.open_rasterio(gain_loss, lock=False, chunks=(-1, 3000, 3000))
    # y0 = xr.DataArray(X[:,-2], dims="points")
    # x0 = xr.DataArray(X[:,-1], dims="points")
    # da = da_mask.sel(x=x0, y=y0, method="nearest", tolerance=pix_size*1.0)
    # da_sum = da.sum(dim="band").compute().values
    # X = X[da_sum<0.1, :]
    # y = y[da_sum<0.1, :]
    # print(X.shape)
    # df_col = ['agb', 'weight'] + [f'X{i}' for i in range(13)]
    # df = pd.DataFrame(np.concatenate([y, X], axis=1), columns=df_col)
    # df.to_csv('/work/glas_lidar/source/agb_combined/agb_all_20211006_corrected_mangrove10pct_conus_nochange.csv')

    df = pd.read_csv('/work/glas_lidar/source/agb_combined/agb_all_20211006_corrected_mangrove10pct_conus_nochange.csv', index_col=0)
    print(df[(df.X8>0) & (df.X8<150)].shape)
    cats = df.X8.unique()
    cats.sort()
    df_lst = []
    for k in cats:
        print(k)
        if ((k>=6) and (k<=11)):
            # thres = df.agb[df.X8==k].quantile(0.9)
            thres = df.agb[df.X8==k].quantile(0.95)
        elif (k==100):
            thres = df.agb[df.X8==k].quantile(0.8)
        else:
            # thres = df.agb[df.X8 == k].quantile(0.999)
            thres = 800
        print(thres)
        df1 = df.loc[(df.agb<=thres) & (df.X8==k), :]
        print(df1.shape)
        df_lst.append(df1)
    df2 = pd.concat(df_lst, ignore_index=True)

    X = df2.loc[:, 'X0':'X12'].values
    y = df2.loc[:, ['agb']].values
    print(X.shape)

    estimators = [
        ("scale", StandardScaler()),
        ("impute", SimpleImputer()),
        ("pca", MiniBatchSparsePCA(n_jobs=-1)),
    ]
    # pipe0 = Pipeline(estimators)
    # pipe0.fit(X)
    # pickle.dump([pipe0, ], open("output/global_011_x_preprocessing_mdl.pkl", "wb"))
    x_prep_lst = pickle.load(open("output/global_011_x_preprocessing_mdl.pkl", "rb"))
    pipe0 = x_prep_lst[0]
    X_new = pipe0.transform(X)
    X_lc = X[:, lc_band]
    X_lc[(X_lc==12) & (X[:,-1]>-30) & (X[:,-1]<60)] = 13
    X_lc[(X_lc==12) & (X[:,-1]>60)] = 14
    X_lc[(X_lc==22) & (X[:,-1]>60)] = 32

    out_prefix = "output/global_011_agblc_model"
    cat_lst = [1,  3,  4,  5,  6,  7,  9,  100]
    model_lst = []
    y0_lst = []
    yhat_lst = []
    for k in cat_lst:
        X1 = X_new[X_lc == k, :]
        print(f"{k}: {X1.shape}")
        y1 = y[X_lc == k, :]
        # _, y0, yhat = data_train_lgbbc(X1, y1, outname=f"{out_prefix}_cat{k}")
        # y0_lst.append(y0)
        # yhat_lst.append(yhat)
        model_regress = StackRegressor(X1, y1)
        # model_regress.load_models(outname=f"{out_prefix}_cat{k}_training.pkl")
        # model_regress.meta_model_biascorr(X=X1, y=y1, k=3)
        # model_regress.save_models(outname=f"{out_prefix}_cat{k}_X.pkl")
        model_regress.load_models(outname=f"{out_prefix}_cat{k}_X.pkl")
        model_lst.append(model_regress)
    #     df_test_cat = pd.DataFrame({'y_test': y0[:, 0], 'y_pred': yhat[:, 0]})
    #     df_test_cat.to_csv(f"{out_prefix}_cat{k}_testdata.csv")
    #
    # y_test = np.concatenate(y0_lst, axis=0)
    # y_pred = np.concatenate(yhat_lst, axis=0)
    #
    # for i in range(y_test.shape[1]):
    #     y0 = y_test[:, i]
    #     if isinstance(y0, pd.core.series.Series):
    #         y0 = y0.values
    #     r2, rmse = density_scatter_plot(
    #         y0[~np.isnan(y0)],
    #         y_pred[~np.isnan(y0), i],
    #         file_name=f"{out_prefix}_all_scatter_i{i}.png",
    #     )
    #     residual_box_plot(
    #         y0[~np.isnan(y0)],
    #         y_pred[~np.isnan(y0), i],
    #         outname=f"{out_prefix}_all_resid_i{i}.png",
    #         floating=False,
    #     )
    #     residual2_box_plot(
    #         y0[~np.isnan(y0)],
    #         y_pred[~np.isnan(y0), i],
    #         outname=f"{out_prefix}_all_resid2_i{i}.png",
    #         floating=False,
    #     )


    # # predictions
    # chunk_size = 2500
    # mask_band = 7
    # out_prefix = "output/global_011_agblc_2015/global_011_agblc_model_prediction_2015"
    # os.makedirs("output/global_011_agblc_2015/", exist_ok=True)
    #
    # da_mask = rioxarray.open_rasterio(path_tif, lock=False)
    # ij_lst = [(i, j) for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))
    #           for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))]
    # # ij_lst = [(25, 168)]
    # print(ij_lst)
    #
    # # Parallel(n_jobs=-1, prefer="threads")(
    # Parallel(n_jobs=-1, )(
    #     delayed(data_catest_prediction)(
    #         ij,
    #         chunk_size,
    #         path_tif,
    #         x_prep_lst,
    #         cat_lst,
    #         model_lst,
    #         bands=bands,
    #         mask_band=mask_band,
    #         lc_band=lc_band,
    #         nbands_out=1,
    #         patchsize=(1, 1),
    #         strides=(1, 1),
    #         out_name=out_prefix
    #     ) for ij in tqdm(ij_lst, desc='Main'))
    #
    #
    # out_file = f"output/global_006d_agblc_model_prediction_2015_mosaic.vrt"
    # flist = f'{out_prefix}*.tif'
    # in_files = glob.glob(flist)
    # gedi_functions.build_vrt_mosaic(in_files, out_file)
    #
    #
    # cog_file = out_file.replace(".vrt", ".tif")
    # cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
    #        f"-co PREDICTOR=2 -co NUM_THREADS=16"
    # os.system(cmmd)
    #
    # cmmd = f"aws configure set default.s3.max_concurrent_requests 64"
    # os.system(cmmd)
    # cmmd = f"aws s3 sync output/ s3://access-jpl-xu-sagemaker-01/global_100m/conus_011_agblc_2015/"
    # os.system(cmmd)




    # predictions 2020
    chunk_size = 2500
    mask_band = 7
    out_prefix = "output/global_011_agblc_2020/conus_011_agblc_model_prediction_2020"
    os.makedirs("output/global_011_agblc_2020/", exist_ok=True)

    path_tif = f"x_layers/conus_Xlc_VIs_2020.tif"
    da_mask = rioxarray.open_rasterio(path_tif, lock=False)
    ij_lst = [(i, j) for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))
              for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))]
    # ij_lst = [(25, 168)]
    print(ij_lst)

    Parallel(n_jobs=-1, prefer="threads")(
    # Parallel(n_jobs=-1, )(
        delayed(data_catest_prediction)(
            ij,
            chunk_size,
            path_tif,
            x_prep_lst,
            cat_lst,
            model_lst,
            bands=bands,
            mask_band=mask_band,
            lc_band=lc_band,
            nbands_out=1,
            patchsize=(1, 1),
            strides=(1, 1),
            out_name=out_prefix
        ) for ij in tqdm(ij_lst, desc='Main'))


    out_file = f"output/conus_011_agblc_model_prediction_2020_mosaic.vrt"
    flist = f'{out_prefix}*.tif'
    in_files = glob.glob(flist)
    gedi_functions.build_vrt_mosaic(in_files, out_file)


    cog_file = out_file.replace(".vrt", ".tif")
    cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
           f"-co PREDICTOR=2 -co NUM_THREADS=16"
    os.system(cmmd)

    cmmd = f"aws configure set default.s3.max_concurrent_requests 64"
    os.system(cmmd)
    cmmd = f"aws s3 sync output/ s3://access-jpl-xu-sagemaker-01/global_100m/conus_011_agblc_2020/"
    os.system(cmmd)



    # region_names = ['NAmerica','SAmerica','Africa','Europe','Asia','Oceania']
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
    #            f"-co PREDICTOR=2 -co NUM_THREADS=16 -projwin {bounds[i]}"
    #     os.system(cmmd)
    #
    # Parallel(n_jobs=-1, )(
    #     delayed(clip_regions)(
    #         i
    #     ) for i in tqdm(range(len(region_names)), desc='Main'))
    #
    # cmmd = f"aws s3 sync output/ s3://access-jpl-xu-sagemaker-01/global_100m/global_006d_agblc_2015/"
    # os.system(cmmd)



    # os.chdir("F:\Projects\\a1902alostexture\conus")
    # df = pd.read_csv('hex_us2.csv')
    # df1 = df[['CRM_LIVE', 'us_mean','us6d_mean']]
    # df1 = df1.dropna()
    # df1 = df1[df1.CRM_LIVE > 10]
    # y0 = df1['CRM_LIVE'].values
    # fig, ax = plt.subplots(figsize=[6,4])
    # sns.histplot(y0)
    # plt.savefig('us_crm_live_histplot.png', dpi=300)
    # plt.close(fig)
    #
    # y_pred = df1['us_mean'].values / 10
    # r2, rmse = density_scatter_plot(
    #     y0[~np.isnan(y0)],
    #     y_pred[~np.isnan(y0)],
    #     file_name=f"us_yifan_agblive_scatter.png",
    # )
    # y_pred = df1['us6d_mean'].values / 10
    # r2, rmse = density_scatter_plot(
    #     y0[~np.isnan(y0)],
    #     y_pred[~np.isnan(y0)],
    #     file_name=f"us_006d_agblive_scatter.png",
    # )
    #
    #
    # df1 = df1[df1.CRM_LIVE > 100]
    # y0 = df1['CRM_LIVE'].values
    # y_pred = df1['us_mean'].values / 10
    # r2, rmse = density_scatter_plot(
    #     y0[~np.isnan(y0)],
    #     y_pred[~np.isnan(y0)],
    #     file_name=f"us_yifan_agblive_scatter100.png",
    # )
    # y_pred = df1['us6d_mean'].values / 10
    # r2, rmse = density_scatter_plot(
    #     y0[~np.isnan(y0)],
    #     y_pred[~np.isnan(y0)],
    #     file_name=f"us_006d_agblive_scatter100.png",
    # )
    #
    #
    # df1 = df1[df1.CRM_LIVE > 200]
    # y0 = df1['CRM_LIVE'].values
    # y_pred = df1['us_mean'].values / 10
    # r2, rmse = density_scatter_plot(
    #     y0[~np.isnan(y0)],
    #     y_pred[~np.isnan(y0)],
    #     file_name=f"us_yifan_agblive_scatter200.png",
    # )
    # y_pred = df1['us6d_mean'].values / 10
    # r2, rmse = density_scatter_plot(
    #     y0[~np.isnan(y0)],
    #     y_pred[~np.isnan(y0)],
    #     file_name=f"us_006d_agblive_scatter200.png",
    # )
