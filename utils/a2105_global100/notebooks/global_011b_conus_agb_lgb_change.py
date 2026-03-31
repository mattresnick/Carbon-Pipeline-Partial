# conus agb using FIA data only (change detection 2015->2020)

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
    load_tf_xxy,
    write_tfdata_change, write_tfdata_nochange,
    data_change_prediction,
    get_layers,
    data_catest_prediction,
    data_train_lgbbc,
    StackRegressor,
    density_scatter_plot,
    residual_box_plot,
    residual2_box_plot,
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE


def mask_fun2(da_lst):
    da0 = da_lst[0]
    for i in range(len(da_lst)-1):
        da_lst[i+1]['y'] = da0.y.values
        da_lst[i+1]['x'] = da0.x.values
    da0s = da_lst[1][0:2,:,:].sum(dim='band')  # gfc
    da0f = da_lst[1][2:3,:,:].sum(dim='band')  # fire
    da1s = (da_lst[1][4,:,:] - da_lst[1][3,:,:].values) / da_lst[1][3,:,:].values
    da2s = (da_lst[1][6,:,:] - da_lst[1][5,:,:].values) / da_lst[1][5,:,:].values
    da2 = da_lst[0].where((da0s==0) & (da0f==0) & (da1s>-0.2) & (da1s<0.2) & (da2s>-0.2) & (da2s<0.2), -9999)
    return da2


def raster_opts(file_lst, exec_fun, n_block, out_prefix, n_jobs=12):
    da0 = rioxarray.open_rasterio(file_lst[0], chunks=(-1, 3000, 3000))
    y_lst = np.linspace(0, da0.shape[1], n_block).astype(int)
    x_lst = np.linspace(0, da0.shape[2], n_block).astype(int)
    dim_y_lst = [(y_lst[i], y_lst[i+1]) for i in range(len(y_lst) - 1)]
    dim_x_lst = [(x_lst[i], x_lst[i+1]) for i in range(len(x_lst) - 1)]
    dim_y_arr = [dim_y_lst[i] for i in range(len(dim_y_lst)) for j in range(len(dim_x_lst))]
    dim_x_arr = [dim_x_lst[j] for i in range(len(dim_y_lst)) for j in range(len(dim_x_lst))]
    out_lst = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(gedi_functions.block_process)(
            dim_y_arr[i_dim],
            dim_x_arr[i_dim],
            file_lst,
            exec_fun,
            out_name=out_prefix
        ) for i_dim in tqdm(range(len(dim_x_arr))))
    out_file = f"{out_prefix}.vrt"
    gedi_functions.build_vrt_mosaic(out_lst, out_file)
    return out_file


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


if __name__ == "__main__":
    start = time.time()

    os.chdir("/work/x_layers")
    # out_file = 'All_Xlc_VIs_2020.vrt'
    # in_file = [
    #     'All_Xlc_Layers_2020.vrt',
    #     'l8_ndvi_2020.vrt',
    #     'l8_qdvi_2020.vrt',
    # ]
    # in_fname = 'merge_list.txt'
    # with open(in_fname, 'w') as f:
    #     f.writelines("%s\n" % i for i in in_file)
    # rt.build_stack_vrt(in_fname, out_file)
    #
    # ref_file = "conus_l8_ndvi_2015.tif"
    # us_file = "conus_Xlc_VIs_2020.tif"
    # rt.raster_clip(ref_file, out_file, us_file)

    # ref_file = "conus_l8_ndvi_2015.tif"
    # out_file = "conus_Xlc_VIs_2015.vrt"
    # us_file = "conus_Xlc_VIs_2015.tif"
    # rt.raster_clip(ref_file, out_file, us_file)

    # os.chdir("/work/x_layers")
    # out_file = 'gfc_mcd64_ndvi_qdvi_1520.vrt'
    # in_file = [
    #     "gfc_lossgain_reg.tif",
    #     "mcd64_annual_2105_20_100m.tif",
    #     "l8_ndvi_2015.vrt",
    #     "l8_ndvi_2020.vrt",
    #     "l8_qdvi_2015.vrt",
    #     "l8_qdvi_2020.vrt",
    # ]
    # in_fname = 'merge_list.txt'
    # with open(in_fname, 'w') as f:
    #     f.writelines("%s\n" % i for i in in_file)
    # rt.build_stack_vrt(in_fname, out_file)
    #
    # ref_file = "conus_Xlc_VIs_2020.tif"
    # us_file = "gfc_mcd64_ndvi_qdvi_1520_conus.tif"
    # rt.raster_clip(ref_file, out_file, us_file)


    os.chdir("/work")
    output_dir = 'output/global_011b_change'
    train_dir = 'output/global_011b_change/training'
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(train_dir, exist_ok=True)

    pix_size = 0.0009  # ~100m resolution
    offsets = 0.0000 + pix_size * np.array([0.01])
    width = np.array([1])
    res = [100]
    bands1 = list(range(11))
    bands2 = list(range(6))
    lc_band = 4


    # setup training
    z0_file = f"output/global_006d_agblc_model_prediction_2015_mosaic.tif"
    out_prefix = "output/conus_011b_agblc_prediction_2015_nochange_mask"
    # input_lst = [
    #     "output/global_006d_agblc_model_prediction_2015_mosaic.tif",
    #     "x_layers/gfc_mcd64_ndvi_qdvi_1520_conus.tif",
    # ]
    # raster_opts(input_lst, mask_fun2, 40, out_prefix)
    print('ok!')


    lat0 = [[23, 50], ]
    lon0 = [[-126, 66], ]

    responses = ['z1',]
    # sample_n = [2500000, ]
    # df_lst = []
    # for i in [0, ]:
    #     df1 = gedi_functions.get_random_loc(lat0[i], lon0[i], f"{out_prefix}.vrt", n1=sample_n[i])
    #     print(df1.shape)
    #     df_lst.append(df1)
    #
    #     path_tif_15 = f"x_layers/conus_Xlc_VIs_2015.tif"
    #     path_tfrecord_15 = f"{train_dir}/training_008_x2015"
    #     X_15, y_15 = get_layers(path_tif_15, path_tfrecord_15, df1,
    #                             width[0], offsets[0], pix_size, bands1, responses,
    #                             locations=('y1', 'x1'), batch_size=50000, n_jobs=-1)
    #
    #     path_tif_20 = f"x_layers/conus_Xlc_VIs_2020.tif"
    #     path_tfrecord_20 = f"{train_dir}/training_008_x2020"
    #     X_20, y_20 = get_layers(path_tif_20, path_tfrecord_20, df1,
    #                             width[0], offsets[0], pix_size, bands2, responses,
    #                             locations=('y1', 'x1'), batch_size=50000, n_jobs=-1)
    #
    #     n1 = np.sqrt(X_15.shape[0]).astype(int) // 1
    #     n2 = np.sqrt(X_15.shape[0]).astype(int) // 3
    #     print(f"Change N = {n1 * n2}")
    #     id1 = np.random.choice(X_15.shape[0], n1, replace=False)
    #     Parallel(n_jobs=-1)(
    #         delayed(write_tfdata_change)(
    #             X_15, X_20[:,:,:,:-2], y_15, i_change,
    #             np.random.choice(X_15.shape[0], n2, replace=False),
    #             f"{train_dir}/training_011b_X15X20y15_r{i}",
    #         ) for i_change in id1[:n1]
    #     )
    #     print(f"No Change N = {X_15.shape[0]}")
    #     write_tfdata_nochange(X_15, X_20[:,:,:,:-2], y_15, f"{train_dir}/training_011b_X15X20y15_r{i}")
    #
    # #     # df_all = pd.concat(df_lst, ignore_index=True)
    # # df_all.to_csv(f"{train_dir}/training_change1520_locations14.csv")

    # train lightgbm
    batch_size = 50000
    # train_tfrecord = f"{train_dir}/training_011b_X15X20y15*.tfrecord"
    # ds = load_tf_xxy(
    #     train_tfrecord,
    #     x1_features="cnn_input",
    #     x2_features="y0_input",
    #     y_feature="dy_output",
    #     x_width=(width[0], width[0], len(bands1)+2+len(bands2)),
    #     y_width=(len(responses),),
    #     compression="",
    #     n_jobs=-1
    # )
    # ds1 = ds.batch(batch_size=batch_size).prefetch(AUTOTUNE)
    # Parallel(n_jobs=-1)(
    #     delayed(tf_to_csv)(
    #         ituple[0],
    #         ituple[1],
    #         f"{train_dir}/training_011b_X15X20y15",
    #         responses=['agb', ],
    #     ) for ituple in enumerate(ds1.as_numpy_iterator())
    # )

    df = dd.read_csv(f"{train_dir}/training_011b_X15X20y15*.csv").compute()
    print(df.columns)
    y = df.loc[:, ['agb']].values
    X = df.loc[:, 'X0':'X19'].values
    # X = df.drop(['agb'], axis=1).values
    print(X.shape)

    estimators = [
        ("scale", StandardScaler()),
        ("impute", SimpleImputer()),
        # ("pca", MiniBatchSparsePCA(n_jobs=-1)),
    ]
    pipe0 = Pipeline(estimators)
    pipe0.fit(X)
    pickle.dump([pipe0, ], open(f"{output_dir}/global_011b_x_preprocessing_mdl.pkl", "wb"))
    x_prep_lst = pickle.load(open(f"{output_dir}/global_011b_x_preprocessing_mdl.pkl", "rb"))
    X_new = x_prep_lst[0].transform(X)

    out_prefix = f"{output_dir}/global_011b_agb_model"
    model_regress, y0, yhat = data_train_lgbbc(X_new, y, outname=f"{out_prefix}")
    model_regress.load_models(outname=f"{out_prefix}_training.pkl")

    # predictions
    chunk_size = 3000
    mask_band = lc_band
    out_prefix = f"{output_dir}/global_011b_agb/global_011b_agb_model_prediction"
    os.makedirs(f"{output_dir}/global_011b_agb/", exist_ok=True)

    path_tif_15 = f"x_layers/conus_Xlc_VIs_2015.tif"
    path_tif_20 = f"x_layers/conus_Xlc_VIs_2020.tif"
    da_mask = rioxarray.open_rasterio(path_tif_15, lock=False)
    ij_lst = [(i, j) for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))
              for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))]
    # ij_lst = [(i, j) for i in range(28)
    #           for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))]
    print(ij_lst)

    # Parallel(n_jobs=-1, prefer="threads")(
    Parallel(n_jobs=1, )(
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
            scale=1,
            valid_min=0,
            out_name=out_prefix
        ) for ij in tqdm(ij_lst, desc='Main'))


    out_file = f"output/global_011b_agb_model_prediction_mosaic.vrt"
    flist = f'{out_prefix}*.tif'
    in_files = glob.glob(flist)
    gedi_functions.build_vrt_mosaic(in_files, out_file)


    cog_file = out_file.replace(".vrt", ".tif")
    cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
           f"-co PREDICTOR=2 -co NUM_THREADS=16"
    os.system(cmmd)

    # cmmd = f"aws configure set default.s3.max_concurrent_requests 64"
    # os.system(cmmd)
    # cmmd = f"aws s3 cp {cog_file} " \
    #        f"s3://access-jpl-xu-sagemaker-01/global_100m/{cog_file}"
    # os.system(cmmd)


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
    # cmmd = f"aws s3 sync output/ s3://access-jpl-xu-sagemaker-01/global_100m/global_011b_change_agb1520/"
    # os.system(cmmd)



# da0 = rioxarray.open_rasterio('global_006d_agblc_model_prediction_2015_mosaic.tif')
# da1 = rioxarray.open_rasterio('global_011b_agb_model_prediction_mosaic.tif')
# da2 = da0 + da1
# da3 = da2.where(da2>-5000, -9999)
# da4 = da3.where((da3>0) | (da3==-9999), 0)
# da4 = da4.rio.set_nodata(-9999)
# da4.rio.to_raster('conus_011b_agb_prediction_2020.tif')

