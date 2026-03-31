# 008 lgb train global 100m (change detection)
import glob
import os
import pickle
import sys
import time

import dask.dataframe as dd
import learn2map.raster_tools as rt
import numpy as np
import pandas as pd
import rioxarray
import tensorflow as tf
import urllib3
import xarray as xr
from joblib import Parallel, delayed
from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
)
from tqdm import tqdm

sys.path.append('/access-jpl-xu-sagemaker-01/codes/a2105_global100')
from a2105_global100.ml_functions import (
    regression_tfrecord_from_df,
    get_layers,
    write_tfdata_change, write_tfdata_nochange,
    load_tf,
    load_tf_xxy,
    data_change_prediction,
    data_train_lgbbc,
    StackRegressor,
)
from a2105_global100 import gedi_functions

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE


def save_geotiff_0(da1, out_name="20022017"):
    if out_name[-4:]=='.tif':
        out_name = out_name[:-4]
    out_file1 = f"{out_name}.nc"
    ds1 = xr.Dataset({"da": da1})
    ds1.to_netcdf(out_file1)
    out_file2 = out_file1.replace(".nc", ".tif")
    gdal_cmmd = (
        f"gdal_translate -of GTiff -ot Float32 -co COMPRESS=DEFLATE -co PREDICTOR=2 "
        f'-a_srs EPSG:4326 '
        f'NETCDF:"{out_file1}":da "{out_file2}"'
    )
    # subprocess.check_output(gdal_cmmd, shell=True)
    os.system(gdal_cmmd)
    os.remove(out_file1)


def build_vrt_mosaic(in_file, out_file):
    in_fname = 'merge_list.txt'
    with open(in_fname, 'w') as f:
        f.writelines("%s\n" % i for i in in_file)
    command = f'gdalbuildvrt -overwrite -input_file_list {in_fname} {out_file}'
    print(command)
    output = os.system(command)
    print(output)


def get_random_loc(lat1, lon1, z1_file, n1=80000):
    y0 = np.random.uniform(lat1[0], lat1[1], n1)
    x0 = np.random.uniform(lon1[0], lon1[1], n1)
    lc0 = xr.open_rasterio(z1_file)[0, :, :]
    ind = lc0.sel(y=xr.DataArray(y0, dims='z'),
                  x=xr.DataArray(x0, dims='z'),
                  method='nearest')
    y1 = y0[(ind.values > 0)]
    x1 = x0[(ind.values > 0)]
    z1 = ind.values[(ind.values > 0)]
    print(z1.shape)
    df_all = pd.DataFrame(np.stack([y1, x1, z1], axis=-1),
                          columns=['y1', 'x1', 'z1'])
    return df_all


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


def block_process(dim_y, dim_x, file_lst, array_fun, out_name='tmp'):
    os.makedirs(out_name, exist_ok=True)
    out_file = f"{out_name}/tile_{dim_y[0]}_{dim_x[1]}.tif"
    da_lst = []
    for in_file in file_lst:
        da0 = rioxarray.open_rasterio(in_file, lock=False)
        da1 = da0[:, dim_y[0]:dim_y[1], dim_x[0]:dim_x[1]]
        da_lst.append(da1)
    da_out = array_fun(da_lst)
    # print(da_out)
    da2 = xr.DataArray(data=da_out, coords=(da_out.band, da_out.y, da_out.x), dims=('band', 'y', 'x'))
    da2 = da2.rio.set_crs(da_lst[0].rio.crs)
    da2 = da2.rio.set_nodata(-9999)
    da2.rio.to_raster(out_file, compress='DEFLATE', predictor=2)
    return out_file


def mask_fun1(da_lst):
    da0s = da_lst[0].sum(dim='band')
    da2 = da_lst[1].where(da0s==0, -9999)
    return da2


def mask_fun2(da_lst):
    da0 = da_lst[0]
    for i in range(len(da_lst)-1):
        da_lst[i]['y'] = da0.y.values
        da_lst[i]['x'] = da0.x.values
    da0s = da_lst[0].sum(dim='band')  # gfc
    da0f = da_lst[1].sum(dim='band')  # fire
    da1s = (da_lst[3][0,:,:] - da_lst[2][0,:,:].values) / da_lst[2][0,:,:].values
    da2s = (da_lst[5][0,:,:] - da_lst[4][0,:,:].values) / da_lst[4][0,:,:].values
    da2 = da_lst[6].where((da0s==0) & (da0f==0) & (da1s>-0.2) & (da1s<0.2) & (da2s>-0.2) & (da2s<0.2), -9999)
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
        delayed(block_process)(
            dim_y_arr[i_dim],
            dim_x_arr[i_dim],
            file_lst,
            exec_fun,
            out_name=out_prefix
        ) for i_dim in tqdm(range(len(dim_x_arr))))
    out_file = f"{out_prefix}.vrt"
    build_vrt_mosaic(out_lst, out_file)
    return out_file


def ndvi_fun(da_lst):
    red = da_lst[0][0:1,:,:]
    nir = da_lst[0][1:2,:,:]
    ndvi = (nir-red.values)/(nir+red.values)
    return ndvi


def qdvi_fun(da_lst):
    red = da_lst[0][4:5,:,:]  # HH
    nir = da_lst[0][5:6,:,:]  # HV
    ndvi = 4 * nir/(nir+red.values)
    return ndvi


if __name__ == "__main__":
    start = time.time()
    os.chdir("/work")
    output_dir = 'output/global_008_change'
    train_dir = 'output/global_008_change/training'
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(train_dir, exist_ok=True)

    pix_size = 0.0009  # ~100m resolution
    offsets = 0.0000 + pix_size * np.array([0.01])
    width = np.array([1])
    res = [100]
    bands1 = [0, 1, 2, 3, 4, 5, 6, 7]
    bands2 = [0, 1, 2, 3, 4, 5]


    # setup training
    z0_file = f"output/global_006c_agblc_model_prediction_2015_mosaic.tif"
    # z0_file = f"output/global_006c_agblc_mean_prediction_2015_cog.tif"
    # lc0_file = "x_layers/gfc_lossgain.vrt"
    # lc1_file = "x_layers/gfc_lossgain_reg.tif"
    # # rt.raster_clip(z0_file, lc0_file, lc1_file, out_format="Byte", srcnodata=255, dstnodata=255)
    #
    # out_prefix = "x_layers/l8_ndvi_2015"
    # raster_opts(["x_layers/All_Xlc_Layers_2015.vrt"], ndvi_fun, 40, out_prefix)
    # # cmmd = f"gdal_translate {out_prefix}.vrt {out_prefix}.tif -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
    # #        f"-co PREDICTOR=2 -co NUM_THREADS=12 -ot Int16"
    # # os.system(cmmd)
    #
    # out_prefix = "x_layers/l8_ndvi_2020"
    # raster_opts(["x_layers/All_Xlc_Layers_2020.vrt"], ndvi_fun, 40, out_prefix)

    # out_prefix = "x_layers/l8_qdvi_2015"
    # raster_opts(["x_layers/All_Xlc_Layers_2015.vrt"], qdvi_fun, 40, out_prefix)
    # out_prefix = "x_layers/l8_qdvi_2020"
    # raster_opts(["x_layers/All_Xlc_Layers_2020.vrt"], qdvi_fun, 40, out_prefix)

    out_prefix = "output/global_006c_agblc_prediction_2015_nochange_mask"
    # input_lst = [
    #     "x_layers/gfc_lossgain_reg.tif",
    #     "x_layers/mcd64_annual_2105_20_100m.tif",
    #     "x_layers/l8_ndvi_2015.vrt", "x_layers/l8_ndvi_2020.vrt",
    #     "x_layers/l8_qdvi_2015.vrt", "x_layers/l8_qdvi_2020.vrt",
    #     "output/global_006c_agblc_model_prediction_2015_mosaic.tif",
    # ]
    # raster_opts(input_lst, mask_fun2, 40, out_prefix)


    print('ok!')

    lat0 = [[-59, 85], [-15, 10], [-5, 6], [-12, 7],
            [-2, 6], [-5, 3], [26, 43], [47, 60],
            [33, 54], [29, 51], [62, 71],
            [52, 70], [47, 60], [54, 72],
            ]
    lon0 = [[-176, 180], [-80, -45], [8, 30], [95, 163],
            [-50, -58], [8.5, 16], [70, 99], [106, 138],
            [-130, -104], [-88, -73], [0, 37],
            [-165, -128], [-96, -70], [72, 128],
            ]

    responses = ['z1',]
    # sample_n = [1500000,400000,400000,400000, 500000, 400000, 400000, 400000,
    #             400000, 400000, 400000, 400000, 400000, 400000, ]
    # df_lst = []
    # for i in [0,1,2,3,4,5,6,7,12]:
    # # for i in range(8, len(sample_n)):
    #     df1 = gedi_functions.get_random_loc(lat0[i], lon0[i], f"{out_prefix}.tif", n1=sample_n[i])
    #     print(df1.shape)
    #     df_lst.append(df1)
    #
    #     path_tif_15 = f"x_layers/All_Xlc_Layers_2015.vrt"
    #     path_tfrecord_15 = f"{train_dir}/training_008_x2015"
    #     X_15, y_15 = get_layers(path_tif_15, path_tfrecord_15, df1,
    #                             width[0], offsets[0], pix_size, bands1, responses,
    #                             locations=('y1', 'x1'), batch_size=50000, n_jobs=-1)
    #
    #     path_tif_20 = f"x_layers/All_Xlc_Layers_2020.vrt"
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
    #             f"{train_dir}/training_008_X15X20y15_r{i}",
    #         ) for i_change in id1[:n1]
    #     )
    #     print(f"No Change N = {X_15.shape[0]}")
    #     write_tfdata_nochange(X_15, X_20[:,:,:,:-2], y_15, f"{train_dir}/training_008_X15X20y15_r{i}")
    #
    # df_all = pd.concat(df_lst, ignore_index=True)
    # df_all.to_csv(f"{train_dir}/training_change1520_locations14.csv")


    # train lightgbm
    batch_size = 50000
    train_tfrecord = f"{train_dir}/training_008_X15X20y15*.tfrecord"
    ds = load_tf_xxy(
        train_tfrecord,
        x1_features="cnn_input",
        x2_features="y0_input",
        y_feature="dy_output",
        x_width=(width[0], width[0], len(bands1)+2+len(bands2)),
        y_width=(len(responses),),
        compression="",
        n_jobs=-1
    )
    ds1 = ds.batch(batch_size=batch_size).prefetch(AUTOTUNE)
    Parallel(n_jobs=-1)(
        delayed(tf_to_csv)(
            ituple[0],
            ituple[1],
            f"{train_dir}/training_008_X15X20y15",
            responses=['agb', ],
        ) for ituple in enumerate(ds1.as_numpy_iterator())
    )

    df = dd.read_csv(f"{train_dir}/training_008_X15X20y15*.csv").compute()
    y = df.loc[:, ['agb']].values
    X = df.loc[:, 'X0':'X16'].values
    # X = df.drop(['agb'], axis=1).values
    print(X.shape)

    estimators = [
        ("scale", StandardScaler()),
        ("impute", SimpleImputer()),
        ("pca", MiniBatchSparsePCA(n_jobs=-1)),
    ]
    pipe0 = Pipeline(estimators)
    pipe0.fit(X)
    pickle.dump([pipe0, ], open(f"{output_dir}/global_008_x_preprocessing_mdl.pkl", "wb"))
    x_prep_lst = pickle.load(open(f"{output_dir}/global_008_x_preprocessing_mdl.pkl", "rb"))
    X_new = pipe0.transform(X)

    out_prefix = f"{output_dir}/global_008_agb_model"
    _, y0, yhat = data_train_lgbbc(X_new, y, outname=f"{out_prefix}")
    model_regress = StackRegressor(X_new, y)
    model_regress.load_models(outname=f"{out_prefix}_training.pkl")
    model_regress.meta_model_biascorr(X=X_new, y=y, k=3)
    model_regress.save_models(outname=f"{out_prefix}_X.pkl")
    # model_regress.load_models(outname=f"{out_prefix}_X.pkl")


    # predictions
    chunk_size = 3000
    mask_band = -1
    out_prefix = f"{output_dir}/global_008_agb/global_008_agb_model_prediction"
    os.makedirs(f"{output_dir}/global_008_agb/", exist_ok=True)

    path_tif_15 = f"x_layers/All_Xlc_Layers_2015.vrt"
    path_tif_20 = f"x_layers/All_Xlc_Layers_2020.vrt"
    da_mask = rioxarray.open_rasterio(path_tif_15, lock=False)
    # ij_lst = [(i, j) for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))
    #           for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))]
    ij_lst = [(i, j) for i in range(28)
              for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))]
    print(ij_lst)

    # Parallel(n_jobs=-1, prefer="threads")(
    Parallel(n_jobs=-1, )(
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
            out_name=out_prefix
        ) for ij in tqdm(ij_lst, desc='Main'))


    out_file = f"output/global_008_agb_model_prediction_mosaic.vrt"
    flist = f'{out_prefix}*.tif'
    in_files = glob.glob(flist)
    build_vrt_mosaic(in_files, out_file)


    cog_file = out_file.replace(".vrt", ".tif")
    cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
           f"-co PREDICTOR=2 -co NUM_THREADS=16"
    os.system(cmmd)
    #
    # cmmd = f"aws configure set default.s3.max_concurrent_requests 64"
    # os.system(cmmd)
    # cmmd = f"aws s3 cp {cog_file} " \
    #        f"s3://access-jpl-xu-sagemaker-01/global_100m/{cog_file}"
    # os.system(cmmd)


    region_names = ['NAmerica','SAmerica','Africa','Europe','Asia','Oceania']
    bounds = [
        '-180 86 -30 13',
        '-180 13 -30 -60',
        '-30 38 60 -60',
        '-30 86 60 10',
        '60 86 180 5',
        '60 5 180 -60',
    ]

    def clip_regions(i):
        reg_file = cog_file.replace(".tif", f"_{region_names[i]}.tif")
        cmmd = f"gdal_translate {cog_file} {reg_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
               f"-co PREDICTOR=2 -co NUM_THREADS=16 -projwin {bounds[i]}"
        os.system(cmmd)

    Parallel(n_jobs=-1, )(
        delayed(clip_regions)(
            i
        ) for i in tqdm(range(len(region_names)), desc='Main'))

    cmmd = f"aws s3 sync output/ s3://access-jpl-xu-sagemaker-01/global_100m/global_008_change_agb1520/"
    os.system(cmmd)
