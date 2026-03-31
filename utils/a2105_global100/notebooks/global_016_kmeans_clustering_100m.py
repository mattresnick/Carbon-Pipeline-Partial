import os
import sys
import time

import learn2map.raster_tools as rt
import rioxarray
import tensorflow as tf
import urllib3
import pickle
import xarray as xr
from sklearn.cluster import MiniBatchKMeans
# from sklearn.preprocessing import (
#     StandardScaler,
# )
import dask.dataframe as dd
from dask_ml.cluster import KMeans
from dask_ml.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.append('/work/yy/codes/a2105_global100')
# from a2105_global100 import gedi_functions

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE


def build_vrt_mosaic(in_file, out_file):
    in_fname = 'merge_list.txt'
    with open(in_fname, 'w') as f:
        f.writelines("%s\n" % i for i in in_file)
    command = f'gdalbuildvrt -overwrite -input_file_list {in_fname} {out_file}'  # \
    # f' -r average'
    print(command)
    output = os.system(command)
    print(output)


def block_process(dim_y, dim_x, file_lst, array_fun, out_name='tmp', nodata=-9999):
    os.makedirs(out_name, exist_ok=True)
    out_file = f"{out_name}/tile_{dim_y[0]}_{dim_x[0]}.tif"
    if os.path.isfile(out_file):
        print(out_file)
        return out_file
    else:
        da_lst = []
        for in_file in file_lst:
            da0 = rioxarray.open_rasterio(in_file, lock=False)
            da1 = da0[:, dim_y[0]:dim_y[1], dim_x[0]:dim_x[1]]
            da_lst.append(da1)
        # print(in_file)
        da_out = array_fun(da_lst)
        # print(da_out)
        # print(da_out.values.dtype)
        da2 = xr.DataArray(data=da_out.values.astype('int16'), coords=(da_out.band, da_out.y, da_out.x), dims=('band', 'y', 'x'))
        da2 = da2.rio.set_crs(da_lst[0].rio.crs)
        da2 = da2.rio.set_nodata(nodata)
        da2.rio.to_raster(out_file, compress='DEFLATE', predictor=2)
        return out_file


def block_process_agg(dim_y, dim_x, file_lst, array_fun, out_name='tmp'):
    os.makedirs(out_name, exist_ok=True)
    out_file = f"{out_name}/tile_{dim_y[0]}_{dim_x[0]}.pqt"
    if os.path.isfile(out_file):
        print(out_file)
        return out_file
    else:
        da_lst = []
        for in_file in file_lst:
            da0 = rioxarray.open_rasterio(in_file, lock=False)
            da1 = da0[:, dim_y[0]:dim_y[1], dim_x[0]:dim_x[1]]
            da_lst.append(da1)
        df = array_fun(da_lst)
        df.to_parquet(out_file)
        return out_file


def raster_opts(file_lst, exec_fun, n_block, out_prefix, n_jobs=4):
    da0 = rioxarray.open_rasterio(file_lst[0], chunks=(-1, 3000, 3000))
    y_lst = np.linspace(0, da0.shape[1], n_block).astype(int)
    x_lst = np.linspace(0, da0.shape[2], n_block).astype(int)
    dim_y_lst = [(y_lst[i], y_lst[i + 1]) for i in range(len(y_lst) - 1)]
    dim_x_lst = [(x_lst[i], x_lst[i + 1]) for i in range(len(x_lst) - 1)]
    dim_y_arr = [dim_y_lst[i] for i in range(len(dim_y_lst)) for j in range(len(dim_x_lst))]
    dim_x_arr = [dim_x_lst[j] for i in range(len(dim_y_lst)) for j in range(len(dim_x_lst))]

    n_lst = np.arange(len(dim_x_arr))
    np.random.shuffle(n_lst)
    # out_lst = Parallel(n_jobs=n_jobs, prefer="threads")(
    out_lst = Parallel(n_jobs=n_jobs)(
        delayed(block_process)(
            dim_y_arr[i_dim],
            dim_x_arr[i_dim],
            file_lst,
            exec_fun,
            out_name=out_prefix,
            nodata=-9999,
        # ) for i_dim in tqdm(range(len(dim_x_arr))))
        ) for i_dim in tqdm(n_lst))
    out_file = f"{out_prefix}.vrt"
    build_vrt_mosaic(out_lst, out_file)
    return out_file


def raster_opts_agg(file_lst, exec_fun, n_block, out_prefix, n_jobs=-1):
    da0 = rioxarray.open_rasterio(file_lst[0], chunks=(-1, 3000, 3000))
    y_lst = np.linspace(0, da0.shape[1], n_block).astype(int)
    x_lst = np.linspace(0, da0.shape[2], n_block).astype(int)
    dim_y_lst = [(y_lst[i], y_lst[i + 1]) for i in range(len(y_lst) - 1)]
    dim_x_lst = [(x_lst[i], x_lst[i + 1]) for i in range(len(x_lst) - 1)]
    dim_y_arr = [dim_y_lst[i] for i in range(len(dim_y_lst)) for j in range(len(dim_x_lst))]
    dim_x_arr = [dim_x_lst[j] for i in range(len(dim_y_lst)) for j in range(len(dim_x_lst))]
    out_lst = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(block_process_agg)(
            dim_y_arr[i_dim],
            dim_x_arr[i_dim],
            file_lst,
            exec_fun,
            out_name=out_prefix,
        ) for i_dim in tqdm(range(len(dim_x_arr))))
    return out_lst


def extract_data(da_lst):
    da0 = da_lst[0]
    da_sample = da0.stack(sample=("y", "x")).transpose("sample", "band")
    da_valid = da_sample.where(da_sample[:, -1] > -999, drop=True)
    da_valid['band'] = ('band', [f'b{i}' for i in da_valid['band'].values])
    df = da_valid.to_pandas()
    df.reset_index(inplace=True)
    return df


if __name__ == "__main__":
    start = time.time()
    os.chdir("/work/yy")
    stt = time.time()

    # file0 = "input/globe_100m_height/globe_RH_prediction_2020_100ref.tif"
    # file1 = "input/globe_100m_height/globe_RH_prediction_2020_100ref_int16.tif"
    # cmmd = f"gdal_translate -ot Int16 -co COMPRESS=DEFLATE -co PREDICTOR=2 -co BIGTIFF=YES {file0} {file1}"
    # os.system(cmmd)

    # in_file = [
    #     file1,
    #     "input/globe_100m_height/globe_srtm_100m.tif",
    # ]

    path_tif = "input/globe_100m_height/global_rh_dem_stack_100m.vrt"
    # in_fname = 'merge_list.txt'
    # with open(in_fname, 'w') as f:
    #     f.writelines("%s\n" % i for i in in_file)
    # rt.build_stack_vrt(in_fname, path_tif)

    out_prefix = 'output/gedi_100m_kmeans_input'
    # # file_lst = raster_opts_agg([path_tif], extract_data, 40, out_prefix, n_jobs=20)
    # df = dd.read_parquet(f"{out_prefix}/*.pqt")
    # df = df[df.b6 < 20000]
    # df.to_parquet(f"{out_prefix}_filtered_pqt")
    # df = dd.read_parquet(f"{out_prefix}_filtered_pqt")
    # df = df.repartition(partition_size='100MB')
    # df.to_parquet(f"{out_prefix}_filtered_repartition_pqt")
    # df0 = dd.read_parquet(f"{out_prefix}_filtered_repartition_pqt")
    # print(df0)
    # df_std = df0.std(axis=0).compute()
    # df_mean = df0.mean(axis=0).compute()
    # print(df_std)
    # print(df_mean)
    # df_scaled = (df - df_mean) / df_std
    # df_scaled['y'] = df_scaled['y'] * 3
    # df_scaled['x'] = df_scaled['x'] * 3
    # print('scaled')
    # print(time.time() - stt)
    # df_scaled.to_parquet(f"{out_prefix}_filtered_repartition_scaled_pqt")
    df = dd.read_parquet(f"{out_prefix}_filtered_repartition_scaled_pqt")
    print(df.columns)

    # scale = StandardScaler()
    # df_scaled = scale.fit_transform(df)
    # df_scaled['y'] = df_scaled['y'] * 3
    # df_scaled['x'] = df_scaled['x'] * 3

    # mbk = KMeans(n_clusters=240, init_max_iter=3, oversampling_factor=5)
    # mbk.fit(df_scaled)
    # print('kmeans fitted')
    # df_scaled['label'] = mbk.predict(df_scaled)
    # print('kmeans predicted')

    df_mean = np.array([[
        32.423438,
        18.396644,
        19.887484,
        42.030192,
        63.080070,
        74.670924,
        85.691774,
        660.711605,
    ]])
    df_std = np.array([[
        31.792646,
        84.686696,
        37.695188,
        49.491746,
        57.265189,
        59.920470,
        61.369320,
        843.800116,
    ]])
    mbk = MiniBatchKMeans(n_clusters=240)


    def batch_kmeans(X):
        mbk.partial_fit(X)


    # Parallel(n_jobs=-1, prefer="threads")(
    #     delayed(batch_kmeans)(df.partitions[i]) for i in tqdm(np.arange(df.npartitions)))
    #
    # pickle.dump([mbk], open(f"{out_prefix}_kmeans240_model.pkl", "wb"))

    mbk, = pickle.load(open(f"{out_prefix}_kmeans240_model.pkl", "rb"))

    # mbk = df_scaled.map_partitions(batch_kmeans, mbk)

    # estimators = [
    #     ("scale", StandardScaler()),
    #     ("learn", KMeans(n_clusters=240, n_jobs=-1)),
    # ]
    # pipe = Pipeline(estimators)
    # pipe.fit(df)
    # print('kmeans fitted')

    def predict_data(da_lst):
        da0 = da_lst[0].astype(float)
        da0 = da0.drop('spatial_ref')
        da_sample = da0.stack(sample=("y", "x")).transpose("sample", "band")
        da_sample['band'] = ('band', [f'b{i}' for i in da_sample['band'].values])
        df0 = da_sample.to_pandas()
        df0.reset_index(inplace=True)
        df0['label'] = -9999
        df0 = df0[['y', 'x', 'b1', 'b2', 'b3', 'b4', 'b5', 'b6', 'label']]
        print(df0.sample(8))
        idx = df0.b6 < 20000
        # idx = (df0.iloc[:, -3].values > -999) & (df0.isna().sum(axis=1).values==0)
        print(idx.sum())
        df1 = df0[idx]
        if df1.shape[0] > 0:
            # print(df1.sample(7))
            df_scaled = (df1.iloc[:, :-1] - df_mean) / df_std
            df_scaled['y'] = df_scaled['y'] * 3
            df_scaled['x'] = df_scaled['x'] * 3
            print(df_scaled.shape)
            print(df_scaled.sample(5))
            df_scaled = df_scaled[['y', 'x', 'b1', 'b2', 'b3', 'b4', 'b5', 'b6']]
            # print(mbk.predict(df_scaled)[:5])
            # print(mbk.predict(df_scaled).shape)
            # df['label'] = mbk.predict(df_scaled)
            df0['label'][idx] = mbk.predict(df_scaled)

        # print(df0.info())
        # df['label'] = pipe.predict(df)
        # da1 = xr.zeros_like(da_sample[:, 0:1].load())
        # da1[:, 0].values = df0['label'].values
        da1 = xr.DataArray(data=df0[['label']].values,
                           coords=da_sample[:, 0:1].coords,
                           dims=da_sample[:, 0:1].dims)
        da2 = da1.unstack('sample').transpose('band', 'y', 'x')
        # da3 = da2.reindex_like(da0[0:1, :, :], method='nearest')
        # print(da3)
        da3 = da2.where(da0[5, :, :] < 20000, -9999)
        # print(da3)
        return da3


    out_prefix = 'output/gedi_100m_kmeans_240'
    out_file = raster_opts([path_tif], predict_data, 100, out_prefix, n_jobs=20)

    cog_file = out_file.replace(".vrt", ".tif")
    cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
           f"-co PREDICTOR=2 -co NUM_THREADS=16"
    os.system(cmmd)

    print(time.time() - start)
