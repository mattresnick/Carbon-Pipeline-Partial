import os
import pickle
import sys
import time

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import rioxarray
import xarray as xr
import seaborn as sns
import tensorflow as tf
import urllib3
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import (
    PolynomialFeatures,
    StandardScaler,
    RobustScaler,
    PowerTransformer,
    QuantileTransformer,
)
from sklearn.cluster import MiniBatchKMeans, Birch

sys.path.append('/work/yy/codes/a2105_global100')

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE

if __name__ == "__main__":
    start = time.time()
    os.chdir("/work/yy")
    # os.chdir('F:\Projects\\a1902alostexture\global\gedi_1km')
    out_name = "input/glocal_rh_dem_stack.vrt"
    da0 = rioxarray.open_rasterio(out_name, lock=False, chunks=(-1, 3000, 3000))
    # da0 = rioxarray.open_rasterio(out_name)
    crs = da0.rio.crs
    da_sample = da0.stack(sample=("y", "x")).transpose("sample", "band")
    da_valid = da_sample.where(da_sample[:, -1] > -999, drop=True)
    df = da_valid.to_pandas()
    df.reset_index(inplace=True)
    # df['sinx'] = np.sin(df.x * np.pi / 180)
    # df['cosx'] = np.cos(df.x * np.pi / 180)
    print(time.time() - start)
    print('raster data transformed')
    print(df.columns)

    for n in [30, 120, 240]:
        mbk = MiniBatchKMeans(
            init="k-means++",
            n_clusters=n,
            batch_size=8192,
            n_init=10,
        )
        # estimators = [
        #     ("scale", StandardScaler()),
        #     ("impute", SimpleImputer()),
        #     ("learn", mbk),
        # ]
        # pipe = Pipeline(estimators)
        # df['label'] = pipe.fit_predict(df.values)
        scale = StandardScaler()
        X = scale.fit_transform(df.values)
        X[:, :2] = X[:, :2] * 3
        df['label'] = mbk.fit_predict(X)
        print(df['label'].max())

        # da1 = xr.full_like(da_valid[:, 0:1], -9999)
        da1 = xr.zeros_like(da_valid[:, 0:1].load())
        da1[:, 0] = df['label'].values
        da2 = da1.unstack('sample').transpose('band','y','x')
        da3 = da2.reindex_like(da0[5:6, :, :], method='nearest')
        da3 = da3.where(da0[5, :, :] > -999, -9999)
        da3 = da3.rio.set_crs(crs)
        da3 = da3.rio.set_nodata(-9999)
        out_file1 = f"output/gedi_1km_kmeans_{n}.tif"
        da3.rio.to_raster(out_file1,
                          compress='DEFLATE',
                          predictor=2,
                          dtype='int16'
                          )
        print(time.time() - start)


    brc = Birch(n_clusters=None)
    scale = StandardScaler()
    X = scale.fit_transform(df.values)
    X[:, :2] = X[:, :2] * 3
    df['label'] = brc.fit_predict(X)
    print(df['label'].max())

    # da1 = xr.full_like(da_valid[:, 0:1], -9999)
    da1 = xr.zeros_like(da_valid[:, 0:1].load())
    da1[:, 0] = df['label'].values
    da2 = da1.unstack('sample').transpose('band','y','x')
    da3 = da2.reindex_like(da0[5:6, :, :], method='nearest')
    da3 = da3.where(da0[5, :, :] > -999, -9999)
    da3 = da3.rio.set_crs(crs)
    da3 = da3.rio.set_nodata(-9999)
    out_file1 = f"output/gedi_1km_birch.tif"
    da3.rio.to_raster(out_file1,
                      compress='DEFLATE',
                      predictor=2,
                      dtype='int16'
                      )
    print(time.time() - start)
