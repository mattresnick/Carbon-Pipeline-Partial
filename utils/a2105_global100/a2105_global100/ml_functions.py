# import modules
import glob
import itertools
import os
import pickle
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rioxarray
import scipy
from scipy import odr
import seaborn as sns
import statsmodels.api as sm
import tensorflow as tf
import xarray as xr
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
)
from sklearn.feature_selection import RFECV
from sklearn.feature_selection import SelectFromModel, SelectPercentile, mutual_info_regression
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.linear_model import (
    LassoCV,
    RidgeCV,
    ElasticNetCV,
    RidgeClassifierCV,
)
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import (
    GridSearchCV,
    cross_val_score,
    cross_val_predict,
    train_test_split,
)
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neighbors import KernelDensity
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    PolynomialFeatures,
    StandardScaler,
    RobustScaler,
    PowerTransformer,
    QuantileTransformer,
)
from sklearn.svm import SVR
from tqdm import tqdm
from xgboost import XGBRegressor

RANDNUM = 425
sns.set()
AUTOTUNE = tf.data.experimental.AUTOTUNE



def r_squared(x, y):
    slope, intercept, r_value, p_value, std_err = scipy.stats.linregress(x, y)
    return r_value ** 2


def _int64_feature(value):
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))


def _float_feature(value):
    return tf.train.Feature(float_list=tf.train.FloatList(value=value))


def serialize_example(
        multi_array, response_data, x_cols="X", y_col="Y", ml_type="regression"
):
    """
    Function called in regression_tfrecord_from_df
    :param multi_array: image stack
    :param response_data: target/response variable(s)
    :param x_cols: name of x variables
    :param y_col: name of y variables
    :param ml_type: ML type (regression: floating target, classification: int target)
    :return:
    """
    features = {x_cols: _float_feature(multi_array.ravel())}
    if ml_type == "regression":
        features[y_col] = _float_feature(response_data.ravel())
    else:
        features[y_col] = _int64_feature(response_data.ravel())
    example_proto = tf.train.Example(features=tf.train.Features(feature=features))
    return example_proto.SerializeToString()


def regression_tfrecord_from_df(
        df,
        path_tif,
        path_tfrecord=None,
        bands=[3, 4, 6, 7],
        x_cols="xvar",
        y_cols="yvar",
        response=["NA"],
        loc=("Y", "X"),
        offset=(0, 0),
        blocksize=(1, 1),
        pix_size=0.0009,
        partition_info=None,
):
    """
    Extract the image stack for training data
    :param df: dataframe containing training target variable(s) with location info
    :param path_tif: input raster file containing all bands as X layers
    :param path_tfrecord: output training file (in tfrecord)
    :param bands: selected bands as X layers
    :param x_cols: name of x variables
    :param y_cols: name of y variables
    :param response: selected column(s) in the input df as target variable(s)
    :param loc: Location columns (Y and X coordinates) in the input df
    :param offset: offset to the center location
    :param blocksize: number of pixels (in Y and X) to include as an image stack
    :return: None (all records saved in path_tfrecord)
    """
    y1 = df[loc[0]]  # loc[0]: y or lat
    x1 = df[loc[1]]  # loc[1]: x or lon
    if response == ["NA"]:
        y_data = np.full([y1.shape[0], 1], np.nan)
    else:
        y_data = df[response].values
    y_width = blocksize[0]
    x_width = blocksize[1]
    y_offset = y1.values - offset[0]
    x_offset = x1.values - offset[1]

    if os.path.splitext(path_tif)[1] == '.tif':
        da1 = rioxarray.open_rasterio(path_tif, lock=False)
    elif os.path.splitext(path_tif)[1] == '.zarr':
        da1 = xr.open_zarr(path_tif)['da']
    else:
        raise ValueError('File not supported')
    da1y = da1.y.values
    da1x = da1.x.values
    nbands = len(bands)

    X_lst = []
    y_lst = []
    for i in np.arange(df.shape[0]):
        dy0 = np.abs(da1y - y1.values[i]).min()
        dx0 = np.abs(da1x - x1.values[i]).min()
        if (dy0 > np.abs(pix_size) * 0.8) or (dx0 > np.abs(pix_size) * 0.8):
            continue
        else:
            id1y = np.abs(da1y - y_offset[i]).argmin()
            id1x = np.abs(da1x - x_offset[i]).argmin()
            id2y = id1y + y_width
            id2x = id1x + x_width
            id1y = max(0, id1y)
            id1x = max(0, id1x)
            id2y = min(da1y.shape[0], id2y)
            id2x = min(da1x.shape[0], id2x)
            img = da1.isel(y=slice(id1y, id2y), x=slice(id1x, id2x)).transpose("y", "x", "band").values
            xv, yv = np.meshgrid(da1x[slice(id1x, id2x)], da1y[slice(id1y, id2y)])
            img_stack = np.concatenate([img[:, :, bands], yv[:, :, None], xv[:, :, None]], axis=-1)
            # multi_array = np.zeros([y_width, x_width, nbands + 2], 'float32')
            multi_array = np.full([y_width, x_width, nbands + 2], np.nan, dtype='float32')
            multi_array[: img.shape[0], : img.shape[1], :] = img_stack
            X_lst.append(multi_array)
            y_lst.append(y_data[i, :])

    if path_tfrecord is None:
        return X_lst, y_lst
    else:
        if partition_info is not None:
            path_tfrecord = f"{path_tfrecord}_{partition_info['number']}.tfrecord"
        else:
            path_tfrecord = f"{path_tfrecord}_{np.random.randint(99999999)}.tfrecord"
        with tf.io.TFRecordWriter(path_tfrecord) as writer:
            for i in range(len(y_lst)):
                example = serialize_example(X_lst[i], y_lst[i], x_cols, y_cols)
                writer.write(example)
        return 0


# def extract_block_data(da0, block_id, chunksize, patchsize, strides):
#     buffer0 = patchsize[0] // 2 - strides[0] // 2
#     buffer1 = patchsize[1] // 2 - strides[1] // 2
#     min_x = int((block_id[1] + 0) * chunksize) - buffer1
#     min_y = int((block_id[0] + 0) * chunksize) - buffer0
#     max_x = min(int((block_id[1] + 1) * chunksize) + buffer1, da0.shape[2] + buffer1)
#     max_y = min(int((block_id[0] + 1) * chunksize) + buffer0, da0.shape[1] + buffer0)
#     arr_new = da0[:, max(min_y, 0):min(max_y, da0.shape[1]),
#               max(min_x, 0):min(max_x, da0.shape[2])]
#     da1y = arr_new.y.values
#     da1x = arr_new.x.values
#     dy = da1y[1] - da1y[0]
#     dx = da1x[1] - da1x[0]
#     arr_new = arr_new.values
#
#     # zero padding
#     if min_y < 0:
#         dim1 = 0 - min_y
#         arr_new = np.concatenate([np.zeros([arr_new.shape[0], dim1, arr_new.shape[2]]), arr_new], axis=1)
#         pad1y = (np.arange(dim1) - dim1) * dy + da1y[0]
#         da1y = np.concatenate([pad1y, da1y])
#     if min_x < 0:
#         dim2 = 0 - min_x
#         arr_new = np.concatenate([np.zeros([arr_new.shape[0], arr_new.shape[1], dim2]), arr_new], axis=2)
#         pad1x = (np.arange(dim2) - dim2) * dx + da1x[0]
#         da1x = np.concatenate([pad1x, da1x])
#     if max_y >= da0.shape[1]:
#         dim1 = max_y - da0.shape[1]
#         arr_new = np.concatenate([arr_new, np.zeros([arr_new.shape[0], dim1, arr_new.shape[2]])], axis=1)
#         pad1y = (np.arange(dim1) + 1) * dy + da1y[-1]
#         da1y = np.concatenate([da1y, pad1y])
#     if max_x >= da0.shape[2]:
#         dim2 = max_x - da0.shape[2]
#         arr_new = np.concatenate([arr_new, np.zeros([arr_new.shape[0], arr_new.shape[1], dim2])], axis=2)
#         pad1x = (np.arange(dim2) + 1) * dx + da1x[-1]
#         da1x = np.concatenate([da1x, pad1x])
#     return arr_new, da1y, da1x, max_x, max_y


def extract_block_data_nopad(da0, block_id, chunksize, patchsize, strides):
    buffer0 = patchsize[0] // 2 - strides[0] // 2
    buffer1 = patchsize[1] // 2 - strides[1] // 2
    min_y = int(block_id[0] * chunksize) - buffer0
    min_x = int(block_id[1] * chunksize) - buffer1
    max_y = min_y + chunksize + buffer0 * 2
    max_x = min_x + chunksize + buffer1 * 2
    arr_new = da0[:, max(min_y, 0):min(max_y, da0.shape[1]),
              max(min_x, 0):min(max_x, da0.shape[2])]
    # print(arr_new.shape)
    # print(min_x)
    # print(max_x)
    # print(da0.shape[2])
    da1y = arr_new.y.values
    da1x = arr_new.x.values
    arr_new = arr_new.values

    return arr_new, da1y, da1x, max_x, max_y


def extract_block_data(da0, block_id, chunksize, patchsize, strides):
    buffer0 = patchsize[0] // 2 - strides[0] // 2
    buffer1 = patchsize[1] // 2 - strides[1] // 2
    min_y = int(block_id[0] * chunksize) - buffer0
    min_x = int(block_id[1] * chunksize) - buffer1
    max_y = min_y + chunksize + buffer0 * 2
    max_x = min_x + chunksize + buffer1 * 2
    arr_new = da0[:, max(min_y, 0):min(max_y, da0.shape[1]),
              max(min_x, 0):min(max_x, da0.shape[2])]
    # print(arr_new.shape)
    # print(min_x)
    # print(max_x)
    # print(da0.shape[2])
    da1y = arr_new.y.values
    da1x = arr_new.x.values
    dy = da1y[1] - da1y[0]
    dx = da1x[1] - da1x[0]
    arr_new = arr_new.values

    # zero padding
    if min_y < 0:
        dim1 = 0 - min_y
        arr_new = np.concatenate([np.zeros([arr_new.shape[0], dim1, arr_new.shape[2]]), arr_new], axis=1)
        pad1y = (np.arange(dim1) - dim1) * dy + da1y[0]
        da1y = np.concatenate([pad1y, da1y])
    if min_x < 0:
        dim2 = 0 - min_x
        arr_new = np.concatenate([np.zeros([arr_new.shape[0], arr_new.shape[1], dim2]), arr_new], axis=2)
        pad1x = (np.arange(dim2) - dim2) * dx + da1x[0]
        da1x = np.concatenate([pad1x, da1x])
    if max_y > da0.shape[1]:
        dim1 = max_y - da0.shape[1]
        arr_new = np.concatenate([arr_new, np.zeros([arr_new.shape[0], dim1, arr_new.shape[2]])], axis=1)
        pad1y = (np.arange(dim1) + 1) * dy + da1y[-1]
        da1y = np.concatenate([da1y, pad1y])
    if max_x > da0.shape[2]:
        dim2 = max_x - da0.shape[2]
        arr_new = np.concatenate([arr_new, np.zeros([arr_new.shape[0], arr_new.shape[1], dim2])], axis=2)
        pad1x = (np.arange(dim2) + 1) * dx + da1x[-1]
        da1x = np.concatenate([da1x, pad1x])
    return arr_new, da1y, da1x, max_x, max_y


def reorganize_block_data(
        block_id,
        chunksize,
        path_tif,
        bands=[0, ],
        mask_band=None,
        patchsize=(1, 1),
        strides=(1, 1),
        withxy=True,
):
    """
    Transfer raster to ML input X
    :param block_id: id of raster block
    :param chunksize: size of raster block (chunksize x chunksize)
    :param path_tif: path of geotiff file
    :param bands: selected bands in the raster
    :param patchsize: size of patch (sizeY, sizeX)
    :param strides: pixels to skip (skipY, skipX)
    :return: input X in the shape (batch, x, y, patchY*patchX*nbands)
    """
    if os.path.splitext(path_tif)[1] == '.tif':
        data_mask = rioxarray.open_rasterio(path_tif, lock=False)
    elif os.path.splitext(path_tif)[1] == '.zarr':
        data_mask = xr.open_zarr(path_tif)['da']
    else:
        raise ValueError('File not supported')
    arr_new, da1y, da1x, max_x, max_y = extract_block_data_nopad(
        data_mask, block_id, chunksize, patchsize, strides)
    arr_new = arr_new[bands, :, :]
    if mask_band is None:
        max_mask = 1
    else:
        arr_mask = arr_new[mask_band, :, :]
        max_mask = np.max(arr_mask.ravel())
    if max_mask > -999:
        xv, yv = np.meshgrid(da1x, da1y)
        if withxy:
            arr_new = np.concatenate([arr_new, yv[None, :, :], xv[None, :, :]], axis=0)

        arr_new = np.moveaxis(arr_new, 0, -1)[None, :, :, :]
        arr_patch = tf.image.extract_patches(images=arr_new,
                                             sizes=[1, patchsize[0], patchsize[1], 1],
                                             strides=[1, strides[0], strides[1], 1],
                                             rates=[1, 1, 1, 1],
                                             padding='VALID')

        idx = np.arange(block_id[1] * chunksize + strides[1] // 2, max_x, strides[1])
        idy = np.arange(block_id[0] * chunksize + strides[0] // 2, max_y, strides[0])
        x1 = data_mask.x[idx[:arr_patch.shape[2]]]
        y1 = data_mask.y[idy[:arr_patch.shape[1]]]
        crs = data_mask.rio.crs
        return arr_patch, y1, x1, crs
    else:
        return 0, 0, 0, 0


def get_layers(path_tif, path_tfrecord, df0,
               width, offsets, pix_size, bands, responses,
               locations=('y1','x1'), batch_size=50000, n_jobs=16):
    dim0 = df0.shape[0]
    nchunks = 25600
    i_lst = np.linspace(0, dim0, nchunks, dtype=int).tolist()
    # res = Parallel(n_jobs=n_jobs, prefer='threads')(
    res = Parallel(n_jobs=n_jobs, timeout=999999)(
        delayed(regression_tfrecord_from_df)(
            df0.iloc[i_lst[i_chunk]:i_lst[i_chunk + 1], :],
            path_tif,
            path_tfrecord=None,
            # f"{path_tfrecord}_i{i_lst[i_chunk]}.tfrecord",
            bands=bands,
            x_cols="xvar",
            y_cols="yvar",
            response=responses,
            loc=locations,
            offset=(-offsets, offsets),
            blocksize=(width, width),
            pix_size=pix_size,
        ) for i_chunk in tqdm(range(len(i_lst) - 1), desc="Get Layers"))
    X_lst, y_lst = zip(*res)
    xlst = list(itertools.chain.from_iterable(X_lst))
    ylst = list(itertools.chain.from_iterable(y_lst))
    X_out = np.stack(xlst, axis=0)
    y_out = np.stack(ylst, axis=0)

    # ds = load_tf(
    #     f"{path_tfrecord}_i*.tfrecord",
    #     x_features="xvar",
    #     y_feature="yvar",
    #     x_width=(width, width, len(bands) + 2),
    #     y_width=(len(responses),),
    #     compression="",
    #     n_jobs=-1
    # )
    # # list_n = Parallel(n_jobs=-1, prefer="threads")(
    # #     delayed(int)(1) for _ in tqdm(ds))
    # # print(f'number of records: {sum(list_n)}')
    #
    # ds1 = ds.batch(batch_size).prefetch(AUTOTUNE)
    #
    # xlst = []
    # ylst = []
    # for element in ds1.as_numpy_iterator():
    #     xlst.append(element[0])
    #     ylst.append(element[1])
    # X_out = np.concatenate(xlst, axis=0)
    # y_out = np.concatenate(ylst, axis=0)

    return X_out, y_out


def write_tfdata_change(x_train, x2_train, y_train, i, id2, path_out):
    x1 = [
        np.repeat(x_train[i:i + 1, :, :, :], id2.shape[0], axis=0),
        x2_train[id2, :, :, :]
    ]
    x1a = np.concatenate(x1, axis=-1)
    x1b = np.repeat(y_train[i:i + 1, :], id2.shape[0], axis=0)
    y1diff = y_train[id2, :] - y_train[i, :]
    path = f"{path_out}_i{i}.tfrecord"
    opt1 = tf.io.TFRecordOptions(compression_type=None)
    with tf.io.TFRecordWriter(path, options=opt1) as file_writer:
        for k in range(x1a.shape[0]):
            record_bytes = tf.train.Example(
                features=tf.train.Features(feature={
                    "cnn_input": tf.train.Feature(float_list=tf.train.FloatList(value=x1a[k:k + 1, :, :, :].ravel())),
                    "y0_input": tf.train.Feature(float_list=tf.train.FloatList(value=x1b[k:k + 1, :].ravel())),
                    "dy_output": tf.train.Feature(float_list=tf.train.FloatList(value=y1diff[k:k + 1, :].ravel())),
                })
            ).SerializeToString()
            file_writer.write(record_bytes)
    return None


def write_tfdata_nochange(x_train, x2_train, y_train, path_out):
    x1 = [
        x_train,
        x2_train
    ]
    x1a = np.concatenate(x1, axis=-1)
    x1b = y_train
    y1diff = y_train - y_train
    path = f"{path_out}_nochange.tfrecord"
    opt1 = tf.io.TFRecordOptions(compression_type=None)
    with tf.io.TFRecordWriter(path, options=opt1) as file_writer:
        for k in range(x1a.shape[0]):
            record_bytes = tf.train.Example(
                features=tf.train.Features(feature={
                    "cnn_input": tf.train.Feature(float_list=tf.train.FloatList(value=x1a[k:k + 1, :, :, :].ravel())),
                    "y0_input": tf.train.Feature(float_list=tf.train.FloatList(value=x1b[k:k + 1, :].ravel())),
                    "dy_output": tf.train.Feature(float_list=tf.train.FloatList(value=y1diff[k:k + 1, :].ravel())),
                })
            ).SerializeToString()
            file_writer.write(record_bytes)
    return None



def data_xgb_prediction(
        block_id,
        chunksize,
        path_tif,
        xgb_model,
        xprep_model=None,
        yprep_model=None,
        bands=[0, ],
        mask_band=0,
        nbands_out=1,
        patchsize=(1, 1),
        strides=(1, 1),
        useXY=False,
        scale=10,
        out_type=np.int16,
        out_name="tmp"
):
    out_file1 = f"{out_name}_{block_id[0]}_{block_id[1]}.tif"
    if os.path.isfile(out_file1):
        print(out_file1)
        return 0
    else:
        arr_patch, y1, x1, crs = reorganize_block_data(
            block_id,
            chunksize,
            path_tif,
            bands=bands,
            patchsize=patchsize,
            strides=strides,
            withxy=useXY,
        )
        dim0 = arr_patch[0, :, :, 0].numpy().shape
        if useXY:
            nbands = len(bands) + 2
        else:
            nbands = len(bands)
        center_pixel = patchsize[0] // 2 * patchsize[1] * nbands + patchsize[1] // 2 * nbands + mask_band
        arr_table = arr_patch.numpy().reshape(-1, arr_patch.shape[-1])
        idx1 = arr_table[:, center_pixel] > -999
        pred_X = arr_table[idx1, :]
        print(pred_X.shape)

        pred_arr = np.full([dim0[0], dim0[1], nbands_out], -9999, dtype=out_type)
        if pred_X.shape[0] > 0:
            if xprep_model is not None:
                pred_X = xprep_model.transform(pred_X)
            model_y_pred = xgb_model.meta_model_predict(pred_X)
            if yprep_model is not None:
                model_y_pred = yprep_model.inverse_transform(model_y_pred)
            pred_arr_1 = pred_arr.reshape([dim0[0] * dim0[1], nbands_out])
            # pred_arr_1[idx1, :] = model_y_pred
            pred_arr_1[idx1, :] = (model_y_pred * scale).astype(out_type)
            pred_arr = pred_arr_1.reshape((dim0[0], dim0[1], nbands_out))

        z1 = ('band', np.arange(1, nbands_out + 1))
        da2 = xr.DataArray(data=pred_arr, coords=(y1, x1, z1), dims=('y', 'x', 'band')).transpose('band', 'y', 'x')
        da2 = da2.rio.write_crs(crs)
        da2 = da2.rio.set_nodata(-9999)
        da2.rio.to_raster(out_file1, compress='DEFLATE', predictor=2)
        del da2
    return out_file1


def data_xgbbc_prediction(
        block_id,
        chunksize,
        path_tif,
        xgb_model,
        xprep_model,
        yprep_model=None,
        bands=[0, ],
        mask_band=0,
        nbands_out=1,
        patchsize=(1, 1),
        strides=(1, 1),
        useXY=False,
        scale=10,
        out_type=np.int16,
        out_name="tmp"
):
    out_file1 = f"{out_name}_{block_id[0]}_{block_id[1]}.tif"
    if os.path.isfile(out_file1):
        print(out_file1)
        return 0
    else:
        arr_patch, y1, x1, crs = reorganize_block_data(
            block_id,
            chunksize,
            path_tif,
            bands=bands,
            patchsize=patchsize,
            strides=strides,
            withxy=useXY,
        )
        dim0 = arr_patch[0, :, :, 0].numpy().shape
        if useXY:
            nbands = len(bands) + 2
        else:
            nbands = len(bands)
        center_pixel = patchsize[0] // 2 * patchsize[1] * nbands + patchsize[1] // 2 * nbands + mask_band
        arr_table = arr_patch.numpy().reshape(-1, arr_patch.shape[-1])
        idx1 = arr_table[:, center_pixel] > -999
        pred_X = arr_table[idx1, :]
        print(pred_X.shape)

        pred_arr = np.full([dim0[0], dim0[1], nbands_out], -9999, dtype="int16")
        if pred_X.shape[0] > 0:
            pred_X = xprep_model.transform(pred_X)
            model_y_pred = xgb_model.meta_model_predict_biascorr(pred_X)
            if yprep_model is not None:
                model_y_pred = yprep_model.inverse_transform(model_y_pred)
            pred_arr_1 = pred_arr.reshape([dim0[0] * dim0[1], nbands_out])
            pred_arr_1[idx1, :] = (model_y_pred * scale).astype(out_type)
            pred_arr = pred_arr_1.reshape((dim0[0], dim0[1], nbands_out))

        z1 = ('band', np.arange(1, nbands_out + 1))
        da2 = xr.DataArray(data=pred_arr, coords=(y1, x1, z1), dims=('y', 'x', 'band')).transpose('band', 'y', 'x')
        da2 = da2.rio.write_crs(crs)
        da2 = da2.rio.set_nodata(-9999)
        da2.rio.to_raster(out_file1, compress='DEFLATE', predictor=2)
    return out_file1


def data_catest_prediction(
        block_id,
        chunksize,
        path_tif,
        x_prep_lst,
        cat_lst,
        catest_model,
        bands=[0, ],
        mask_band=0,
        lc_band=1,
        nbands_out=1,
        patchsize=(1, 1),
        strides=(1, 1),
        crs='EPSG:4326',
        scale=10,
        out_type=np.int16,
        yprep_model=None,
        withxy=False,
        out_name="tmp",
):
    out_file1 = f"{out_name}_{block_id[0]}_{block_id[1]}.tif"
    if os.path.isfile(out_file1):
        print(out_file1)
        return 0
    else:
        arr_patch, y1, x1, crs0 = reorganize_block_data(
            block_id,
            chunksize,
            path_tif,
            bands=bands,
            patchsize=patchsize,
            strides=strides,
            withxy=withxy,
        )
        if crs is None:
            crs = crs0
        dim0 = arr_patch[0, :, :, 0].numpy().shape
        if withxy is True:
            nbands = len(bands) + 2
        else:
            nbands = len(bands)
        center_pixel = patchsize[0] // 2 * patchsize[1] * nbands + patchsize[1] // 2 * nbands + mask_band
        arr_table = arr_patch.numpy().reshape(-1, arr_patch.shape[-1])
        idx1 = arr_table[:, center_pixel] > -999
        pred_X = arr_table[idx1, :]
        print(pred_X.shape)

        lc_patch, _, _, _ = reorganize_block_data(
            block_id,
            chunksize,
            path_tif,
            bands=[lc_band],
            patchsize=patchsize,
            strides=strides,
            withxy=False,
        )
        lc_table = lc_patch.numpy().reshape(-1, lc_patch.shape[-1])
        X_lc = lc_table[idx1, 0].astype(int)

        # pred_arr = np.full([dim0[0], dim0[1], nbands_out], np.nan, dtype="float32")
        pred_arr = np.full([dim0[0], dim0[1], nbands_out], -9999, dtype=out_type)
        if pred_X.shape[0] > 0:
            X_new = x_prep_lst[0].transform(pred_X)
            # X_lc = pred_X[:, lc_band].astype(int)
            # X_lc[(X_lc == 12) & (pred_X[:, -1] > -30) & (pred_X[:, -1] < 60)] = 13
            # X_lc[(X_lc == 12) & (pred_X[:, -1] > 60)] = 14
            # X_lc[(X_lc == 22) & (pred_X[:, -1] > 60)] = 32

            # model_y_pred = np.full([X_new.shape[0], nbands_out], np.nan)
            model_y_pred = np.full([X_new.shape[0], nbands_out], -9999, dtype=out_type)
            for k in range(len(cat_lst)):
                idx = X_lc==cat_lst[k]
                if np.sum(idx) > 0:
                    X_cat = X_new[idx, :]
                    y_cat_pred = catest_model[k].meta_model_predict_biascorr(X_cat)
                    # y_cat_pred[y_cat_pred<0] = 0
                    if yprep_model is not None:
                        y_cat_pred = yprep_model.inverse_transform(y_cat_pred)
                    model_y_pred[idx, :] = (y_cat_pred * scale).astype(out_type)

            pred_arr_1 = pred_arr.reshape([dim0[0] * dim0[1], nbands_out])
            pred_arr_1[idx1, :] = model_y_pred
            pred_arr = pred_arr_1.reshape((dim0[0], dim0[1], nbands_out))

        z1 = ('band', np.arange(1, nbands_out + 1))
        da2 = xr.DataArray(data=pred_arr, coords=(y1, x1, z1), dims=('y', 'x', 'band')).transpose('band', 'y', 'x')
        da2 = da2.rio.write_crs(crs)
        # da2.rio.to_raster(out_file1, compress='DEFLATE', predictor=3, dtype="float32")
        da2 = da2.rio.set_nodata(-9999)
        da2.rio.to_raster(out_file1, compress='DEFLATE', predictor=2)
    return out_file1


def data_catest_prediction_error(
        block_id,
        chunksize,
        path_tif,
        x_prep_lst,
        cat_lst,
        catest_model,
        bands=[0, ],
        mask_band=0,
        lc_band=-1,
        nbands_out=1,
        patchsize=(1, 1),
        strides=(1, 1),
        scale=10,
        out_name="tmp"
):
    out_file1 = f"{out_name}_{block_id[0]}_{block_id[1]}.tif"
    if os.path.isfile(out_file1):
        print(out_file1)
        return 0
    else:
        arr_patch, y1, x1, crs = reorganize_block_data(
            block_id,
            chunksize,
            path_tif,
            bands=bands,
            patchsize=patchsize,
            strides=strides,
        )
        dim0 = arr_patch[0, :, :, 0].numpy().shape
        nbands = len(bands) + 2
        center_pixel = patchsize[0] // 2 * patchsize[1] * nbands + patchsize[1] // 2 * nbands + mask_band
        arr_table = arr_patch.numpy().reshape(-1, arr_patch.shape[-1])
        idx1 = arr_table[:, center_pixel] > -999
        pred_X = arr_table[idx1, :]
        print(pred_X.shape)

        # pred_arr = np.full([dim0[0], dim0[1], nbands_out], np.nan, dtype="float32")
        pred_arr = np.full([dim0[0], dim0[1], nbands_out], -9999, dtype="int16")
        if pred_X.shape[0] > 0:
            X_new = x_prep_lst[0].transform(pred_X)
            X_lc = pred_X[:, lc_band]
            X_lc[(X_lc == 12) & (pred_X[:, -1] > -30) & (pred_X[:, -1] < 60)] = 13
            X_lc[(X_lc == 12) & (pred_X[:, -1] > 60)] = 14
            X_lc[(X_lc == 22) & (pred_X[:, -1] > 60)] = 32

            # model_y_pred = np.full([X_new.shape[0], nbands_out], np.nan)
            model_y_pred = np.full([X_new.shape[0], nbands_out], -9999, dtype="int16")
            for k in range(len(cat_lst)):
                idx = X_lc==cat_lst[k]
                if np.sum(idx) > 0:
                    X_cat = X_new[idx, :]
                    y_cat_pred = catest_model[k].predict(X_cat)
                    # y_cat_pred[y_cat_pred<0] = 0
                    # model_y_pred[idx, :] = y_cat_pred
                    model_y_pred[idx, :] = (y_cat_pred * scale).astype(np.int16)

            pred_arr_1 = pred_arr.reshape([dim0[0] * dim0[1], nbands_out])
            pred_arr_1[idx1, :] = model_y_pred
            pred_arr = pred_arr_1.reshape((dim0[0], dim0[1], nbands_out))

        z1 = ('band', np.arange(1, nbands_out + 1))
        da2 = xr.DataArray(data=pred_arr, coords=(y1, x1, z1), dims=('y', 'x', 'band')).transpose('band', 'y', 'x')
        da2 = da2.rio.write_crs(crs)
        # da2.rio.to_raster(out_file1, compress='DEFLATE', predictor=3, dtype="float32")
        da2 = da2.rio.set_nodata(-9999)
        da2.rio.to_raster(out_file1, compress='DEFLATE', predictor=2)
    return out_file1


def data_change_prediction(
        block_id,
        chunksize,
        path_tif1,
        path_tif2,
        path_tif3,
        x_prep_lst,
        est_model,
        bands1=[0, ],
        bands2=[0, ],
        bands3=[0, ],
        mask_band=0,
        nbands_out=1,
        patchsize=(1, 1),
        strides=(1, 1),
        scale=10,
        valid_min=-999,
        no_data=-9999,
        out_name="tmp",
):
    out_file1 = f"{out_name}_{block_id[0]}_{block_id[1]}.tif"
    if os.path.isfile(out_file1):
        print(out_file1)
        return 0
    else:
        arr_patch1, y1, x1, crs = reorganize_block_data(
            block_id,
            chunksize,
            path_tif1,
            bands=bands1,
            patchsize=patchsize,
            strides=strides,
            withxy=True,
        )
        arr_patch2, y2, x2, crs = reorganize_block_data(
            block_id,
            chunksize,
            path_tif2,
            bands=bands2,
            patchsize=patchsize,
            strides=strides,
            withxy=False,
        )
        arr_patch3, y3, x3, crs = reorganize_block_data(
            block_id,
            chunksize,
            path_tif3,
            bands=bands3,
            patchsize=patchsize,
            strides=strides,
            withxy=False,
        )
        # print(arr_patch1[0,:,:,0])
        dim0 = arr_patch1[0, :, :, 0].numpy().shape
        nbands = len(bands1) + 2
        # center_pixel = patchsize[0] // 2 * patchsize[1] * nbands + patchsize[1] // 2 * nbands + mask_band
        center_pixel = mask_band
        arr_table1 = arr_patch1.numpy().reshape(-1, arr_patch1.shape[-1])
        arr_table2 = arr_patch2.numpy().reshape(-1, arr_patch2.shape[-1])
        arr_table3 = arr_patch3.numpy().reshape(-1, arr_patch3.shape[-1])
        # print(arr_table1.shape)
        # print(arr_table2.shape)
        # print(arr_table3.shape)
        arr_table = np.concatenate([arr_table1, arr_table2, arr_table3], axis=-1)
        idx1 = arr_table[:, center_pixel] > valid_min
        pred_X = arr_table[idx1, :]
        print(pred_X.shape)

        pred_arr = np.full([dim0[0], dim0[1], nbands_out], no_data, dtype="int16")
        if pred_X.shape[0] > 0:
            X_new = x_prep_lst[0].transform(pred_X)
            y_pred = est_model.meta_model_predict_biascorr(X_new)
            pred_arr_1 = pred_arr.reshape([dim0[0] * dim0[1], nbands_out])
            pred_arr_1[idx1, :] = (y_pred * scale).astype(np.int16)
            pred_arr = pred_arr_1.reshape((dim0[0], dim0[1], nbands_out))

        z1 = ('band', np.arange(1, nbands_out + 1))
        da2 = xr.DataArray(data=pred_arr, coords=(y1, x1, z1), dims=('y', 'x', 'band')).transpose('band', 'y', 'x')
        da2 = da2.rio.write_crs(crs)
        # da2.rio.to_raster(out_file1, compress='DEFLATE', predictor=3, dtype="float32")
        da2 = da2.rio.set_nodata(no_data)
        da2.rio.to_raster(out_file1, compress='DEFLATE', predictor=2)
    return out_file1



def data_hist_match(
        block_id,
        df0,
        path_tif1,
        path_lc,
        buffer=5,
        out_name="tmp"
):
    out_file1 = f"{out_name}_{block_id[0]}_{block_id[1]}.tif"
    if os.path.isfile(out_file1):
        print(out_file1)
        return 0
    else:
        da1 = rioxarray.open_rasterio(path_lc)
        xmin = max(block_id[1] - buffer, da1.x[0].values)
        ymin = max(block_id[2] - buffer, da1.y[-1].values)
        xmax = min(block_id[3] + buffer, da1.x[-1].values)
        ymax = min(block_id[0] + buffer, da1.y[0].values)
        print(f"{xmin}, {ymin}, {xmax}, {ymax}")
        df0a = df0[
            (df0.lat < ymax) &
            (df0.lat > ymin) &
            (df0.lon > xmin) &
            (df0.lon < xmax)]
        df0a.loc[:, 'agb'] = (df0a.agb.values * 10).astype(int)

        da1a = da1.sel(x=slice(xmin, xmax),
                       y=slice(ymax, ymin))
        da2 = rioxarray.open_rasterio(path_tif1)
        da2a = da2.sel(x=slice(xmin, xmax),
                       y=slice(ymax, ymin))[:da1a.shape[0], :da1a.shape[1], :da1a.shape[2]]
        da1a = da1a[:da2a.shape[0], :da2a.shape[1], :da2a.shape[2]]
        # print(df0a.shape)
        # print(da1a.y[0])
        # print(da1a.y[-1])
        # print(np.sort(df0a.lat.values))

        # da2_new = xr.DataArray(data=np.full(da2a.shape, -9999, dtype='int16'),
        #                        coords=(da2a.band, da2a.y, da2a.x),
        #                        dims=('band', 'y', 'x'))
        da2_new = da2a.copy()
        if df0a.shape[0] > 0:
            da1_lc = da1a.sel(
                x=xr.DataArray(df0a.lon.values, dims="z"),
                y=xr.DataArray(df0a.lat.values, dims="z"),
                method="nearest",
                tolerance=0.003
            ).values
            # print(df0a.shape)
            # print(da1_lc.shape)
            df0a.loc[:, 'lc'] = da1_lc.ravel()
            df1 = df0a[(((df0a.lc>=1) & (df0a.lc<=5)) | ((df0a.lc>=21) & (df0a.lc<=25))) & (df0a.agb<6000)]
            da1v = da1a.values.ravel()
            da1v_forest = da1v[((da1v>=1) & (da1v<=5)) | ((da1v>=21) & (da1v<=25))]
            if da1v_forest.shape[0] > 0:
                density_thrshld = df1.shape[0] / da1v_forest.shape[0] * 0.9
                print(density_thrshld)

                df2_lst = []
                for i in np.arange(ymin, ymax, 1):
                    for j in np.arange(xmin, xmax, 1):
                        da1b = da1a.sel(x=slice(j, j+1),
                                        y=slice(i+1, i))
                        df1a = df1[
                            (df1.lat < i+1) &
                            (df1.lat > i) &
                            (df1.lon > j) &
                            (df1.lon < j+1)]
                        if df1a.shape[0] > 0:
                            da1vi = da1b.values.ravel()
                            da1v_forest = da1vi[((da1vi >= 1) & (da1vi <= 5)) | ((da1vi >= 21) & (da1vi <= 25))]
                            sel_num = int(da1v_forest.shape[0] * density_thrshld)
                            df2 = df1a.sample(n=sel_num, replace=True)
                            df2_lst.append(df2)
                if len(df2_lst) > 0:
                    df3 = pd.concat(df2_lst, ignore_index=True)
                    print(f"y:{block_id[0]}, x:{block_id[1]}, size:{df3.shape[0]}")
                    if df3.shape[0] > 0:
                        df3.to_csv(f"{out_name}_{block_id[0]}_{block_id[1]}_df.csv")

                        da2v = da2a.values.ravel()
                        da2v_forest = da2v[((da1v>=1) & (da1v<=5)) | ((da1v>=21) & (da1v<=25))]
                        s_values, bin_idx, s_counts = np.unique(da2v_forest, return_inverse=True, return_counts=True)
                        t_values, t_counts = np.unique(df3.agb.values, return_counts=True)
                        s_quantiles = np.cumsum(s_counts).astype(np.float64)
                        s_quantiles /= s_quantiles[-1]
                        t_quantiles = np.cumsum(t_counts).astype(np.float64)
                        t_quantiles /= t_quantiles[-1]
                        interp_t_values = np.interp(s_quantiles, t_quantiles, t_values).astype('int16')
                        tfm_arr = interp_t_values[bin_idx]

                        # s_quantiles, s_bins = pd.qcut(da2v_forest, 999, labels=False, retbins=True, duplicates="drop")
                        # t_quantiles, t_bins = pd.qcut(df3.agb.values, 999, labels=False, retbins=True, duplicates="drop")
                        # # t_values = (t_bins[:-1] + t_bins[1:]) / 2
                        # t_values = t_bins[:-1]
                        # tfm_arr = np.interp(s_quantiles, t_quantiles, t_values).astype('int16')
                        da2v[((da1v >= 1) & (da1v <= 5)) | ((da1v >= 21) & (da1v <= 25))] = tfm_arr
                        da2_new = xr.DataArray(data=da2v.reshape(da2a.shape),
                                               coords=(da2a.band, da2a.y, da2a.x),
                                               dims=('band', 'y', 'x'))

        crs = da2.rio.crs
        da2_new = da2_new.rio.write_crs(crs)
        da2_new = da2_new.rio.set_nodata(-9999)
        da2_new.rio.to_raster(out_file1, compress='DEFLATE', predictor=2)

    return out_file1


def data_catest_prediction_bak(
        block_id,
        chunksize,
        path_tif,
        catest_model,
        bands=[0, ],
        mask_band=0,
        nbands_out=1,
        patchsize=(1, 1),
        strides=(1, 1),
        out_name="tmp"
):
    out_file1 = f"{out_name}_{block_id[0]}_{block_id[1]}.tif"
    if os.path.isfile(out_file1):
        print(out_file1)
        return 0
    else:
        arr_patch, y1, x1, crs = reorganize_block_data(
            block_id,
            chunksize,
            path_tif,
            bands=bands,
            patchsize=patchsize,
            strides=strides,
        )
        dim0 = arr_patch[0, :, :, 0].numpy().shape
        nbands = len(bands) + 2
        center_pixel = patchsize[0] // 2 * patchsize[1] * nbands + patchsize[1] // 2 * nbands + mask_band
        arr_table = arr_patch.numpy().reshape(-1, arr_patch.shape[-1])
        idx1 = arr_table[:, center_pixel] > -999
        pred_X = arr_table[idx1, :]
        print(pred_X.shape)

        pred_arr = np.full([dim0[0], dim0[1], nbands_out], np.nan, dtype="float32")
        if pred_X.shape[0] > 0:
            model_y_pred = catest_model.predict(pred_X, cat_arr=pred_X[:, -3])
            pred_arr_1 = pred_arr.reshape([dim0[0] * dim0[1], nbands_out])
            pred_arr_1[idx1, :] = model_y_pred
            pred_arr = pred_arr_1.reshape((dim0[0], dim0[1], nbands_out))

        z1 = ('band', np.arange(1, nbands_out + 1))
        da2 = xr.DataArray(data=pred_arr, coords=(y1, x1, z1), dims=('y', 'x', 'band')).transpose('band', 'y', 'x')
        da2 = da2.rio.write_crs(crs)
        da2.rio.to_raster(out_file1, compress='DEFLATE', predictor=3, dtype="float32")
    return out_file1


def xprep_model(X):
    sample_mean = np.array(
        [
            4.6418205e-02, 1.6195051e-01, 8.7572202e-02,
            1.3404459e-01, 4.0531594e-02, 5.4019067e+02,
            1.5364012e-01, 1.6194092e-01,
            1.45527076, 16.01359283
        ]
    )
    sample_std = np.array(
        [
            3.5437502e-02, 1.0083786e-01, 6.3853748e-02,
            9.6319959e-02, 2.8609153e-02, 3.7470444e+02,
            8.2259081e-02, 6.7309268e-02,
            21.18914223, 20.99400297
        ]
    )
    X = (X - sample_mean[None, :]) / sample_std[None, :]
    X = np.where(np.isnan(X), np.zeros_like(X), X)

    return X


def xprep_model_drc(X):
    sample_mean = np.array(
        [7.6983102e-02, 2.4502775e-02, 1.8313158e-02, 7.3241010e-02,
         6.7899890e-02, 3.6598649e-02, 1.0807273e-02, 7.3024750e-02,
         1.8360019e-02, 4.3025210e-02, 3.2268964e+02,
         -2.3360593e+00, 4.6721187e+00
         ]
    )
    sample_std = np.array(
        [1.3346817e-01, 4.1094091e-02, 2.5018973e-02, 1.3758929e-01, 9.2563801e-02,
         4.8549935e-02, 1.9571094e-02, 1.1792023e-01, 2.7928688e-02, 7.8132138e-02,
         5.5333026e+02,
         4.3230166e+00, 1.2227338e+01
         ]
    )
    X = (X - sample_mean[None, :]) / sample_std[None, :]
    X = np.where(np.isnan(X), np.zeros_like(X), X)
    X = X[:, :-2]

    return X


def yprep_model_drc(Y):
    y_mean = np.array(
        [15.379028]
    )
    y_std = np.array(
        [10.555689]
    )
    Y = Y * y_std[None, :] + y_mean[None, :]
    return Y


def yprep_model(Y):
    y_mean = np.array(
        [-3.7502663, -2.8419511, -1.9941893, -0.6060275, 1.1372564,
         3.4473672, 5.8165894, 7.119002, 8.298687, -2.789621,
         -1.868304, -0.93967277, 0.7211947, 3.2461333, 6.6754756,
         9.746811, 11.267772, 12.591354]
    )
    y_std = np.array(
        [0.6847215, 0.63653964, 0.7230444, 1.0795751, 1.8733281,
         3.0328674, 3.8487597, 4.1322875, 4.310326, 1.0997738,
         1.6690935, 2.226132, 3.1012874, 4.4880276, 6.0979066,
         7.0015607, 7.298829, 7.4801908]
    )
    Y = Y * y_std[None, :] + y_mean[None, :]
    return Y


def data_cnn_prediction(
        block_id,
        chunksize,
        path_tif,
        cnn_model,
        yprep_model,
        xprep_model,
        bands=[0, ],
        mask_band=0,
        nbands_out=1,
        patchsize=(1, 1),
        strides=(1, 1),
        scale=10,
        crs='EPSG:4326',
        withxy=True,
        pos_flag=True,
        out_name="tmp"
):
    out_file1 = f"{out_name}_{block_id[0]}_{block_id[1]}.tif"
    if os.path.isfile(out_file1):
        print(out_file1)
        return 0
    else:
        arr_patch, y1, x1, crs1 = reorganize_block_data(
            block_id,
            chunksize,
            path_tif,
            bands=bands,
            patchsize=patchsize,
            strides=strides,
        )
        if crs is None:
            crs = crs1
        dim0 = arr_patch[0, :, :, 0].numpy().shape
        nbands = len(bands) + 2
        center_pixel = patchsize[0] // 2 * patchsize[1] * nbands + patchsize[1] // 2 * nbands + mask_band
        arr_table = arr_patch.numpy().reshape(-1, arr_patch.shape[-1])
        idx1 = arr_table[:, center_pixel] > -999
        pred_X = arr_table[idx1, :]
        # print(pred_X.shape)

        # pred_arr = np.full([dim0[0], dim0[1], nbands_out], np.nan, dtype="float32")
        pred_arr = np.full([dim0[0], dim0[1], nbands_out], -9999, dtype="int16")
        if pred_X.shape[0] > 0:
            if withxy:
                nbands_x = nbands
            else:
                nbands_x = len(bands)
            pred_X = xprep_model(pred_X.reshape(-1, nbands))
            pred_X = pred_X.reshape(-1, patchsize[0]*patchsize[1]*nbands_x)
            cnn_X = pred_X.reshape(pred_X.shape[0], patchsize[0], patchsize[1], nbands_x)

            batch_X = tf.data.Dataset.from_tensor_slices(cnn_X).batch(128)
            model_y_pred = cnn_model.predict(batch_X)
            model_y_pred = yprep_model(model_y_pred)

            model_y_pred = (model_y_pred * scale).astype(np.int16)
            if pos_flag:
                model_y_pred[model_y_pred<0] = 0

            pred_arr_1 = pred_arr.reshape([dim0[0] * dim0[1], nbands_out])
            pred_arr_1[idx1, :] = model_y_pred
            pred_arr = pred_arr_1.reshape((dim0[0], dim0[1], nbands_out))

        z1 = ('band', np.arange(1, nbands_out + 1))
        da2 = xr.DataArray(data=pred_arr, coords=(y1, x1, z1), dims=('y', 'x', 'band')).transpose('band', 'y', 'x')
        # da2 = da2.rio.set_attrs({'scale_factor': 10})
        da2 = da2.rio.write_crs(crs)
        da2 = da2.rio.write_nodata(-9999)
        da2.rio.to_raster(out_file1, compress='DEFLATE', predictor=2)
    return out_file1


def cnn_change_prediction(
        block_id,
        chunksize,
        path_tif_0,
        path_tif_1,
        path_tif_2,
        xnorm_model,
        cnn_model,
        bands1=[0, ],
        bands2=[0, ],
        mask_band=0,
        nbands_out=1,
        patchsize=(1, 1),
        strides=(1, 1),
        scale=10,
        out_name="tmp"
):
    out_file1 = f"{out_name}_{block_id[0]}_{block_id[1]}.tif"
    dim0 = (chunksize // strides[0], chunksize // strides[1])
    if os.path.isfile(out_file1):
        print(out_file1)
        return 0
    else:
        chunksize2 = chunksize // strides[0]
        arr_patch0, y1, x1, crs = reorganize_block_data(
            block_id,
            chunksize2,
            path_tif_0,
            bands=[0, ],
            mask_band=0,
            patchsize=(1, 1),
            strides=(1, 1),
            withxy=False,
        )
        if crs==0:
            return 0
        else:
            # print(arr_patch0.shape)
            arr_table0 = arr_patch0.numpy().reshape(-1, arr_patch0.shape[-1])

            arr_patch1, y1, x1, crs = reorganize_block_data(
                block_id,
                chunksize,
                path_tif_1,
                bands=bands1,
                patchsize=patchsize,
                strides=strides,
            )
            nbands = len(bands1) + 2
            dim0 = arr_patch1[0, :, :, 0].numpy().shape
            center_pixel = patchsize[0] // 2 * patchsize[1] * nbands + patchsize[1] // 2 * nbands + mask_band
            arr_table1 = arr_patch1.numpy().reshape(-1, arr_patch1.shape[-1])
            idx1 = arr_table1[:, center_pixel] > -999
            arr1 = arr_table1[idx1, :]
            arr_X1 = arr1.reshape(arr1.shape[0], patchsize[0], patchsize[1], len(bands1)+2)

            arr_patch2, y1, x1, crs = reorganize_block_data(
                block_id,
                chunksize,
                path_tif_2,
                bands=bands2,
                patchsize=patchsize,
                strides=strides,
                withxy=False,
            )
            arr_table2 = arr_patch2.numpy().reshape(-1, arr_patch2.shape[-1])
            arr2 = arr_table2[idx1, :]
            arr_X2 = arr2.reshape(arr2.shape[0], patchsize[0], patchsize[1], len(bands2))

            pred_X1 = np.concatenate([arr_X1, arr_X2], axis=-1)
            # print(pred_X1.shape)
            pred_X1 = xnorm_model.transform(pred_X1)

            pred_X0 = arr_table0[idx1, :]
            print(pred_X0.shape)

            pred_arr = np.full([dim0[0], dim0[1], nbands_out], -9999, dtype="int16")
            if pred_X1.shape[0] > 0:
                model_y_pred = cnn_model.predict([pred_X1, pred_X0])
                model_y_pred = (model_y_pred * scale).astype(np.int16)
                # model_y_pred[model_y_pred<0] = 0
                pred_arr_1 = pred_arr.reshape([dim0[0] * dim0[1], nbands_out])
                pred_arr_1[idx1, :] = model_y_pred
                pred_arr = pred_arr_1.reshape((dim0[0], dim0[1], nbands_out))

            z1 = ('band', np.arange(1, nbands_out + 1))
            da2 = xr.DataArray(data=pred_arr, coords=(y1, x1, z1), dims=('y', 'x', 'band')).transpose('band', 'y', 'x')
            da2 = da2.rio.write_crs(crs)
            da2 = da2.rio.write_nodata(-9999)
            da2.rio.to_raster(out_file1, compress='DEFLATE', predictor=2)
    return out_file1


def load_tf(
        path_tfrecord,
        x_features="xvar",
        y_feature="yvar",
        x_width=(1, 1),
        y_width=(1,),
        compression="",
        n_jobs=-1,
):
    """
    load tfrecord files as TFRecordDataset
    :param path_tfrecord: path to the tfrecord file(s)
    :param x_features: name of x variables
    :param y_feature: name of y variables
    :param x_width: shape of x variables
    :param y_width: shape of y variables
    :param compression: compression type
    :return: parsed TFRecordDataset, number of records
    """

    feature_columns = {
        x_features: tf.io.FixedLenFeature(x_width, dtype=tf.float32),
        y_feature: tf.io.FixedLenFeature(y_width, dtype=tf.float32),
    }
    print(feature_columns)

    filenames = glob.glob(path_tfrecord)
    random.seed(7)
    random.shuffle(filenames)
    dataset = tf.data.TFRecordDataset(filenames, compression_type=compression, num_parallel_reads=n_jobs)
    # dataset = tf.data.Dataset.from_tensor_slices(filenames).interleave(
    #     lambda x: tf.data.TFRecordDataset(x, compression_type=compression),
    #     num_parallel_calls=n_jobs,
    # )
    parsed = dataset.map(
        lambda example: tf.io.parse_single_example(example, feature_columns),
        num_parallel_calls=n_jobs,
    )
    parsed = parsed.map(
        lambda example: (example.get(x_features), example.get(y_feature)),
        num_parallel_calls=n_jobs,
    )

    print('Parsed tfrecord dataset')
    return parsed


def load_tf_xxy(
        path_tfrecord,
        x1_features="cnn_input",
        x2_features="y0_input",
        y_feature="dy_output",
        x_width=(1, 1),
        y_width=(1,),
        compression="",
        n_jobs=-1,
):
    """
    load tfrecord files as TFRecordDataset
    :param path_tfrecord: path to the tfrecord file(s)
    :param x_features: name of x variables
    :param y_feature: name of y variables
    :param x_width: shape of x variables
    :param y_width: shape of y variables
    :param compression: compression type
    :return: parsed TFRecordDataset, number of records
    """

    feature_columns = {
        x1_features: tf.io.FixedLenFeature(x_width, dtype=tf.float32),
        x2_features: tf.io.FixedLenFeature(y_width, dtype=tf.float32),
        y_feature: tf.io.FixedLenFeature(y_width, dtype=tf.float32),
    }
    print(feature_columns)

    filenames = glob.glob(path_tfrecord)
    random.seed(7)
    random.shuffle(filenames)
    dataset = tf.data.TFRecordDataset(filenames, compression_type=compression, num_parallel_reads=n_jobs)
    # dataset = tf.data.Dataset.from_tensor_slices(filenames).interleave(
    #     lambda x: tf.data.TFRecordDataset(x, compression_type=compression),
    #     num_parallel_calls=n_jobs,
    # )
    parsed = dataset.map(
        lambda example: tf.io.parse_single_example(example, feature_columns),
        num_parallel_calls=n_jobs,
    )
    parsed = parsed.map(
        lambda example: ({x1_features: example.get(x1_features), x2_features: example.get(x2_features)},
                         {y_feature: example.get(y_feature)}),
        num_parallel_calls=n_jobs,
    )

    print('Parsed tfrecord dataset')
    return parsed


def density_scatter_plot(
        x0,
        y0,
        x_label="Measured",
        y_label="Predicted",
        x_limit=None,
        y_limit=None,
        alpha=1,
        oto_line=True,
        reg_line=False,
        file_name="fig_00.png",
):
    # Calculate the point density
    xy = np.stack([x0, y0], axis=-1)
    # kde = KernelDensity(kernel='gaussian', bandwidth=1, rtol=0.03).fit(xy)
    kde = KernelDensity(kernel='gaussian', bandwidth=1, rtol=0.5).fit(xy)
    z0 = kde.score_samples(xy)
    # z0 = x0.copy()
    idx = z0.argsort()
    x0, y0, z0 = x0[idx], y0[idx], z0[idx]

    # plotting
    if x_limit is None:
        x_limit = [min(x0) - abs(max(x0)-min(x0)) * 0.05, max(x0) + abs(max(x0)-min(x0)) * 0.05]
    if y_limit is None:
        y_limit = x_limit
    fig0 = plt.figure(figsize=(5, 4))
    plt.scatter(x0, y0, c=z0, cmap="jet", s=5, edgecolors='none', alpha=alpha)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    x1 = plt.xlim(x_limit)
    y1 = plt.ylim(y_limit)
    if oto_line is True:
        plt.plot(x1, y1, "k-")
    if reg_line is True:
        # # x1 = sm.add_constant(x1)
        # res = sm.OLS(y0, x0).fit()
        # print(res.params[0])
        # plt.plot(x_limit, res.params[0] * np.array(x_limit), linewidth=3)

        def lin_model(beta, x):
            return beta[0] * x
            # + beta[1]

        linear = odr.Model(lin_model)
        data = odr.RealData(x0.ravel(), y0.ravel())
        init = odr.ODR(data, linear, beta0=[1, ])
        out = init.run()
        print(out.beta)
        yhat = out.beta[0] * np.array(x_limit)
        plt.plot(np.array(x_limit), yhat, linewidth=3)

    # r2 = r2_score(x0[:, None], y0[:, None])
    r2 = r_squared(x0, y0)
    rmse = np.sqrt(mean_squared_error(x0, y0))
    bias = np.mean(y0) - np.mean(x0)
    plt.annotate(
        r"$R^2 = {:1.3f}$".format(r2) +
        "\n" +
        "$RMSE = {:1.3f}$".format(rmse) +
        "\n" +
        "$Bias = {:1.3f}$".format(bias),
        (0.04, 0.82),
        xycoords="axes fraction",
    )
    plt.tight_layout()
    plt.savefig(file_name, dpi=300, bbox_inches='tight')
    # plt.close(fig0)
    return r2, rmse, bias, fig0


def residual_box_plot(x0, y0, outname="out_name", x_label="Predicted", y_label="Residual", floating=True):
    df = pd.DataFrame({'Measured': x0, 'Predicted': y0})
    df['Residual'] = df['Predicted'] - df['Measured']
    # pred_max = df['Predicted'].quantile(0.995)
    # pred_min = df['Predicted'].quantile(0.005)
    # bins = np.linspace(pred_min, pred_max, 13)
    # bin_center = (bins[:-1] + bins[1:]) / 2
    bins = np.quantile(df['Predicted'].values, np.arange(0.005, 0.996, 0.09))
    bins = np.unique(bins)
    bin_center = (bins[:-1] + bins[1:]) / 2
    if floating:
        bin_labels = [f"{istr:.1f}" for istr in bin_center]
    else:
        bin_labels = [f"{istr:.0f}" for istr in bin_center]
    ybins = pd.cut(df['Predicted'], bins, labels=bin_labels, ordered=False)
    df['y_bins'] = ybins
    df2 = df[df.isnull().sum(axis=1) < 1]

    maxbins = len(bins)-1
    fig, ax = plt.subplots(figsize=(8, 4))
    ax = sns.boxplot(x="y_bins", y="Residual", data=df2, showfliers=False, ax=ax)
    ax.plot([-1, maxbins], [0, 0], 'k-')
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_xlim([-1, maxbins])
    plt.tight_layout()
    plt.savefig(f"{outname}", dpi=300, bbox_inches='tight')
    # plt.close(fig)
    return fig


def residual2_box_plot(x0, y0, outname="out_name", x_label="Measured", y_label="Residual", floating=True):
    df = pd.DataFrame({'Measured': x0, 'Predicted': y0})
    df['Residual'] = df['Predicted'] - df['Measured']
    # pred_max = df['Measured'].quantile(0.995)
    # pred_min = df['Measured'].quantile(0.005)
    # bins = np.linspace(pred_min, pred_max, 13)
    # bin_center = (bins[:-1] + bins[1:]) / 2
    bins = np.quantile(df['Measured'].values, np.arange(0.005, 0.996, 0.09))
    bins = np.unique(bins)
    bin_center = (bins[:-1] + bins[1:]) / 2
    if floating:
        bin_labels = [f"{istr:.1f}" for istr in bin_center]
    else:
        bin_labels = [f"{istr:.0f}" for istr in bin_center]
    ybins = pd.cut(df['Measured'], bins, labels=bin_labels, ordered=False)
    df['y_bins'] = ybins
    df2 = df[df.isnull().sum(axis=1) < 1]

    maxbins = len(bins)-1
    fig, ax = plt.subplots(figsize=(8, 4))
    ax = sns.boxplot(x="y_bins", y="Residual", data=df2, showfliers=False, ax=ax)
    ax.plot([-1, maxbins], [0, 0], 'k-')
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_xlim([-1, maxbins])
    plt.tight_layout()
    plt.savefig(f"{outname}", dpi=300, bbox_inches='tight')
    # plt.close(fig)
    return fig


class StackRegressor:
    """
    Build machine learning object that can find the best parameters for final run.

    """

    def __init__(self, X, y, score="neg_mean_squared_error"):
        self.X = X
        self.y = y
        self.best_params = []
        self.best_models = []
        self.bc_models = []
        self.score = score
        self.meta_mdl = RidgeCV(scoring=self.score)

    def save_models(self, outname="saved_models.pkl"):
        pickle.dump(
            [self.meta_mdl, self.best_models, self.bc_models], open(outname, "wb")
        )

    def load_models(self, outname="saved_models.pkl"):
        self.meta_mdl, self.best_models, self.bc_models = pickle.load(
            open(outname, "rb")
        )

    def meta_model(self, X=None, y=None, weights=None, k=3):
        """
        Meta model for stacking Regressors
        :return:
        """
        if X is None:
            X = self.X
        if y is None:
            y = self.y
        if weights is None:
            weights = np.ones_like(y)

        models = []
        y_pred_list = []
        for mdl in self.best_models:
            # mdl.fit(X, y, learn__sample_weight=weights)
            mdl.fit(X, y)
            models.append(mdl)
            y_pred = cross_val_predict(mdl, X, y, cv=k,
                                       # n_jobs=-1
                                       )
            if len(y_pred.shape) < 1:
                msg = "Model output is not in the correct array shape (n, p)..."
                raise ValueError(msg)
            y_pred_list.append(y_pred)
        y_pred_stacked = np.stack(y_pred_list, axis=-1).reshape(y.shape[0], -1)
        self.best_models = models

        cv_score = cross_val_score(
            self.meta_mdl, y_pred_stacked, y, scoring=self.score, cv=k,
            # n_jobs=-1
        )
        print("cross-validated score: {}".format(cv_score))
        print("mean cv score: {}".format(cv_score.mean()))

        # self.meta_mdl.fit(y_pred_stacked, y, sample_weight=weights)
        self.meta_mdl.fit(y_pred_stacked, y)
        print(y_pred_stacked.shape)
        if y_pred_stacked.shape[1] > 1:
            plt.figure(figsize=(12, 8))
            cm = np.corrcoef(y_pred_stacked, rowvar=False)
            sns.heatmap(cm, center=0, annot=True, square=True, fmt=".2f")
            plt.show()
        return self.meta_mdl

    def meta_model_biascorr(self, X=None, y=None, k=3, showplot=False):
        """
        Meta model for stacking Regressors (with BC)
        :return:
        """
        if X is None:
            X = self.X
        if y is None:
            y = self.y

        models = []
        bc_models = []
        y_pred_list = []
        for mdl in self.best_models:
            mdl.fit(X, y)
            models.append(mdl)
            y_hat = cross_val_predict(mdl, X, y, cv=k,
                                      # n_jobs=-1
                                      )
            if len(y_hat.shape) < 1:
                msg = "Model output is not in the correct array shape ..."
                raise ValueError(msg)
            eps = y - y_hat
            yb = y_hat - eps
            mdl2 = clone(mdl)
            mdl2.fit(X, yb)
            bc_models.append(mdl2)
            y_pred = y_hat + (y_hat - cross_val_predict(mdl2, X, yb, cv=k,
                                                        # n_jobs=-1
                                                        ))
            print(mean_squared_error(y_pred.reshape(-1, 1), y.reshape(-1, 1)))
            y_pred_list.append(y_pred)

        y_pred_stacked = np.stack(y_pred_list, axis=-1).reshape(y.shape[0], -1)
        self.best_models = models
        self.bc_models = bc_models

        cv_score = cross_val_score(
            self.meta_mdl, y_pred_stacked, y,
            scoring=self.score, cv=k,
            # n_jobs=-1
        )
        print("cross-validated score: {}".format(cv_score))
        print("mean cv score: {}".format(cv_score.mean()))

        self.meta_mdl.fit(y_pred_stacked, y)
        if (y_pred_stacked.shape[1] > 1) & showplot:
            plt.figure(figsize=(12, 8))
            cm = np.corrcoef(y_pred_stacked, rowvar=False)
            sns.heatmap(cm, center=0, annot=True, square=True, fmt=".2f")
            plt.show()
        return self.meta_mdl, self.best_models, self.bc_models

    def meta_model_predict(self, X_test, y_test=None, models=None, meta_model=None):
        """
        model predictions
        :param X_test: test set of X
        :param y_test: test set of y
        :param models: model list of trained pipelines
        :param meta_model: trained meta model for final output
        :return: final prediction y
        """
        if models is None:
            models = self.best_models
        if meta_model is None:
            meta_model = self.meta_mdl

        y_pred_list = []
        for mdl in models:
            y_pred = mdl.predict(X_test)
            if len(y_pred.shape) < 1:
                msg = "Model output is not in the correct array shape (n, p)..."
                raise ValueError(msg)
            y_pred_list.append(y_pred)
        y_pred_stacked = np.stack(y_pred_list, axis=-1).reshape(X_test.shape[0], -1)
        y_final = meta_model.predict(y_pred_stacked)

        if y_test is not None:
            score = meta_model.score(y_pred_stacked, y_test)
            print("test score: {}".format(score))
        return y_final

    def meta_model_predict_biascorr(self, X_test, y_test=None):
        """
        model predictions (with BC)
        :param X_test: test set of X
        :param y_test: test set of y
        :return: final prediction y
        """
        y_pred_list = []
        for imdl in range(len(self.best_models)):
            y_hat1 = self.best_models[imdl].predict(X_test)
            y_hat2 = self.bc_models[imdl].predict(X_test)
            y_pred = y_hat1 * 2 - y_hat2
            if len(y_pred.shape) < 1:
                msg = "Model output is not in the correct array shape ..."
                raise ValueError(msg)
            y_pred_list.append(y_pred)
        y_pred_stacked = np.stack(y_pred_list, axis=-1).reshape(X_test.shape[0], -1)
        y_final = self.meta_mdl.predict(y_pred_stacked)

        if y_test is not None:
            score = self.meta_mdl.score(y_pred_stacked, y_test)
            print("test score 0: {}".format(score))
        return y_final

    def rf_model_feature_importance(
            self,
            X=None,
            figsize=(4, 8),
            n_feature=10,
            outname="feature_importance_plot.png",
    ):
        if X is not None:
            model = self.best_models[0].steps[-1][1]
            if model.feature_importances_ is not None:
                clist = [X.columns.values, np.arange(len(X.columns))]
                tuples = list(zip(*clist))
                col_names = pd.MultiIndex.from_tuples(tuples, names=["name", "id"])
                feat_importances = pd.Series(
                    model.feature_importances_, index=col_names
                )
                finl = feat_importances.nlargest(n_feature)
                sns.set(font_scale=1, rc={"figure.figsize": figsize})
                sns.barplot(x=finl, y=finl.index)
                plt.xlabel("Feature Importance Score")
                plt.title("Important Features")
                plt.tight_layout()
                plt.savefig(outname, dpi=300)

    def meta_model_predict_biascorr_trees(
            self, X_test, y_test, X_pred, n_estimator=200
    ):
        """
        RF estimations for each tree
        assuming the first model to be the RFBC model and no other models
        :param X_test: test set of X
        :param X_pred: set of X for prediction
        :param y_test: test set of y
        :return: final prediction y
        """
        y_cv_lst = []
        xtest_1 = Pipeline(self.best_models[0].steps[:-1]).transform(X_test)
        xtest_2 = Pipeline(self.bc_models[0].steps[:-1]).transform(X_test)
        for i in range(n_estimator):
            y_cv1 = (
                self.best_models[0]
                    .steps[-1][1]
                    .estimators_[i]
                    .predict(xtest_1.astype("float32"), check_input=False)
            )
            y_cv2 = (
                self.bc_models[0]
                    .steps[-1][1]
                    .estimators_[i]
                    .predict(xtest_2.astype("float32"), check_input=False)
            )
            y_cvbc = y_cv1 * 2 - y_cv2
            y_cv_lst.append(y_cvbc)

        y_cv_all = np.stack(y_cv_lst, axis=0)
        y_cv_lst = []
        for i in range(100):
            id = np.random.choice(np.arange(n_estimator), size=n_estimator)
            if i == 1:
                print(y_cv_all[id, :].shape)
            y_cv_selected = np.nanmean(y_cv_all[id, :], axis=0)
            y_cv_var = np.nanvar(y_cv_all[id, :], axis=0)
            y_cv_lst.append(np.sqrt((y_test - y_cv_selected) ** 2 / y_cv_var))
        taus = np.stack(y_cv_lst, axis=0)
        print(taus.shape)
        plt.hist(taus.flatten(), bins=50, range=[0, 10])
        plt.show()
        tau95 = np.percentile(taus.flatten(), 95)
        print("tau95 = {}".format(tau95))

        xpred_1 = Pipeline(self.best_models[0].steps[:-1]).transform(X_pred)
        xpred_2 = Pipeline(self.bc_models[0].steps[:-1]).transform(X_pred)
        y_pred = np.zeros((X_pred.shape[0], n_estimator), dtype=np.float64)
        for i in range(n_estimator):
            prediction1 = (
                self.best_models[0]
                    .steps[-1][1]
                    .estimators_[i]
                    .predict(xpred_1.astype("float32"), check_input=False)
            )
            prediction2 = (
                self.bc_models[0]
                    .steps[-1][1]
                    .estimators_[i]
                    .predict(xpred_2.astype("float32"), check_input=False)
            )
            y_pred[:, i] = prediction1 * 2 - prediction2
        return y_pred, tau95

    def grid_opts(self, pipe, param_grid, k=5, n_jobs=10):
        """
        grid search of hyper parameters
        :param pipe:
        :param param_grid:
        """
        print("Grid Search for pipeline of {}...".format(pipe.steps[-1][1]))
        print(n_jobs)
        rng = np.random.RandomState(42)
        grid = GridSearchCV(
            pipe, cv=k, n_jobs=n_jobs, param_grid=param_grid, verbose=1,
            # scoring=self.score
        )
        grid.fit(self.X, self.y)
        print(grid.best_params_)
        print(grid.best_score_)
        self.best_params.append(grid.best_params_)
        self.best_models.append(grid.best_estimator_)

    def setup_rf_model(self, param_grid=None):
        """
        setup rf model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                # "pca": [None],
                "learn__n_estimators": [100, 300],
                "learn__min_samples_split": [5, 30],
            }

        mdl = RandomForestRegressor(n_estimators=100, min_samples_split=5,
                                    n_jobs=-1,
                                    random_state=RANDNUM + 3)

        estimators = [
            # ("scale", StandardScaler()),
            # ("impute", KNNImputer()),
            # ("pca", PCA()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_rf_feature_model(self, param_grid=None):
        """
        setup rf model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "pca": [None],
                "learn__n_estimators": [100, 300],
                "learn__min_samples_split": [5, 30],
            }
        mdl = RandomForestRegressor(n_estimators=400, min_samples_split=2, n_jobs=-1, random_state=RANDNUM + 4)
        estimators = [
            ("scale", StandardScaler()),
            ("impute", SimpleImputer()),
            ("pca", PCA()),
            ("feature", SelectFromModel(mdl, threshold=0.01)),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_et_model(self, param_grid=None):
        """
        setup et model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "learn__n_estimators": [100, 300],
                "learn__min_samples_split": [5, 30],
            }
        mdl = ExtraTreesRegressor(
            n_estimators=100, min_samples_split=5, random_state=RANDNUM + 5
        )
        estimators = [("scale", RobustScaler()), ("pca", PCA()), ("learn", mdl)]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_xgb_model(self, param_grid=None):
        """
        setup xgboost model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                # "pca": [None],
                "learn__n_estimators": [400],
                "learn__max_depth": [9],
                # "learn__booster": ["gbtree","gblinear", "dart"],
                "learn__booster": ["gbtree"],
                "learn__colsample_bytree": [0.8, 1],
            }
        # mdl = XGBRegressor(learning_rate=0.1, n_jobs=-1, random_state=RANDNUM + 6)
        mdl = MultiOutputRegressor(
            XGBRegressor(learning_rate=0.1, n_jobs=-1), n_jobs=-1
        )
        estimators = [
            # ("scale", StandardScaler()),
            # ("impute", SimpleImputer()),
            # # ("impute", KNNImputer()),
            # # ("encoder", OrdinalEncoder()),
            # ("pca", PCA()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)

        return pipe, param_grid

    def setup_xgb_multi_model(self, param_grid=None):
        """
        setup xgboost multi-output regression model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "pca": [None],
                "learn__estimator__n_estimators": [400],
                "learn__estimator__max_depth": [9],
                # "learn__estimator__booster": ["gbtree","gblinear", "dart"],
                "learn__estimator__booster": ["dart"],
                "learn__estimator__colsample_bytree": [0.8, 1],
            }
        mdl = MultiOutputRegressor(
            XGBRegressor(learning_rate=0.1, n_jobs=-1, random_state=RANDNUM + 7),
            n_jobs=-1,
        )
        estimators = [("scale", StandardScaler()), ("pca", PCA()), ("learn", mdl)]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_lgb_model(self, param_grid=None):
        """
        setup lightgbm model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "learn__estimator__n_estimators": [100, 300],
                "learn__estimator__num_leaves": [10, 400],
                "learn__estimator__learning_rate": [0.01, 0.1],
            }
        mdl = MultiOutputRegressor(
            LGBMRegressor(
                learning_rate=0.1, n_estimators=50, num_leaves=30, random_state=RANDNUM + 8,
            ),
        )
        estimators = [
            # ("scale", RobustScaler()),
            # ("pca", PCA()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_lgb_model_lerror(self, param_grid=None):
        """
        setup lightgbm model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "learn__estimator__n_estimators": [100, 300],
                "learn__estimator__num_leaves": [10, 400],
                "learn__estimator__learning_rate": [0.01, 0.1],
            }
        mdl = MultiOutputRegressor(
            LGBMRegressor(
                learning_rate=0.1, n_estimators=50, num_leaves=30,
                objective='quantile', alpha=0.159,
                random_state=RANDNUM + 8,
            ),
        )
        estimators = [
            # ("scale", RobustScaler()),
            # ("pca", PCA()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_lgb_model_uerror(self, param_grid=None):
        """
        setup lightgbm model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "learn__estimator__n_estimators": [100, 300],
                "learn__estimator__num_leaves": [10, 400],
                "learn__estimator__learning_rate": [0.01, 0.1],
            }
        mdl = MultiOutputRegressor(
            LGBMRegressor(
                learning_rate=0.1, n_estimators=50, num_leaves=30,
                objective='quantile', alpha=0.841,
                random_state=RANDNUM + 8,
            ),
        )
        estimators = [
            # ("scale", RobustScaler()),
            # ("pca", PCA()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_lgb_model_lbound(self, param_grid=None):
        """
        setup lightgbm model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "learn__estimator__n_estimators": [100, 300],
                "learn__estimator__num_leaves": [10, 400],
                "learn__estimator__learning_rate": [0.01, 0.1],
            }
        mdl = MultiOutputRegressor(
            LGBMRegressor(
                learning_rate=0.1, n_estimators=50, num_leaves=30,
                objective='quantile', alpha=0.025,
                random_state=RANDNUM + 8,
            ),
        )
        estimators = [
            # ("scale", RobustScaler()),
            # ("pca", PCA()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_lgb_model_ubound(self, param_grid=None):
        """
        setup lightgbm model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "learn__estimator__n_estimators": [100, 300],
                "learn__estimator__num_leaves": [10, 400],
                "learn__estimator__learning_rate": [0.01, 0.1],
            }
        mdl = MultiOutputRegressor(
            LGBMRegressor(
                learning_rate=0.1, n_estimators=50, num_leaves=30,
                objective='quantile', alpha=0.975,
                random_state=RANDNUM + 8,
            ),
        )
        estimators = [
            # ("scale", RobustScaler()),
            # ("pca", PCA()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_mlp_model(self, param_grid=None):
        """
        setup mlp model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "learn__hidden_layer_sizes": [5, 300],
                "learn__learning_rate_init": [0.01, 0.1],
            }
        mdl = MLPRegressor(
            learning_rate_init=0.1, hidden_layer_sizes=(50,), random_state=RANDNUM + 9
        )
        estimators = [("scale", RobustScaler()), ("pca", PCA()), ("learn", mdl)]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_lassocv_model(self, param_grid=None):
        """
        setup lassocv model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {}
        mdl = LassoCV(random_state=RANDNUM + 10)
        estimators = [("scale", RobustScaler()),
                      # ("pca", PCA()),
                      ("learn", mdl)]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_ridgecv_model(self, param_grid=None):
        """
        setup lassocv model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "scale": [
                    StandardScaler(),
                    RobustScaler(),
                    PowerTransformer(),
                    QuantileTransformer(),
                ],
                "poly": [PolynomialFeatures(1), PolynomialFeatures(2)],
            }
        mdl = MultiOutputRegressor(
            RidgeCV(alphas=[1e-3, 1e-2, 1e-1, 1])
        )
        estimators = [
            ("scale", RobustScaler()),
            ("poly", PolynomialFeatures()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_rfecv_model(self, param_grid=None):
        """
        setup RFE model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "scale": [
                    StandardScaler(),
                    RobustScaler(),
                    PowerTransformer(),
                    QuantileTransformer(),
                ],
                "anova__percentile": [5, 10, 20],
                "poly": [PolynomialFeatures(1), PolynomialFeatures(2)],
            }
        # anova = SelectPercentile(f_regression)
        anova = SelectPercentile(mutual_info_regression)
        rfe = RFECV(RidgeCV(alphas=[1e-3, 1e-2, 1e-1, 1]), cv=5, step=1)
        estimators = [
            ("scale", RobustScaler()),
            ("anova", anova),
            ("poly", PolynomialFeatures(2)),
            ("learn", rfe),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_elascv_model(self, param_grid=None):
        """
        setup ElasticNetCV model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {}
        mdl = ElasticNetCV(
            l1_ratio=[0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99], random_state=RANDNUM + 12, n_jobs=-1
        )
        estimators = [
            ("scale", RobustScaler()),
            ("impute", KNNImputer()),
            ("pca", PCA()),
            ("poly", PolynomialFeatures(1)),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_svr_model(self, param_grid=None):
        """
        setup svr model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {"learn__C": [1, 100], "learn__epsilon": [0.01, 0.1]}
        mdl = SVR(C=1, epsilon=0.01)
        estimators = [
            ("scale", RobustScaler()),
            ("impute", SimpleImputer()),
            ("pca", PCA()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_knn_model(self, param_grid=None):
        """
        setup knn model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {"pca__n_components": [2, 10, 30], "learn__n_neighbors": [3, 30]}
        mdl = KNeighborsRegressor(n_neighbors=5, weights="distance", n_jobs=-1)
        estimators = [
            ("scale", RobustScaler()),
            ("impute", SimpleImputer()),
            ("pca", PCA()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid


class StackClassifier:
    """
    Build machine learning object that can find the best parameters for final run.

    """

    def __init__(self, X, y, score="neg_mean_squared_error"):
        self.X = X
        self.y = y
        self.best_params = []
        self.best_models = []
        self.bc_models = []
        self.score = score
        self.meta_mdl = RidgeCV(scoring=self.score)

    def save_models(self, outname="saved_models.pkl"):
        pickle.dump(
            [self.meta_mdl, self.best_models, self.bc_models], open(outname, "wb")
        )

    def load_models(self, outname="saved_models.pkl"):
        self.meta_mdl, self.best_models, self.bc_models = pickle.load(
            open(outname, "rb")
        )

    def meta_model(self, X=None, y=None, weights=None, k=3):
        """
        Meta model for stacking Regressors
        :return:
        """
        if X is None:
            X = self.X
        if y is None:
            y = self.y
        if weights is None:
            weights = np.ones_like(y)

        models = []
        y_pred_list = []
        for mdl in self.best_models:
            # mdl.fit(X, y, learn__sample_weight=weights)
            mdl.fit(X, y)
            models.append(mdl)
            y_pred = cross_val_predict(mdl, X, y, cv=k,
                                       # n_jobs=-1
                                       )
            if len(y_pred.shape) < 1:
                msg = "Model output is not in the correct array shape (n, p)..."
                raise ValueError(msg)
            y_pred_list.append(y_pred)
        y_pred_stacked = np.stack(y_pred_list, axis=-1).reshape(y.shape[0], -1)
        self.best_models = models

        cv_score = cross_val_score(
            self.meta_mdl, y_pred_stacked, y, scoring=self.score, cv=k,
            # n_jobs=-1
        )
        print("cross-validated score: {}".format(cv_score))
        print("mean cv score: {}".format(cv_score.mean()))

        # self.meta_mdl.fit(y_pred_stacked, y, sample_weight=weights)
        self.meta_mdl.fit(y_pred_stacked, y)
        print(y_pred_stacked.shape)
        if y_pred_stacked.shape[1] > 1:
            plt.figure(figsize=(12, 8))
            cm = np.corrcoef(y_pred_stacked, rowvar=False)
            sns.heatmap(cm, center=0, annot=True, square=True, fmt=".2f")
            plt.show()
        return self.meta_mdl

    def meta_model_predict(self, X_test, y_test=None, models=None, meta_model=None):
        """
        model predictions
        :param X_test: test set of X
        :param y_test: test set of y
        :param models: model list of trained pipelines
        :param meta_model: trained meta model for final output
        :return: final prediction y
        """
        if models is None:
            models = self.best_models
        if meta_model is None:
            meta_model = self.meta_mdl

        y_pred_list = []
        for mdl in models:
            y_pred = mdl.predict(X_test)
            if len(y_pred.shape) < 1:
                msg = "Model output is not in the correct array shape (n, p)..."
                raise ValueError(msg)
            y_pred_list.append(y_pred)
        y_pred_stacked = np.stack(y_pred_list, axis=-1).reshape(X_test.shape[0], -1)
        y_final = meta_model.predict(y_pred_stacked)

        if y_test is not None:
            score = meta_model.score(y_pred_stacked, y_test)
            print("test score: {}".format(score))
        return y_final

    def grid_opts(self, pipe, param_grid, k=5, n_jobs=10):
        """
        grid search of hyper parameters
        :param pipe:
        :param param_grid:
        """
        print("Grid Search for pipeline of {}...".format(pipe.steps[-1][1]))
        print(n_jobs)
        rng = np.random.RandomState(42)
        grid = GridSearchCV(
            pipe, cv=k, n_jobs=n_jobs, param_grid=param_grid, verbose=1,
            # scoring=self.score
        )
        grid.fit(self.X, self.y)
        print(grid.best_params_)
        print(grid.best_score_)
        self.best_params.append(grid.best_params_)
        self.best_models.append(grid.best_estimator_)

    def setup_ridgecv_model(self, param_grid=None):
        """
        setup lassocv model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "scale": [
                    StandardScaler(),
                    RobustScaler(),
                    PowerTransformer(),
                    QuantileTransformer(),
                ],
                "poly": [PolynomialFeatures(1), PolynomialFeatures(2)],
            }
        mdl = RidgeClassifierCV(alphas=[1e-3, 1e-2, 1e-1, 1])
        estimators = [
            ("scale", RobustScaler()),
            ("poly", PolynomialFeatures()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid


class CategoryEstimator:
    """
    Build a separate estimator for each category
    """
    def __init__(
        self,
        estimator=None,
        cat_lst=[1, 2, 3],
    ):
        if estimator is None:
            mdl = MultiOutputRegressor(
                LGBMRegressor(
                    learning_rate=0.01, n_estimators=200, num_leaves=100, random_state=RANDNUM + 8,
                ),
            )
            pipe0 = [
                ("scale", StandardScaler()),
                ("impute", SimpleImputer()),
                ("pca", MiniBatchSparsePCA(n_jobs=-1)),
                ("learn", mdl)
            ]
            estimator = Pipeline(pipe0)
        self.cat_lst = cat_lst
        self.estimator_lst = []
        for _ in cat_lst:
            self.estimator_lst.append(estimator)

    def fit(self, X, y=None, cat_arr=None):
        for k in range(len(self.cat_lst)):
            idx = cat_arr==self.cat_lst[k]
            print(np.sum(idx))
            X1 = X[idx, :]
            y1 = y[idx, :]
            self.estimator_lst[k].fit(X1, y1)
        return self

    def predict(self, X, y=None, cat_arr=None):
        y0 = self.estimator_lst[0].predict(X[:2, :])
        y_pred = np.full([X.shape[0], y0.shape[1]], np.nan)
        for k in range(len(self.cat_lst)):
            idx = cat_arr==self.cat_lst[k]
            if np.sum(idx) > 0:
                X1 = X[idx, :]
                y1 = self.estimator_lst[k].predict(X1)
                y_pred[idx, :] = y1
        return y_pred

    def score(self, X, y, cat_arr=None):
        score_lst = []
        for k in range(len(self.cat_lst)):
            idx = cat_arr==self.cat_lst[k]
            X1 = X[idx, :]
            y1 = y[idx, :]
            score_lst.append(self.estimator_lst[k].score(X1, y1))
        return np.mean(np.array(score_lst))

    def test_plot(self, X, y, cat_arr=None, out_prefix=None):
        for k in range(len(self.cat_lst)):
            print(k)
            idx = cat_arr==self.cat_lst[k]
            if np.sum(idx) > 0:
                y0 = y[idx, 0]
                X1 = X[idx, :]
                model_y_pred = self.estimator_lst[k].predict(X1)
                r2, rmse = density_scatter_plot(
                    y0[~np.isnan(y0)],
                    model_y_pred[~np.isnan(y0), 0],
                    file_name=f"{out_prefix}_scatter_test_cat{self.cat_lst[k]}.png",
                )
                residual_box_plot(
                    y0[~np.isnan(y0)],
                    model_y_pred[~np.isnan(y0), 0],
                    outname=f"{out_prefix}_resid1_test_cat{self.cat_lst[k]}.png",
                )
                residual2_box_plot(
                    y0[~np.isnan(y0)],
                    model_y_pred[~np.isnan(y0), 0],
                    outname=f"{out_prefix}_resid2_test_cat{self.cat_lst[k]}.png",
                )


def data_train_rfbc(X, y, outname="test07_agb"):
    if X.shape[0] > 50000:
        test_size = 5000
    else:
        test_size = 0.1
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=77
    )
    if X_train.shape[0] > 3000:
        _, X_cv, _, y_cv = train_test_split(
            X_train, y_train, test_size=3000, random_state=77
        )
    else:
        X_cv = X_train
        y_cv = y_train
    model_regress = StackRegressor(X_cv, y_cv)
    print(X_cv.shape)
    model_pipe, params_grid = model_regress.setup_rf_model(
        param_grid={
            # "pca": [PCA(n_components=9), PCA(n_components=8), PCA(n_components=7)],
            "learn__n_estimators": [250, 500],
            "learn__max_depth": [7, 10, 13],
            "learn__min_samples_split": [2, ],
        }
    )
    model_regress.grid_opts(model_pipe, params_grid, k=3, n_jobs=-1)
    model_regress.meta_model_biascorr(X=X_train, y=y_train, k=3)
    model_regress.save_models(outname="{}_training.pkl".format(outname))

    model_y_pred = model_regress.meta_model_predict_biascorr(X_test, y_test)
    # model_y_pred[model_y_pred < 0] = 0

    if isinstance(y_test, pd.core.series.Series):
        y_test = y_test.values
    r2, rmse = density_scatter_plot(
        y_test[~np.isnan(y_test)],
        model_y_pred[~np.isnan(y_test)],
        file_name="{}_val.png".format(outname),
    )

    residual_box_plot(
        y_test[~np.isnan(y_test)],
        model_y_pred[~np.isnan(y_test)],
        outname="{}_resid.png".format(outname),
    )

    return model_regress, r2, rmse


def data_train_rf(X, y, outname="test07_agb"):
    if X.shape[0] > 50000:
        test_size = 5000
    else:
        test_size = 0.1
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=77
    )
    if X_train.shape[0] > 3000:
        _, X_cv, _, y_cv = train_test_split(
            X_train, y_train, test_size=3000, random_state=77
        )
    else:
        X_cv = X_train
        y_cv = y_train
    model_regress = StackRegressor(X_cv, y_cv)
    print(X_cv.shape)
    model_pipe, params_grid = model_regress.setup_rf_model(
        param_grid={
            # "pca": [PCA(n_components=9), PCA(n_components=8), PCA(n_components=7)],
            "learn__n_estimators": [250, 500],
            "learn__max_depth": [7, 10, 13],
            "learn__min_samples_split": [2, 11],
        }
    )
    model_regress.grid_opts(model_pipe, params_grid, k=3, n_jobs=3)
    model_regress.meta_model(X=X_train, y=y_train, k=3)
    model_regress.save_models(outname="{}_training.pkl".format(outname))

    model_y_pred = model_regress.meta_model_predict(X_test, y_test)
    # model_y_pred[model_y_pred < 0] = 0

    if isinstance(y_test, pd.core.series.Series):
        y_test = y_test.values
    r2, rmse = density_scatter_plot(
        y_test[~np.isnan(y_test)],
        model_y_pred[~np.isnan(y_test)],
        file_name="{}_val.png".format(outname),
    )

    residual_box_plot(
        y_test[~np.isnan(y_test)],
        model_y_pred[~np.isnan(y_test)],
        outname="{}_resid.png".format(outname),
    )

    return model_regress, r2, rmse


def data_train_xgbbc(X, y, outname="test07_agb"):
    if X.shape[0] > 50000:
        test_size = 5000
    else:
        test_size = 0.1
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=77
    )
    if X_train.shape[0] > 3000:
        _, X_cv, _, y_cv = train_test_split(
            X_train, y_train, test_size=3000, random_state=77
        )
    else:
        X_cv = X_train
        y_cv = y_train
    model_regress = StackRegressor(X_cv, y_cv)
    print(X_cv.shape)
    model_pipe, params_grid = model_regress.setup_xgb_model(
        param_grid={
            # "pca": [None],
            "learn__estimator__n_estimators": [250, 500],
            "learn__estimator__max_depth": [6, 9, 12, 15],
            "learn__estimator__colsample_bytree": [0.3, 0.6, 0.9],
        }
    )
    model_regress.grid_opts(model_pipe, params_grid, k=3, n_jobs=-1)
    model_regress.meta_model_biascorr(X=X_train, y=y_train, k=3)
    model_regress.save_models(outname="{}_training.pkl".format(outname))

    model_y_pred = model_regress.meta_model_predict_biascorr(X_test, y_test)
    # model_y_pred[model_y_pred < 0] = 0

    for i in range(y.shape[1]):
        y0 = y_test[:, i]
        if isinstance(y0, pd.core.series.Series):
            y0 = y0.values
        r2, rmse = density_scatter_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            file_name=f"{outname}_scatter_i{i}.png",
        )
        residual_box_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            outname=f"{outname}_resid_i{i}.png",
        )

    return model_regress, r2, rmse


def data_train_xgb(X, y, outname="test07_agb"):
    if X.shape[0] > 50000:
        test_size = 5000
    else:
        test_size = 0.1
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=77
    )
    if X_train.shape[0] > 3000:
        _, X_cv, _, y_cv = train_test_split(
            X_train, y_train, test_size=3000, random_state=77
        )
    else:
        X_cv = X_train
        y_cv = y_train
    model_regress = StackRegressor(X_cv, y_cv)
    print(X_cv.shape)
    model_pipe, params_grid = model_regress.setup_xgb_model(
        param_grid={
            # "pca": [None],
            "learn__estimator__n_estimators": [250, 500],
            "learn__estimator__max_depth": [6, 9, 12, 15],
            "learn__estimator__colsample_bytree": [0.3, 0.6, 0.9],
        }
    )
    model_regress.grid_opts(model_pipe, params_grid, k=3, n_jobs=-1)
    model_regress.meta_model(X=X_train, y=y_train, k=3)
    model_regress.save_models(outname="{}_training.pkl".format(outname))

    model_y_pred = model_regress.meta_model_predict(X_test, y_test)
    # model_y_pred[model_y_pred < 0] = 0

    for i in range(y.shape[1]):
        y0 = y_test[:, i]
        if isinstance(y0, pd.core.series.Series):
            y0 = y0.values
        r2, rmse = density_scatter_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            file_name=f"{outname}_val_i{i}.png",
        )
        residual_box_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            outname=f"{outname}_resid_i{i}.png",
        )

    return model_regress, r2, rmse


def data_train_lgbbc(X, y, outname="test07_agb", scale_y=None, param_grid=None, show_plot=True):
    if X.shape[0] > 30000:
        test_size = 3000
    else:
        test_size = 0.1
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=777
    )
    if X_train.shape[0] > 8000:
        _, X_cv, _, y_cv = train_test_split(
            X_train, y_train, test_size=8000, random_state=666
        )
    else:
        X_cv = X_train
        y_cv = y_train
    model_regress = StackRegressor(X_cv, y_cv)
    if os.path.isfile("{}_training.pkl".format(outname)):
        model_regress.load_models("{}_training.pkl".format(outname))
    else:
        if param_grid is None:
            param_grid = {
                "learn__estimator__n_estimators": [600, ],
                "learn__estimator__num_leaves": [50, ],
                "learn__estimator__learning_rate": [0.01, ],
            }
        model_pipe, params_grid = model_regress.setup_lgb_model(
            param_grid=param_grid
        )
        model_regress.grid_opts(model_pipe, params_grid, k=3, n_jobs=-1)
        model_regress.meta_model_biascorr(X=X_train, y=y_train, k=5)
        model_regress.save_models(outname="{}_training.pkl".format(outname))

    model_y_pred = model_regress.meta_model_predict_biascorr(X_test, y_test)
    if scale_y is not None:
        model_y_pred = scale_y.inverse_transform(model_y_pred)
        y_test = scale_y.inverse_transform(y_test)
    # model_y_pred[model_y_pred < 0] = 0

    if isinstance(y_test, pd.core.frame.DataFrame):
        y_test = y_test.values
    if show_plot:
        for i in range(y_test.shape[1]):
            if y_test.shape[0]>10000:
                idx = np.random.RandomState(77).randint(y_test.shape[0], size=10000)
            else:
                idx = np.arange(y_test.shape[0])
            y0 = y_test[idx, i]
            y1 = model_y_pred[idx, i]
            density_scatter_plot(
                y0[~np.isnan(y0)],
                y1[~np.isnan(y0)],
                file_name=f"{outname}_scatter_i{i}.png",
            )
            # residual_box_plot(
            #     y0[~np.isnan(y0)],
            #     y1[~np.isnan(y0)],
            #     outname=f"{outname}_resid_i{i}.png",
            #     floating=False,
            # )
            # residual2_box_plot(
            #     y0[~np.isnan(y0)],
            #     y1[~np.isnan(y0)],
            #     outname=f"{outname}_resid2_i{i}.png",
            #     floating=False,
            # )
    return model_regress, y_test, model_y_pred, X_train, y_train, X_test


def data_train_lgb(X, y, outname="test07_agb", scale_y=None):
    if X.shape[0] > 50000:
        test_size = 5000
    else:
        test_size = 0.1
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=77
    )
    if X_train.shape[0] > 8000:
        _, X_cv, _, y_cv = train_test_split(
            X_train, y_train, test_size=8000, random_state=77
        )
    else:
        X_cv = X_train
        y_cv = y_train
    model_regress = StackRegressor(X_cv, y_cv)
    model_pipe, params_grid = model_regress.setup_lgb_model(
        param_grid={
            "learn__estimator__n_estimators": [200],
            "learn__estimator__num_leaves": [100],
            "learn__estimator__learning_rate": [0.01],
        }
    )
    model_regress.grid_opts(model_pipe, params_grid, k=3, n_jobs=-1)
    model_regress.meta_model(X=X_train, y=y_train, k=3)
    model_regress.save_models(outname="{}_training.pkl".format(outname))

    model_y_pred = model_regress.meta_model_predict(X_test, y_test)
    # model_y_pred[model_y_pred < 0] = 0
    for i in range(y_test.shape[1]):
        y0 = y_test[:, i]
        if isinstance(y0, pd.core.series.Series):
            y0 = y0.values
        r2, rmse = density_scatter_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            file_name=f"{outname}_scatter_i{i}.png",
        )
        residual_box_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            outname=f"{outname}_resid_i{i}.png",
            floating=False,
        )
        residual2_box_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            outname=f"{outname}_resid2_i{i}.png",
            floating=False,
        )
    # i = 0
    # y0 = y_test
    # if isinstance(y0, pd.core.series.Series):
    #     y0 = y0.values
    # r2, rmse = density_scatter_plot(
    #     y0[~np.isnan(y0)],
    #     model_y_pred[~np.isnan(y0)],
    #     file_name=f"{outname}_scatter_i{i}.png",
    # )
    # residual_box_plot(
    #     y0[~np.isnan(y0)],
    #     model_y_pred[~np.isnan(y0)],
    #     outname=f"{outname}_resid_i{i}.png",
    # )

    return model_regress, y_test, model_y_pred, X_train, y_train, X_test


def data_train_rfe(X, y, outname="test07_agb"):
    if X.shape[0] > 50000:
        test_size = 5000
    else:
        test_size = 0.1
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=77
    )
    if X_train.shape[0] > 2000:
        _, X_cv, _, y_cv = train_test_split(
            X_train, y_train, test_size=2000, random_state=77
        )
    else:
        X_cv = X_train
        y_cv = y_train

    model_regress = StackRegressor(X_cv, y_cv)
    model_pipe, params_grid = model_regress.setup_rfecv_model(
        param_grid={
            "scale": [RobustScaler(), StandardScaler(), PowerTransformer(),
                      QuantileTransformer(output_distribution='normal')],
            "anova__percentile": [10, 20, 30, 40, 50, 60, 70, 80, 90],
            "poly": [PolynomialFeatures(degree=2)],
        }
    )
    model_regress.grid_opts(model_pipe, params_grid, k=3)

    model_regress.meta_model_biascorr(X=X_train, y=y_train, k=3)
    # model_regress.meta_model(X=X_train, y=y_train, k=3)
    model_regress.save_models(outname="{}_training.pkl".format(outname))
    # model_y_pred = model_regress.meta_model_predict(X_test)
    model_y_pred = model_regress.meta_model_predict_biascorr(X_test)
    print(model_regress.best_models[0][-1].support_)
    print(model_regress.best_models[0][-1].estimator_)
    print(model_regress.best_models[0][-1].estimator_.coef_)

    if isinstance(y_test, pd.core.series.Series):
        y_test = y_test.values

    i = 0
    y0 = y_test
    if isinstance(y0, pd.core.series.Series):
        y0 = y0.values
    r2, rmse = density_scatter_plot(
        y0[~np.isnan(y0)],
        model_y_pred[~np.isnan(y0), ],
        file_name=f"{outname}_scatter_i{i}.png",
    )
    residual_box_plot(
        y0[~np.isnan(y0)],
        model_y_pred[~np.isnan(y0), ],
        outname=f"{outname}_resid_i{i}.png",
    )

    return model_regress, r2, rmse, X_test, y_test


def data_train_ridge(X, y, outname="test07_agb"):
    if X.shape[0] > 50000:
        test_size = 5000
    else:
        test_size = 0.1
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=77
    )
    if X_train.shape[0] > 8000:
        _, X_cv, _, y_cv = train_test_split(
            X_train, y_train, test_size=8000, random_state=77
        )
    else:
        X_cv = X_train
        y_cv = y_train
    model_regress = StackRegressor(X_cv, y_cv)
    model_pipe, params_grid = model_regress.setup_ridgecv_model(
        param_grid={
            "scale": [StandardScaler(), RobustScaler(), PowerTransformer(), QuantileTransformer()],
            # "scale": [RobustScaler()],
            "poly": [PolynomialFeatures(1),PolynomialFeatures(2),
                    ],
        }
    )
    model_regress.grid_opts(model_pipe, params_grid, k=3)

    model_regress.meta_model(X=X_train, y=y_train, k=3)
    model_regress.save_models(outname="{}_training.pkl".format(outname))

    model_y_pred = model_regress.meta_model_predict(X_test, y_test)
    # model_y_pred[model_y_pred < 0] = 0
    for i in range(y_test.shape[1]):
        y0 = y_test[:, i]
        if isinstance(y0, pd.core.series.Series):
            y0 = y0.values
        r2, rmse = density_scatter_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            file_name=f"{outname}_scatter_i{i}.png",
        )
        residual_box_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            outname=f"{outname}_resid_i{i}.png",
            floating=False,
        )
        residual2_box_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            outname=f"{outname}_resid2_i{i}.png",
            floating=False,
        )
    return model_regress, X_test, y_test


def data_train_ensemble(X, y, outname="test07_agb"):
    if X.shape[0] > 50000:
        test_size = 5000
    else:
        test_size = 0.1
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=77
    )
    if X_train.shape[0] > 8000:
        _, X_cv, _, y_cv = train_test_split(
            X_train, y_train, test_size=8000, random_state=77
        )
    else:
        X_cv = X_train
        y_cv = y_train
    model_regress = StackRegressor(X_cv, y_cv)
    model_pipe, params_grid = model_regress.setup_xgb_model(
        param_grid={
            # "pca": [None],
            "learn__estimator__n_estimators": [250, 500],
            "learn__estimator__max_depth": [6, 9, 12, 15],
            "learn__estimator__colsample_bytree": [0.3, 0.6, 0.9],
        }
    )
    model_regress.grid_opts(model_pipe, params_grid, k=3)
    model_pipe, params_grid = model_regress.setup_lgb_model(
        param_grid={
            "learn__estimator__n_estimators": [200],
            "learn__estimator__num_leaves": [100],
            "learn__estimator__learning_rate": [0.01],
        }
    )
    model_regress.grid_opts(model_pipe, params_grid, k=3)
    model_pipe, params_grid = model_regress.setup_ridgecv_model(
        param_grid={
            "scale": [StandardScaler(), RobustScaler(), PowerTransformer(), QuantileTransformer()],
            "poly": [PolynomialFeatures(1),PolynomialFeatures(2),
                    ],
        }
    )
    model_regress.grid_opts(model_pipe, params_grid, k=3)

    model_regress.meta_model(X=X_train, y=y_train, k=3)
    model_regress.save_models(outname="{}_training.pkl".format(outname))

    model_y_pred = model_regress.meta_model_predict(X_test, y_test)
    # model_y_pred[model_y_pred < 0] = 0
    for i in range(y_test.shape[1]):
        y0 = y_test[:, i]
        if isinstance(y0, pd.core.series.Series):
            y0 = y0.values
        r2, rmse = density_scatter_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            file_name=f"{outname}_scatter_i{i}.png",
        )
        residual_box_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            outname=f"{outname}_resid_i{i}.png",
            floating=False,
        )
        residual2_box_plot(
            y0[~np.isnan(y0)],
            model_y_pred[~np.isnan(y0), i],
            outname=f"{outname}_resid2_i{i}.png",
            floating=False,
        )
    return model_regress, r2, rmse


def data_train_ridgeClassifier(X, y, outname="test07_agb"):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.1, random_state=777
    )
    if X_train.shape[0] > 2000:
        _, X_cv, _, y_cv = train_test_split(
            X_train, y_train, test_size=2000, random_state=77
        )
    else:
        X_cv = X_train
        y_cv = y_train

    model_classify = StackClassifier(X_cv, y_cv)
    model_pipe, params_grid = model_classify.setup_ridgecv_model(
        param_grid={
            "scale": [StandardScaler(), RobustScaler(), PowerTransformer(), QuantileTransformer()],
            # "scale": [RobustScaler()],
            "poly": [PolynomialFeatures(1),PolynomialFeatures(2),
                    ],
        }
    )
    model_classify.grid_opts(model_pipe, params_grid, k=3)

    model_classify.meta_model(X=X_train, y=y_train, k=3)
    model_classify.save_models(outname="{}_training.pkl".format(outname))


    return model_classify, X_test, y_test


l2 = tf.keras.regularizers.l2


class ConvBlock(tf.keras.Model):
    """Convolutional Block consisting of (batchnorm->relu->conv).
  Arguments:
    num_filters: number of filters passed to a convolutional layer.
    data_format: "channels_first" or "channels_last"
    bottleneck: if True, then a 1x1 Conv is performed followed by 3x3 Conv.
    weight_decay: weight decay
    dropout_rate: dropout rate.
  """

    def __init__(
        self, num_filters, data_format, bottleneck, weight_decay=1e-4, dropout_rate=0.2, kernel_size=3,
    ):
        super(ConvBlock, self).__init__()
        axis = -1 if data_format == "channels_last" else 1
        inter_filter = num_filters * 4
        self.bottleneck = bottleneck
        self.bn1 = tf.keras.layers.BatchNormalization(axis=axis)
        self.relu1 = tf.keras.layers.ReLU()
        self.dropout = tf.keras.layers.Dropout(dropout_rate)
        self.conv2 = tf.keras.layers.Conv2D(
            num_filters,
            kernel_size,
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
            kernel_regularizer=l2(weight_decay),
        )

        if self.bottleneck:
            self.conv1 = tf.keras.layers.Conv2D(
                inter_filter,
                1,
                padding="same",
                use_bias=False,
                kernel_initializer="he_normal",
                kernel_regularizer=l2(weight_decay),
            )
            self.bn2 = tf.keras.layers.BatchNormalization(axis=axis)
            self.relu2 = tf.keras.layers.ReLU()

    def call(self, x, training=True):
        output = self.bn1(x, training=training)
        output = self.relu1(output)
        if self.bottleneck:
            output = self.conv1(output)
            output = self.bn2(output, training=training)
            output = self.relu2(output)
        output = self.conv2(output)
        output = self.dropout(output, training=training)
        return output


class TransitionBlock(tf.keras.Model):
    """Transition Block to reduce the number of features.
  Arguments:
    num_filters: number of filters passed to a convolutional layer.
    data_format: "channels_first" or "channels_last"
    weight_decay: weight decay
    dropout_rate: dropout rate.
  """

    def __init__(self, num_filters, data_format, weight_decay=1e-4, dropout_rate=0., pool_size=(2,2)):
        super(TransitionBlock, self).__init__()
        axis = -1 if data_format == "channels_last" else 1

        self.batchnorm = tf.keras.layers.BatchNormalization(axis=axis)
        self.conv = tf.keras.layers.Conv2D(
            num_filters,
            (1, 1),
            padding="same",
            use_bias=False,
            data_format=data_format,
            kernel_initializer="he_normal",
            kernel_regularizer=l2(weight_decay),
        )
        self.avg_pool = tf.keras.layers.AveragePooling2D(data_format=data_format, pool_size=pool_size)

    def call(self, x, training=True):
        output = self.batchnorm(x, training=training)
        output = self.conv(tf.keras.layers.ReLU()(output))
        output = self.avg_pool(output)
        return output


class DenseBlock(tf.keras.Model):
    """Dense Block.
  It consists of ConvBlocks where each block's output is concatenated
  with its input.
  Arguments:
    num_layers: Number of layers in each block.
    growth_rate: number of filters to add per conv block.
    data_format: "channels_first" or "channels_last"
    bottleneck: boolean, that decides which part of ConvBlock to call.
    weight_decay: weight decay
    dropout_rate: dropout rate.
  """

    def __init__(
        self,
        num_layers,
        growth_rate,
        data_format,
        bottleneck,
        weight_decay=1e-4,
        dropout_rate=0.,
    ):
        super(DenseBlock, self).__init__()
        self.num_layers = num_layers
        self.axis = -1 if data_format == "channels_last" else 1

        self.blocks = []
        for _ in range(int(self.num_layers)):
            self.blocks.append(
                ConvBlock(
                    growth_rate, data_format, bottleneck, weight_decay, dropout_rate
                )
            )

    def call(self, x, training=True):
        for i in range(int(self.num_layers)):
            output = self.blocks[i](x, training=training)
            x = tf.concat([x, output], axis=self.axis)

        return x


class DenseNet(tf.keras.Model):
    """Creating the Densenet Architecture.
  Arguments:
    growth_rate: number of filters to add per conv block.
    output_classes: number of output classes.
    num_layers_in_each_block: number of layers in each block.
                              If -1, then we calculate this by (depth-3)/4.
                              If positive integer, then it is used as the
                                number of layers per block.
                              If list or tuple, then this list is used directly.
    data_format: "channels_first" or "channels_last"
    bottleneck: boolean, to decide which part of conv block to call.
    compression: reducing the number of inputs(filters) to the transition block.
    weight_decay: weight decay
    dropout_rate: dropout rate.
    pool_initial: If True add a 7x7 conv with stride 2 followed by 3x3 maxpool
                  else, do a 3x3 conv with stride 1.
    include_top: If true, GlobalAveragePooling Layer and Dense layer are
                 included.
  """

    def __init__(
        self,
        growth_rate=12,
        output_classes=1,
        num_layers_in_each_block=[4, 4, 4],
        data_format="channels_last",
        bottleneck=True,
        compression=0.5,
        weight_decay=1e-4,
        dropout_rate=0.2,
        pool_initial=False,
        include_top=True,
    ):
        super(DenseNet, self).__init__()
        self.growth_rate = growth_rate
        self.output_classes = output_classes
        self.num_layers_in_each_block = num_layers_in_each_block
        self.data_format = data_format
        self.bottleneck = bottleneck
        self.compression = compression
        self.weight_decay = weight_decay
        self.dropout_rate = dropout_rate
        self.pool_initial = pool_initial
        self.include_top = include_top

        axis = -1 if self.data_format == "channels_last" else 1
        self.num_of_blocks = len(num_layers_in_each_block)

        # setting the filters and stride of the initial covn layer.
        if self.pool_initial:
            init_filters = (7, 7)
            stride = (2, 2)
        else:
            init_filters = (3, 3)
            stride = (1, 1)

        self.num_filters = 2 * self.growth_rate

        # first conv and pool layer
        self.conv1 = tf.keras.layers.Conv2D(
            self.num_filters,
            init_filters,
            strides=stride,
            padding="same",
            use_bias=False,
            data_format=self.data_format,
            kernel_initializer="he_normal",
            kernel_regularizer=l2(self.weight_decay),
        )
        if self.pool_initial:
            self.pool1 = tf.keras.layers.MaxPooling2D(
                pool_size=(3, 3),
                strides=(2, 2),
                padding="same",
                data_format=self.data_format,
            )
            self.batchnorm1 = tf.keras.layers.BatchNormalization(axis=axis)

        self.batchnorm2 = tf.keras.layers.BatchNormalization(axis=axis)

        # calculating the number of filters after each block
        num_filters_after_each_block = [self.num_filters]
        for i in range(1, self.num_of_blocks):
            temp_num_filters = num_filters_after_each_block[i - 1] + (
                self.growth_rate * self.num_layers_in_each_block[i - 1]
            )
            # using compression to reduce the number of inputs to the
            # transition block
            temp_num_filters = int(temp_num_filters * compression)
            num_filters_after_each_block.append(temp_num_filters)

        # dense block initialization
        self.dense_blocks = []
        self.transition_blocks = []
        for i in range(self.num_of_blocks):
            self.dense_blocks.append(
                DenseBlock(
                    self.num_layers_in_each_block[i],
                    self.growth_rate,
                    self.data_format,
                    self.bottleneck,
                    self.weight_decay,
                    self.dropout_rate,
                )
            )
            if i + 1 < self.num_of_blocks:
                self.transition_blocks.append(
                    TransitionBlock(
                        num_filters_after_each_block[i + 1],
                        self.data_format,
                        self.weight_decay,
                        self.dropout_rate,
                    )
                )

        # last pooling and fc layer
        if self.include_top:
            self.last_pool = tf.keras.layers.GlobalAveragePooling2D(
                data_format=self.data_format
            )
            self.last_dense = tf.keras.layers.Dense(1024, activation="relu")
            self.last_dropout = tf.keras.layers.Dropout(self.dropout_rate)
            self.classifier = tf.keras.layers.Dense(self.output_classes)

    def call(self, x, training=True):
        output = self.conv1(x)

        if self.pool_initial:
            output = self.batchnorm1(output, training=training)
            output = tf.keras.layers.ReLU()(output)
            output = self.pool1(output)

        for i in range(self.num_of_blocks - 1):
            output = self.dense_blocks[i](output, training=training)
            output = self.transition_blocks[i](output, training=training)

        output = self.dense_blocks[self.num_of_blocks - 1](output, training=training)
        output = self.batchnorm2(output, training=training)
        output = tf.keras.layers.ReLU()(output)

        if self.include_top:
            output = self.last_pool(output)
            output = self.classifier(output)

        return output


def densenet_model(dn_structure, width, nbands_in, nbands_out):
    inputs = tf.keras.Input(batch_shape=(None, width, width, nbands_in))
    mlayer = DenseNet(
        num_layers_in_each_block=dn_structure,
        growth_rate=8,
        dropout_rate=0.,
        weight_decay=1e-4,
        compression=0.5,
        bottleneck=True,
        include_top=False,
    )(inputs)
    m2 = tf.keras.layers.GlobalAveragePooling2D()(mlayer)
    m2 = tf.keras.layers.Dense(64)(m2)
    outputs = tf.keras.layers.Dense(nbands_out)(m2)
    m = tf.keras.Model(inputs, outputs)
    return m


class DecodeBlock(tf.keras.Model):
    """Decoding Block to increase the number of features.
  Arguments:
    num_filters: number of filters passed to a convtransponse layer.
    data_format: "channels_first" or "channels_last"
    weight_decay: weight decay
    dropout_rate: dropout rate.
  """

    def __init__(self, num_filters, data_format="channels_last", weight_decay=1e-4, pool_size=(2,2)):
        super(DecodeBlock, self).__init__()
        axis = -1 if data_format == "channels_last" else 1


        self.batchnorm = tf.keras.layers.BatchNormalization(axis=axis)
        self.relu1 = tf.keras.layers.ReLU()
        self.conv = tf.keras.layers.Conv2D(
            num_filters,
            (1, 1),
            padding="same",
            use_bias=False,
            data_format=data_format,
            kernel_initializer="he_normal",
            kernel_regularizer=l2(weight_decay),
        )
        # self.unpool = tf.keras.layers.UpSampling2D(
        #     size=pool_size, interpolation='nearest'
        # )
        # self.unpool = tf.keras.layers.UpSampling2D(
        #     size=pool_size, interpolation='bilinear'
        # )
        self.unpool = tf.keras.layers.Conv2DTranspose(
            num_filters,
            pool_size,
            strides=pool_size,
            use_bias=False,
            data_format=data_format,
            kernel_initializer="he_normal",
            kernel_regularizer=l2(weight_decay),
        )

    def call(self, x, training=True):
        output = self.batchnorm(x, training=training)
        output = self.relu1(output)
        output = self.conv(output)
        output = self.unpool(output)
        return output


def unet_encode(
        un_structure,
        x=None,
        encoder_lst=None,
        growth_rate=8,
        dropout_rate=0.2,
        weight_decay=1e-4,
        compression=1,
        bottleneck=True,
        pool_size=(2, 2),
):
    """
    encoder step of unet structure
    :param x: input sensor with shape: ([None], width, width, depth)
    :param un_structure: list of denseblock structure, e.g. [3, 6, 9]
    :param encoder_lst: inherited encoder list if any
    :param growth_rate: number of filters for each additional block
    :param dropout_rate: dropout rate
    :param weight_decay: l2 regularizer
    :param compression: fraction of reduced filters
    :param bottleneck: use bottleneck resnet or not
    :param pool_size:  pool size in (width, width)
    :return: encoder_lst
    """
    num_filters = growth_rate * 2
    if x is not None and encoder_lst is None:
        x = DenseBlock(un_structure[0], num_filters, "channels_last", bottleneck, weight_decay, dropout_rate)(x)
        encoder_lst = [x]
    elif x is not None and encoder_lst is not None:
        x = DenseBlock(un_structure[0], num_filters, "channels_last", bottleneck, weight_decay, dropout_rate)(x)
        x = tf.concat([x, encoder_lst[-1]], axis=-1)   # ensure x and encoder_lst[-1] have the same dimensions
    elif x is None and encoder_lst is not None:
        x = encoder_lst[-1]
    else:
        raise ValueError('x and encoder_lst cannot both be None.')

    if len(un_structure) > 1:
        num_filters_lst = [int(x.shape[-1])]
        for i in range(0, len(un_structure)-2):
            temp_num_filters = num_filters_lst[i] + (growth_rate * un_structure[i])
            temp_num_filters = int(temp_num_filters * compression)
            num_filters_lst.append(temp_num_filters)
        # encoder
        for i, f in enumerate(un_structure[1:]):
            x = TransitionBlock(num_filters_lst[i], "channels_last", weight_decay, pool_size=pool_size)(x)
            x = DenseBlock(f, growth_rate, "channels_last", bottleneck, weight_decay, dropout_rate)(x)
            encoder_lst.append(x)
    return encoder_lst


def unet_decode(
        encoder_lst,
        decode_depth,
        decoder_lst=None,
        num_filters=16,
        dropout_rate=0.2,
        weight_decay=1e-4,
        bottleneck=True,
        pool_size=(2, 2),
):
    """
    decoder step of unet structure
    :param encoder_lst: list from the encoder step(s)
    :param decoder_lst: list of decoder if any
    :param decode_depth: define the decoder depth (>=0)
    :param num_filters: number of output filter for decoder block
    :param dropout_rate: dropout rate
    :param weight_decay: l2 regularizer
    :param bottleneck: use bottleneck resnet or not
    :param pool_size: pool size in (width, width)
    :return:
    """
    if decoder_lst is None:
        decoder_lst = []
    decoder_lst.append(encoder_lst[-1])
    encoder_inv = encoder_lst[::-1]
    if decode_depth == 0:
        x_fscale = []
        for lev in range(len(encoder_inv)):
            pool_scale = lev
            if pool_scale == 0:
                x = encoder_inv[lev]
            else:
                pool_size_enc = (pool_size[0]**pool_scale, pool_size[1]**pool_scale)
                x = TransitionBlock(
                    num_filters, "channels_last", weight_decay, pool_size=pool_size_enc
                )(encoder_inv[lev])
            x_fscale.append(x)
        x = tf.concat(x_fscale, axis=-1)
        decoder_lst.append(x)
    else:
        for i in range(decode_depth):
            x_fscale = []
            for lev in range(len(encoder_inv)):
                pool_scale = lev - i - 1
                if pool_scale < 0:
                    pool_size_dec = (pool_size[0]**(-1*pool_scale), pool_size[1]**(-1*pool_scale))
                    x = DecodeBlock(num_filters, "channels_last", weight_decay, pool_size=pool_size_dec)(decoder_lst[lev])
                elif pool_scale == 0:
                    x = encoder_inv[lev]
                else:
                    pool_size_enc = (pool_size[0]**pool_scale, pool_size[1]**pool_scale)
                    x = TransitionBlock(
                        num_filters, "channels_last", weight_decay, pool_size=pool_size_enc
                    )(encoder_inv[lev])
                # x = DenseBlock(1, num_filters, "channels_last", bottleneck, weight_decay, dropout_rate)(x)
                x_fscale.append(x)
            x = tf.concat(x_fscale, axis=-1)
            # x = DenseBlock(1, num_filters*4, "channels_last", bottleneck, weight_decay, dropout_rate)(x)
            decoder_lst.append(x)
    return decoder_lst


def unet_in_a50b1000_out_a100b1000(width_in_a, bands_in_a, bands_in_b, bands_out):
    """
    multi-input / multi-output unet model
    example usage of model compiling:
        model.compile(optimizer=tf.keras.optimizers.Adam(0.001),
                  loss=['mse', 'mae'],
                  metrics=[['mse'], ['mae']])

    :param width_in_a: width of higher res
    :param bands_in_a: bands of input A
    :param bands_in_b: bands of input B (16x smaller in xy size)
    :param bands_out: bands of outputs
    :return: tf keras model
    """
    inputA = tf.keras.Input(batch_shape=(None, width_in_a, width_in_a, bands_in_a), name='x1')
    inputB = tf.keras.Input(batch_shape=(None, width_in_a // 16, width_in_a // 16, bands_in_b), name='x2')
    encoder1 = unet_encode(
        [1, 1, 1, 1],   # 50 to 100, 200, 400, 800
        # [3, 3, 3, 3],   # 50 to 100, 200, 400, 800
        x=inputA,
        encoder_lst=None,
        pool_size=(2, 2),
    )
    encoder2 = unet_encode(
        [1, 1, 1, 1],   # 800/1k to 1.6k/2k, 3.2k/4k, 6.4k/8k, 12.8k/16k
        # [3, 3, 3, 3],   # 800/1k to 1.6k/2k, 3.2k/4k, 6.4k/8k, 12.8k/16k
        x=inputB,
        encoder_lst=encoder1,
        pool_size=(2, 2),
    )
    decoder = unet_decode(
        encoder2,
        7,
        decoder_lst=None,
    )
    print(f"Number of decoding layers: {len(decoder)}")

    # decoder4to7 = tf.keras.layers.UpSampling2D(
    #     size=(2 ** 3, 2 ** 3), interpolation='nearest'
    # )(decoder[4])
    # out1 = tf.concat([decoder[7], decoder4to7], axis=-1)
    # out1 = DenseBlock(1, 16, "channels_last", False)(out1)
    # out1 = tf.keras.layers.BatchNormalization(axis=-1)(out1)
    # out1 = tf.keras.layers.ReLU()(out1)
    # out1 = tf.keras.layers.Conv2D(
    #     bands_out,
    #     (1, 1),
    #     padding="same",
    #     use_bias=False,
    #     kernel_initializer="he_normal",
    #     kernel_regularizer=l2(1e-4),
    # )(out1)
    # m = tf.keras.Model(inputs=[inputA, inputB], outputs=out1)

    out1 = DenseBlock(1, 16, "channels_last", False)(decoder[7])
    out1 = tf.keras.layers.BatchNormalization(axis=-1)(out1)
    out1 = tf.keras.layers.ReLU()(out1)
    out1 = tf.keras.layers.Conv2D(
        1,
        (1, 1),
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        kernel_regularizer=l2(1e-4),
    )(out1)
    print(out1.shape)

    out2 = DenseBlock(1, 16, "channels_last", False)(decoder[4])
    out2 = tf.keras.layers.BatchNormalization(axis=-1)(out2)
    out2 = tf.keras.layers.ReLU()(out2)
    out2 = tf.keras.layers.Conv2D(
        1,
        (1, 1),
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        kernel_regularizer=l2(1e-4),
    )(out2)
    print(out2.shape)

    m = tf.keras.Model(inputs=[inputA, inputB], outputs=[out1, out2])

    return m


def unet_in_a1k_outa1k(width_in_a, bands_in_a, bands_out):
    """
    multi-input / multi-output unet model

    :param width_in_a: width of higher res 16x16
    :param bands_in_a: bands of input A
    :param bands_out: bands of outputs
    :return: tf keras model
    """
    inputA = tf.keras.Input(batch_shape=(None, width_in_a, width_in_a, bands_in_a), name='x1')
    encoder1 = unet_encode(
        [4, ],   # 800/1k to _
        x=inputA,
        encoder_lst=None,
        growth_rate=12,
        pool_size=(2, 2),
    )
    decoder = unet_decode(
        encoder1,
        0,
        decoder_lst=None,
        num_filters=48,
    )
    print(f"Number of decoding layers: {len(decoder)}")

    decoder_out = decoder[-1]
    # decoder_out = DenseBlock(1, 16, "channels_last", False)(decoder_out)
    # decoder_out = tf.keras.layers.BatchNormalization(axis=-1)(decoder_out)
    # decoder_out = tf.keras.layers.ReLU()(decoder_out)
    # decoder_out = tf.keras.layers.Conv2D(1, (1, 1))(decoder_out)
    # decoder_out = tf.keras.layers.Conv2D(
    #     1,
    #     (1, 1),
    #     padding="same",
    #     use_bias=False,
    #     kernel_initializer="he_normal",
    #     kernel_regularizer=l2(1e-4),
    # )(decoder_out)
    decoder_out = tf.keras.layers.Dense(1)(decoder_out)
    m = tf.keras.Model(inputs=[inputA], outputs=[decoder_out])
    return m


