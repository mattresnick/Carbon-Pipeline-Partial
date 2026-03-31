# import modules
import os
import sys
import glob
import time
import rioxarray
import xarray as xr
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dask.dataframe as dd
import scipy.ndimage as ndimage
import tensorflow as tf
from tensorflow.python.keras import backend as K
from sklearn.neighbors import NearestNeighbors
from skimage.util.shape import view_as_blocks
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import (
    PolynomialFeatures,
    StandardScaler,
    RobustScaler,
    PowerTransformer,
    QuantileTransformer,
)
import tensorflow_addons as tfa
import learn2map.raster_tools as rt
from sklearn.model_selection import (
    train_test_split,
)
import urllib3
from joblib import Parallel, delayed
from tqdm import tqdm
from tensorflow.python.keras import backend as K

sys.path.append('/data2/a2105_global100')
from a2105_global100.ml_functions import load_tf, reorganize_block_data, data_cnn_prediction, \
    density_scatter_plot, residual_box_plot, residual2_box_plot, \
    unet_encode, unet_decode, DecodeBlock, \
    regression_tfrecord_from_df, StackRegressor, extract_block_data
import a2105_global100.gedi_functions as gf


urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE
BATCH_SIZE = 256


def sample_normalize_xy(X, Y):
    sample_mean = tf.constant(
        [
            [
                [
                    4.6418205e-02, 1.6195051e-01, 8.7572202e-02,
                    1.3404459e-01, 4.0531594e-02, 5.4019067e+02,
                    1.5364012e-01, 1.6194092e-01,
                    1.45527076, 16.01359283
                ]
            ]
        ]
    )
    sample_std = tf.constant(
        [
            [
                [
                    3.5437502e-02, 1.0083786e-01, 6.3853748e-02,
                    9.6319959e-02, 2.8609153e-02, 3.7470444e+02,
                    8.2259081e-02, 6.7309268e-02,
                    21.18914223, 20.99400297
                ]
            ]
        ]
    )
    X = (X - sample_mean) / sample_std
    X = tf.where(tf.math.is_nan(X), tf.zeros_like(X), X)

    y_mean = tf.constant(
        [-3.7502663, -2.8419511, -1.9941893, -0.6060275, 1.1372564,
         3.4473672, 5.8165894, 7.119002, 8.298687, -2.789621,
         -1.868304, -0.93967277, 0.7211947, 3.2461333, 6.6754756,
         9.746811, 11.267772, 12.591354]
    )
    y_std = tf.constant(
        [0.6847215, 0.63653964, 0.7230444, 1.0795751, 1.8733281,
         3.0328674, 3.8487597, 4.1322875, 4.310326, 1.0997738,
         1.6690935, 2.226132, 3.1012874, 4.4880276, 6.0979066,
         7.0015607, 7.298829, 7.4801908]
    )
    Y = (Y - y_mean) / y_std
    # indices = tf.constant(list(range(0,7)) + list(range(11,18)))
    # Y = tf.gather(Y, indices)
    return X, Y


def random_rotate_image(image):
    # image = ndimage.rotate(image, np.random.uniform(-90, 90), reshape=False)
    image = ndimage.rotate(image, np.random.uniform(-90, 90), axes=(1, 2), reshape=False)
    return image


def augment(image, label):
    # print(image.shape)
    image = tf.image.random_brightness(image, max_delta=0.5)
    image = tf.image.random_contrast(image, 0.5, 1.5)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_flip_left_right(image)
    im_shape0 = tf.shape(image)
    image = tf.image.resize_with_crop_or_pad(image, 20, 20)
    im_shape1 = image.shape
    [image, ] = tf.py_function(random_rotate_image, [image], [tf.float32])
    image.set_shape(im_shape1)
    image = tf.image.random_crop(image, size=im_shape0)
    return image, label


def build_vrt_mosaic(in_file, out_file):
    in_fname = 'merge_list.txt'
    with open(in_fname, 'w') as f:
        f.writelines("%s\n" % i for i in in_file)
    command = f'gdalbuildvrt -overwrite -input_file_list {in_fname} {out_file}'
    print(command)
    output = os.system(command)
    print(output)


def footprint_to_grids(block_id, chunksize, path_tif, df2, dist, threshold, out_name):
    """
    Check granules from daac
    :param block_id:
    :param chunksize:
    :param path_tif:
    :param df2_path:
    :param dist:
    :param out_name:
    :return:
    """
    if os.path.isfile(f"{out_name}_{block_id[0]}_{block_id[1]}.pqt"):
        pass
    else:
        arr_patch, y1, x1, crs = reorganize_block_data(
            block_id,
            chunksize,
            path_tif,
            bands=[0, ],
            patchsize=(1, 1),
            strides=(1, 1),
        )
        arr_table = arr_patch.numpy().reshape(-1, arr_patch.shape[-1])
        df3 = gf.field_lidar_overlap(df2, arr_table[:, -2:], yx_col1=['lat', 'lon'],
                                  max_distance=dist, p=np.inf, thres=threshold,
                                  metrics=['mean'], keep_shape2=False)
        if df3.shape[0] > 0:
            df3.to_parquet(f"{out_name}_{block_id[0]}_{block_id[1]}.pqt")


start = time.time()
os.chdir("F:\Projects\\a1902alostexture\\gabon")   # input folder


#%% get gedi gridded csv
df2 = pd.read_csv('csvs/gedi_002_l2av2_filtered_xyz.csv', index_col=0)

mask_files = [
    "CGLS_GFC_meanvcf_gabon_100m_negbgv.tif",
    "CGLS_GFC_meanvcf_gabon_1km_negbgv.tif",
    "CGLS_GFC_meanvcf_gabon_500m_negbgv.tif"
]
chunk_size = 500

res_lst = ['100m', '1km', '500m']
dist_lst = [0.0009, 0.009, 0.0045]
thresholds = [3, 50, 20]
for k in range(2, 3):
    dist_lst_k = dist_lst[k]
    da_mask = rioxarray.open_rasterio(mask_files[k])
    ij_lst = [(i, j) for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))
              for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))]
    random.shuffle(ij_lst)

    out_prefix = f"gedi_grids/gedi_002_l2av2_{res_lst[k]}"
    Parallel(n_jobs=-1, prefer='threads')(
    # Parallel(n_jobs=-1)(
        delayed(footprint_to_grids)(
            ij, chunk_size, mask_files[k], df2, dist_lst_k/2, thresholds[k], out_prefix
        ) for ij in tqdm(ij_lst, desc='Main'))


#%% get gedi rasters in geotiff

for k in range(2, 3):
    df0 = dd.read_parquet(f'gedi_grids/gedi_002_l2av2_{res_lst[k]}_*.pqt')
    ds0 = df0[['y','x','rh98_mean']].compute().to_xarray()
    ds1 = ds0.set_index(index=("y", "x"))
    da1 = ds1.rh98_mean.unstack("index").expand_dims("band", axis=0)
    print(xr.where(da1>0, 1, 0).sum())

    da_mask = xr.open_rasterio(mask_files[k])
    da2 = da1.reindex_like(da_mask)
    print(xr.where(da2>0, 1, 0).sum())

    crs = da_mask.rio.crs
    gf.save_geotiff_0(da2, out_name=f"gedi_grids/gedi_002_l2av2_{res_lst[k]}_raster.tif", crs=crs)


#%% get training data
mask_file = "xlyrs_1km/mask_1km.tif"

# da_mask = xr.open_rasterio(mask_file)
# da_x = da_mask.x.values[::10]
# da_y = da_mask.y.values[::10]
# xv, yv = np.meshgrid(da_x, da_y)
# zv = da_mask.sel(
#     x=xr.DataArray(data=xv.ravel(), dims='z'),
#     y=xr.DataArray(data=yv.ravel(), dims='z'),
# ).values.ravel()
#
# valid_x = xv.ravel()[zv > -999]
# valid_y = yv.ravel()[zv > -999]
#
# train_x, test_x, train_y, test_y = train_test_split(valid_x, valid_y, test_size=0.2, random_state=777)
# df_train = pd.DataFrame({'y': train_y, 'x': train_x})
# df_test = pd.DataFrame({'y': test_y, 'x': test_x})
# df_train.to_csv('output/unet_inputab_gedi_v2ab_n3n50_gabon/train_blocks.csv')
# df_test.to_csv('output/unet_inputab_gedi_v2ab_n3n50_gabon/test_blocks.csv')


df_train = pd.read_csv('output/unet_inputab_gedi_v2ab_n3n50_gabon/train_blocks.csv', index_col=0)
df_test = pd.read_csv('output/unet_inputab_gedi_v2ab_n3n50_gabon/test_blocks.csv', index_col=0)
path_tifs = [
    'xlyrs_50m_2019_v3_probaxlc8.vrt',
    'xlyrs_1km_2019.vrt',
    # 'gedi_grids/gedi_002_l2av2_100m_2bands.vrt',
    'gedi_grids/gedi_002_l2av2_100m_raster.tif',
    'gedi_grids/gedi_002_l2av2_1km_raster.tif',
    'gedi_grids/gedi_002_l2av2_500m_raster.tif',
]
bands = [
    list(range(11)),
    list(range(10)),
    list(range(1)),
    list(range(1)),
    list(range(1)),
]
widths = [
    256, 16, 128, 16, 32
]
offsets = [
    128 * 0.00045,
    8 * 0.009,
    64 * 0.0009,
    8 * 0.009,
    16 * 0.009
]
pix_sizes = [
    0.00045,
    0.009,
    0.0009,
    0.009,
    0.0045,
]

path_tfrecord_prefix = 'output/unet_inputab_gedi_v2ab_n3n50_gabon/tfrecords'
for k in range(4, len(path_tifs)):
    regression_tfrecord_from_df(
        df_train,
        path_tifs[k],
        f"{path_tfrecord_prefix}/training_{k}.tfrecord",
        bands=bands[k],
        x_cols="xvar",
        y_cols="yvar",
        response=['NA'],
        loc=("y", "x"),
        offset=(-offsets[k], offsets[k]),
        blocksize=(widths[k], widths[k]),
        pix_size=pix_sizes[k],
    )
    regression_tfrecord_from_df(
        df_test,
        path_tifs[k],
        f"{path_tfrecord_prefix}/test_{k}.tfrecord",
        bands=bands[k],
        x_cols="xvar",
        y_cols="yvar",
        response=['NA'],
        loc=("y", "x"),
        offset=(-offsets[k], offsets[k]),
        blocksize=(widths[k], widths[k]),
        pix_size=pix_sizes[k],
    )


#%% combine training data and organize as unet input/output
widths = [
    256, 16, 128, 16, 32
]
path_training = [
    'output/unet_inputab_gedi_v2ab_n3n50_gabon/tfrecords/training_0.tfrecord',
    'output/unet_inputab_gedi_v2ab_n3n50_gabon/tfrecords/training_1.tfrecord',
    'output/unet_inputab_gedi_v2ab_n3n50_gabon/tfrecords/training_2.tfrecord',
    'output/unet_inputab_gedi_v2ab_n3n50_gabon/tfrecords/training_3.tfrecord',
    'output/unet_inputab_gedi_v2ab_n3n50_gabon/tfrecords/training_4.tfrecord',
]
path_test = [
    'output/unet_inputab_gedi_v2ab_n3n50_gabon/tfrecords/test_0.tfrecord',
    'output/unet_inputab_gedi_v2ab_n3n50_gabon/tfrecords/test_1.tfrecord',
    'output/unet_inputab_gedi_v2ab_n3n50_gabon/tfrecords/test_2.tfrecord',
    'output/unet_inputab_gedi_v2ab_n3n50_gabon/tfrecords/test_3.tfrecord',
    'output/unet_inputab_gedi_v2ab_n3n50_gabon/tfrecords/test_4.tfrecord',
]
ds0 = load_tf(
    path_training[0],
    x_features="xvar",
    y_feature="yvar",
    x_width=(widths[0], widths[0], 13),
    y_width=(1, ),
    compression="",
    n_jobs=AUTOTUNE,
)
ds1 = load_tf(
    path_training[1],
    x_features="xvar",
    y_feature="yvar",
    x_width=(widths[1], widths[1], 12),
    y_width=(1, ),
    compression="",
    n_jobs=AUTOTUNE,
)
ds2 = load_tf(
    path_training[2],
    x_features="xvar",
    y_feature="yvar",
    x_width=(widths[2], widths[2], 3),
    y_width=(1, ),
    compression="",
    n_jobs=AUTOTUNE,
)
ds3 = load_tf(
    path_training[3],
    x_features="xvar",
    y_feature="yvar",
    x_width=(widths[3], widths[3], 3),
    y_width=(1, ),
    compression="",
    n_jobs=AUTOTUNE,
)
ds4 = load_tf(
    path_training[4],
    x_features="xvar",
    y_feature="yvar",
    x_width=(widths[4], widths[4], 3),
    y_width=(1, ),
    compression="",
    n_jobs=AUTOTUNE,
)

X_list = []
for X, Y in ds0:
    X_list.append(X.numpy()[:,:,:-2])
x1_train = np.stack(X_list, axis=0)
X_list = []
for X, Y in ds1:
    X_list.append(X.numpy()[:,:,:-2])
x2_train = np.stack(X_list, axis=0)
X_list = []
for X, Y in ds2:
    X_list.append(X.numpy()[:,:,:-2])
y1_train = np.stack(X_list, axis=0)
X_list = []
for X, Y in ds3:
    X_list.append(X.numpy()[:,:,:-2])
y2_train = np.stack(X_list, axis=0)
X_list = []
for X, Y in ds4:
    X_list.append(X.numpy()[:,:,:-2])
y3_train = np.stack(X_list, axis=0)


ds0 = load_tf(
    path_test[0],
    x_features="xvar",
    y_feature="yvar",
    x_width=(widths[0], widths[0], 13),
    y_width=(1, ),
    compression="",
    n_jobs=AUTOTUNE,
)
ds1 = load_tf(
    path_test[1],
    x_features="xvar",
    y_feature="yvar",
    x_width=(widths[1], widths[1], 12),
    y_width=(1, ),
    compression="",
    n_jobs=AUTOTUNE,
)
ds2 = load_tf(
    path_test[2],
    x_features="xvar",
    y_feature="yvar",
    x_width=(widths[2], widths[2], 3),
    y_width=(1, ),
    compression="",
    n_jobs=AUTOTUNE,
)
ds3 = load_tf(
    path_test[3],
    x_features="xvar",
    y_feature="yvar",
    x_width=(widths[3], widths[3], 3),
    y_width=(1, ),
    compression="",
    n_jobs=AUTOTUNE,
)
ds4 = load_tf(
    path_test[4],
    x_features="xvar",
    y_feature="yvar",
    x_width=(widths[4], widths[4], 3),
    y_width=(1, ),
    compression="",
    n_jobs=AUTOTUNE,
)

X_list = []
for X, Y in ds0:
    X_list.append(X.numpy()[:,:,:-2])
x1_test = np.stack(X_list, axis=0)
X_list = []
for X, Y in ds1:
    X_list.append(X.numpy()[:,:,:-2])
x2_test = np.stack(X_list, axis=0)
X_list = []
for X, Y in ds2:
    X_list.append(X.numpy()[:,:,:-2])
y1_test = np.stack(X_list, axis=0)
X_list = []
for X, Y in ds3:
    X_list.append(X.numpy()[:,:,:-2])
y2_test = np.stack(X_list, axis=0)
X_list = []
for X, Y in ds4:
    X_list.append(X.numpy()[:,:,:-2])
y3_test = np.stack(X_list, axis=0)

knn1 = SimpleImputer(strategy='constant', fill_value=0)
x1_train = knn1.fit_transform(x1_train.reshape(4314, 256*256*11)).reshape(4314, 256, 256, 11)
x1_test = knn1.fit_transform(x1_test.reshape(1079, 256*256*11)).reshape(1079, 256, 256, 11)
x2_train = knn1.fit_transform(x2_train.reshape(4314, 16*16*10)).reshape(4314, 16, 16, 10)
x2_test = knn1.fit_transform(x2_test.reshape(1079, 16*16*10)).reshape(1079, 16, 16, 10)

x1n_test = (x1_test-np.nanmean(x1_train, axis=(0,1,2))[None,None,None,:])/np.nanstd(x1_train, axis=(0,1,2))[None,None,None,:]
x1n_train = (x1_train-np.nanmean(x1_train, axis=(0,1,2))[None,None,None,:])/np.nanstd(x1_train, axis=(0,1,2))[None,None,None,:]
x2n_test = (x2_test-np.nanmean(x2_train, axis=(0,1,2))[None,None,None,:])/np.nanstd(x2_train, axis=(0,1,2))[None,None,None,:]
x2n_train = (x2_train-np.nanmean(x2_train, axis=(0,1,2))[None,None,None,:])/np.nanstd(x2_train, axis=(0,1,2))[None,None,None,:]

del x1_train
del x1_test
del x2_train
del x2_test


#%% train 1km samples
BATCH_SIZE = 32
fname = 'output/unet_inputab_gedi_v2ab_n3n50_gabon/unet_in_a50b1000_out_a100b1000_model'

# ds0 = tf.data.Dataset.from_tensor_slices(
#     ({'x1': x1_train, 'x2': x2_train},
#      {'y': y_train})
# )
# # ds0 = tf.data.Dataset.from_tensor_slices(
# #     ([x1_train, x2_train], y_train)
# # )
# training_data = ds0.batch(BATCH_SIZE)
# ds0 = tf.data.Dataset.from_tensor_slices(
#     ({'x1': x1_test, 'x2': x2_test},
#      {'y': y_test})
# )
# # ds0 = tf.data.Dataset.from_tensor_slices(
# #     ([x1_test, x2_test], y_test)
# # )
# test_data = ds0.batch(BATCH_SIZE)


#
# def nan_loss_function(y_true, y_pred):
#     y_pred = tf.convert_to_tensor(y_pred)
#     y_true = tf.cast(y_true, y_pred.dtype)
#     y1p = tf.where(tf.math.is_nan(y_true), tf.zeros_like(y_true), y_pred)
#     y1t = tf.where(tf.math.is_nan(y_true), tf.zeros_like(y_true), y_pred)
#     # y1p = y_pred[~tf.math.is_nan(y_true)]
#     # y1t = y_true[~tf.math.is_nan(y_true)]
#     print(y_pred.shape)
#     print(K.mean(math_ops.squared_difference(y1p, y1t), axis=-1).shape)
#     # print(K.mean(math_ops.squared_difference(y_pred, y_true), axis=-1).shape)
#     # squared_difference = tf.square(y1t - y1p)
#     # loss = tf.reduce_mean(squared_difference, axis=-1)
#     return K.mean(math_ops.squared_difference(y1p, y1t), axis=-1)
#     # y_pred = ops.convert_to_tensor_v2(y_pred)
#     # y_true = math_ops.cast(y_true, y_pred.dtype)
#     # print(y_pred.shape)
#     # print(K.mean(math_ops.squared_difference(y_pred, y_true), axis=-1).shape)
#     # return K.mean(math_ops.squared_difference(y_pred, y_true), axis=-1)
#
#
# @keras_export('keras.losses.NanMeanSquaredError')
# class NanMeanSquaredError(LossFunctionWrapper):
#   def __init__(self,
#                reduction=losses_utils.ReductionV2.AUTO,
#                name='nan_mean_squared_error'):
#     super(NanMeanSquaredError, self).__init__(
#         nan_loss_function, name=name, reduction=reduction)
#

def custom_loss(y_true, y_pred):
    y_pred = tf.convert_to_tensor(y_pred)
    y_true = tf.cast(y_true, y_pred.dtype)
    y1p = y_pred[~tf.math.is_nan(y_true)]
    y1t = y_true[~tf.math.is_nan(y_true)]
    print(K.square(y1t - y1p).shape)
    custom_loss = K.square(y1t - y1p)
    return custom_loss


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
        [12, 6, 4, 2, 1],   # 800/1k to _
        x=inputA,
        encoder_lst=None,
        growth_rate=8,
        pool_size=(2, 2),
    )
    decoder = unet_decode(
        encoder1,
        4,
        decoder_lst=None,
        num_filters=32,
    )
    decoder_out = decoder[-1]
    decoder_out = tf.keras.layers.Dense(1)(decoder_out)
    m = tf.keras.Model(inputs=[inputA], outputs=[decoder_out])
    return m


mdl = unet_in_a1k_outa1k(16, 10, 1)
mdl.summary()
mdl.compile(
    optimizer=tf.keras.optimizers.Adam(),
    # loss=tf.keras.losses.get("MeanSquaredError"),
    # metrics=[tf.keras.metrics.get(metric) for metric in ["RootMeanSquaredError"]],
    # loss=nan_loss_function,
    loss=custom_loss,
    # loss=tf.keras.losses.MeanSquaredError(),
)
earlystop_callback = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', min_delta=0.001, verbose=1,
    patience=15, restore_best_weights=True)

history = mdl.fit(
    x=[x2n_train],
    y=y2_train[:,:,:,:1],
    batch_size=BATCH_SIZE,
    epochs=90,
    callbacks=[
        earlystop_callback,
    ],
    validation_data=([x2n_test], y2_test[:,:,:,:1])
)

predictions = mdl.predict([x2n_test], verbose=1)
y_test = y2_test
for i in range(1):
    y0 = y_test
    y1 = predictions
    density_scatter_plot(
        y0[~np.isnan(y0)],
        y1[~np.isnan(y0)],
        file_name=f"{fname}_b{i}_xyscatter.png"
    )
    residual_box_plot(
        y0[~np.isnan(y0)],
        y1[~np.isnan(y0)],
        floating=True,
        outname=f"{fname}_b{i}_residual.png"
    )
    residual2_box_plot(
        y0[~np.isnan(y0)],
        y1[~np.isnan(y0)],
        floating=True,
        outname=f"{fname}_b{i}_residual2.png"
    )


# mdl = unet_in_a50b1000_out_a100b1000(256, 11, 10, 2)
# mdl.compile(
#     optimizer=tf.keras.optimizers.Adam(),
#     loss=[custom_loss, custom_loss],
#     loss_weights=[1, 20],
# )

# history = mdl.fit(
#     x=[x1_train, x2_train],
#     y=[y1_train, y2_train],
#     batch_size=BATCH_SIZE,
#     epochs=50,
#     callbacks=[
#         earlystop_callback,
#     ],
#     validation_data=([x1_test, x2_test], [y1_test, y2_test])
# )
#
# mdl.save(fname)
#
# plt.figure(figsize=(6, 4))
# plt.plot(history.history["loss"], label="Training")
# plt.plot(history.history["val_loss"], label="Validation")
# plt.xlabel("Epoch")
# plt.ylabel("Loss")
# plt.legend(loc="upper right")
# plt.savefig(f"{fname}_history.png", dpi=300, bbox_inches='tight')
# plt.close()
#
#
# predictions = mdl.predict([x1_test, x2_test], verbose=1)
# y_test = [y1_test, y2_test]
# for i in range(2):
#     y0 = y_test[i]
#     y1 = predictions[i]
#     density_scatter_plot(
#         y0[~np.isnan(y0)],
#         y1[~np.isnan(y0)],
#         file_name=f"{fname}_b{i}_xyscatter.png"
#     )
#     residual_box_plot(
#         y0[~np.isnan(y0)],
#         y1[~np.isnan(y0)],
#         floating=True,
#         outname=f"{fname}_b{i}_residual.png"
#     )
#     residual2_box_plot(
#         y0[~np.isnan(y0)],
#         y1[~np.isnan(y0)],
#         floating=True,
#         outname=f"{fname}_b{i}_residual2.png"
#     )

print(1)



#%% train 1km & 100m samples (new restriction)
BATCH_SIZE = 24
fname = 'output/unet_inputab_gedi_v2ab_n3n50_gabon/unet_in_a50b1000_out_a100b1000_model_2lvnear'


def custom_loss(y_true, y_pred):
    y_pred = tf.convert_to_tensor(y_pred)
    y_true = tf.cast(y_true, y_pred.dtype)
    y1p = y_pred[~tf.math.is_nan(y_true)]
    y1t = y_true[~tf.math.is_nan(y_true)]
    print(K.square(y1t - y1p).shape)
    custom_loss = K.square(y1t - y1p)
    return custom_loss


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
        [2, 2, 4, 4, 6],   # 50 to 100, 200, 400, 800
        x=inputA,
        encoder_lst=None,
        pool_size=(2, 2),
    )
    encoder2 = unet_encode(
        [12, 6, ],   # 800/1k to 1.6k/2k, 3.2k/4k, 6.4k/8k, 12.8k/16k
        x=inputB,
        encoder_lst=encoder1,
        pool_size=(2, 2),
    )
    out_level = 4
    decoder = unet_decode(
        encoder2,
        out_level,
        decoder_lst=None,
        num_filters=48,
    )

    # out_lst = []
    # out_lst.append(decoder[out_level])
    # print(decoder[out_level].shape)
    # for i_dec in range(out_level):
    #     print(decoder[i_dec].shape)
    #     pool_size = 2**(out_level-i_dec)
    #     x = DecodeBlock(1, "channels_last", pool_size=(pool_size, pool_size))(decoder[i_dec])
    #     out_lst.append(x)
    # out1 = tf.concat(out_lst, axis=-1)
    # # out1 = decoder[out_level]
    # out1 = tf.keras.layers.Dense(1)(out1)
    # print(out1.shape)
    # out2 = tf.keras.layers.Cropping2D(cropping=((4, 4), (4, 4)))(out1)
    # out2 = tf.keras.layers.AveragePooling2D(pool_size=(10, 10))(out2)   # from 128x128 to 12x12
    # print(out2.shape)

    out1 = decoder[out_level]
    out1 = tf.keras.layers.Dense(1)(out1)
    out2 = decoder[1]
    out2 = tf.keras.layers.Dense(1)(out2)
    m = tf.keras.Model(inputs=[inputA, inputB], outputs=[out1, out2])

    return m


mdl = unet_in_a50b1000_out_a100b1000(256, 11, 10, 2)
mdl.summary()
mdl.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss=custom_loss,
)
earlystop_callback = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', min_delta=0.001, verbose=1,
    patience=15, restore_best_weights=True)

# ds0 = tf.data.Dataset.from_tensor_slices(
#     ({'x1': x1n_train, 'x2': x2n_train},
#      {'y1': y1_train, 'y2': y2_train})
# )
# # ds0 = tf.data.Dataset.from_tensor_slices(
# #     ([x1_train, x2_train], y_train)
# # )
# training_data = ds0.batch(BATCH_SIZE)
#
# ds0 = tf.data.Dataset.from_tensor_slices(
#     ({'x1': x1n_test, 'x2': x2n_test},
#      {'y1': y1_test, 'y2': y2_test})
# )
# # ds0 = tf.data.Dataset.from_tensor_slices(
# #     ([x1_test, x2_test], y_test)
# # )
# test_data = ds0.batch(BATCH_SIZE)

# y2_train = y2_train[:, 2:-2, 2:-2, :]
# y2_test = y2_test[:, 2:-2, 2:-2, :]

history = mdl.fit(
    x=[x1n_train, x2n_train],
    y=[y1_train, y2_train],
    batch_size=BATCH_SIZE,
    # x=training_data,
    epochs=150,
    callbacks=[
        earlystop_callback,
    ],
    validation_data=([x1n_test, x2n_test], [y1_test, y2_test]),
    # validation_data=test_data,
)

mdl.save(fname)

plt.figure(figsize=(6, 4))
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(loc="upper right")
plt.savefig(f"{fname}_history.png", dpi=300, bbox_inches='tight')
plt.close()

predictions = mdl.predict([x1n_test, x2n_test], batch_size=BATCH_SIZE, verbose=1)
y_test = [y1_test, y2_test]
for i in range(2):
    y0 = y_test[i]
    y1 = predictions[i]
    density_scatter_plot(
        y0[~np.isnan(y0)],
        y1[~np.isnan(y0)],
        file_name=f"{fname}_b{i}_xyscatter.png"
    )
    residual_box_plot(
        y0[~np.isnan(y0)],
        y1[~np.isnan(y0)],
        floating=True,
        outname=f"{fname}_b{i}_residual.png"
    )
    residual2_box_plot(
        y0[~np.isnan(y0)],
        y1[~np.isnan(y0)],
        floating=True,
        outname=f"{fname}_b{i}_residual2.png"
    )



#%% train 1km & 100m & 500m samples (new restriction)
BATCH_SIZE = 24
# BATCH_SIZE = 24
fname = 'output/unet_inputab_gedi_v2ab_n3n50_gabon/unet_in_a50b1000_out_a100b1000_model_3lvdecov_2depth'


def custom_loss(y_true, y_pred):
    y_pred = tf.convert_to_tensor(y_pred)
    y_true = tf.cast(y_true, y_pred.dtype)
    y1p = y_pred[~tf.math.is_nan(y_true)]
    y1t = y_true[~tf.math.is_nan(y_true)]
    print(K.square(y1t - y1p).shape)
    custom_loss = K.square(y1t - y1p)
    return custom_loss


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
        [2, 2, 4, 5, 6],   # 50 to 100, 200, 400, 800
        # [2, 1, 1, 1, 1],   # 50 to 100, 200, 400, 800
        x=inputA,
        encoder_lst=None,
        pool_size=(2, 2),
    )
    encoder2 = unet_encode(
        [16, 8],   # 800/1k to 1.6k/2k, 3.2k/4k, 6.4k/8k, 12.8k/16k
        # [2, 1, 1, 1, 1, ],   # 800/1k to 1.6k/2k, 3.2k/4k, 6.4k/8k, 12.8k/16k
        x=inputB,
        encoder_lst=encoder1,
        pool_size=(2, 2),
    )
    out_level = 4
    decoder = unet_decode(
        encoder2,
        out_level,
        decoder_lst=None,
        num_filters=32,
    )

    # out_lst = []
    # out_lst.append(decoder[out_level])
    # print(decoder[out_level].shape)
    # for i_dec in range(out_level):
    #     print(decoder[i_dec].shape)
    #     pool_size = 2**(out_level-i_dec)
    #     x = DecodeBlock(1, "channels_last", pool_size=(pool_size, pool_size))(decoder[i_dec])
    #     out_lst.append(x)
    # out1 = tf.concat(out_lst, axis=-1)
    # # out1 = decoder[out_level]
    # out1 = tf.keras.layers.Dense(1)(out1)
    # print(out1.shape)
    # out2 = tf.keras.layers.Cropping2D(cropping=((4, 4), (4, 4)))(out1)
    # out2 = tf.keras.layers.AveragePooling2D(pool_size=(10, 10))(out2)   # from 128x128 to 12x12
    # print(out2.shape)

    out1 = decoder[out_level]
    out1 = tf.keras.layers.Dense(1)(out1)
    out2 = decoder[1]
    out2 = tf.keras.layers.Dense(1)(out2)
    out3 = decoder[2]
    out3 = tf.keras.layers.Dense(1)(out3)
    m = tf.keras.Model(inputs=[inputA, inputB], outputs=[out1, out2, out3])

    return m


mdl = unet_in_a50b1000_out_a100b1000(256, 11, 10, 2)
mdl.summary()
mdl.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss=custom_loss,
    loss_weights=[1, 17, 7],
    # loss_weights=[1, 1, 1],
)
earlystop_callback = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', min_delta=0.001, verbose=1,
    patience=15, restore_best_weights=True)

# ds0 = tf.data.Dataset.from_tensor_slices(
#     ({'x1': x1n_train, 'x2': x2n_train},
#      {'y1': y1_train, 'y2': y2_train})
# )
# # ds0 = tf.data.Dataset.from_tensor_slices(
# #     ([x1_train, x2_train], y_train)
# # )
# training_data = ds0.batch(BATCH_SIZE)
#
# ds0 = tf.data.Dataset.from_tensor_slices(
#     ({'x1': x1n_test, 'x2': x2n_test},
#      {'y1': y1_test, 'y2': y2_test})
# )
# # ds0 = tf.data.Dataset.from_tensor_slices(
# #     ([x1_test, x2_test], y_test)
# # )
# test_data = ds0.batch(BATCH_SIZE)

# y2_train = y2_train[:, 2:-2, 2:-2, :]
# y2_test = y2_test[:, 2:-2, 2:-2, :]

history = mdl.fit(
    x=[x1n_train, x2n_train],
    y=[y1_train, y2_train, y3_train],
    batch_size=BATCH_SIZE,
    # x=training_data,
    epochs=150,
    callbacks=[
        earlystop_callback,
    ],
    validation_data=([x1n_test, x2n_test], [y1_test, y2_test, y3_test]),
    # validation_data=test_data,
)

mdl.save(fname)

plt.figure(figsize=(6, 4))
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(loc="upper right")
plt.savefig(f"{fname}_history.png", dpi=300, bbox_inches='tight')
plt.close()

predictions = mdl.predict([x1n_test, x2n_test], batch_size=BATCH_SIZE, verbose=1)
y_test = [y1_test, y2_test, y3_test]
for i in range(3):
    y0 = y_test[i]
    y1 = predictions[i]
    density_scatter_plot(
        y0[~np.isnan(y0)],
        y1[~np.isnan(y0)],
        file_name=f"{fname}_b{i}_xyscatter.png"
    )
    residual_box_plot(
        y0[~np.isnan(y0)],
        y1[~np.isnan(y0)],
        floating=True,
        outname=f"{fname}_b{i}_residual.png"
    )
    residual2_box_plot(
        y0[~np.isnan(y0)],
        y1[~np.isnan(y0)],
        floating=True,
        outname=f"{fname}_b{i}_residual2.png"
    )



#%% train RF

fname = 'output/unet_inputab_gedi_v2ab_n3n50_gabon/rf_1000m_model'

x3n_train = x2n_train.reshape(-1, 10)
y3_train = y2_train.ravel()
x3n_train = x3n_train[~np.isnan(y3_train)]
y3_train = y3_train[~np.isnan(y3_train)]

x3n_test = x2n_test.reshape(-1, 10)
y3_test = y2_test.ravel()
x3n_test = x3n_test[~np.isnan(y3_test)]
y3_test = y3_test[~np.isnan(y3_test)]

_, X_cv, _, y_cv = train_test_split(
    x3n_train, y3_train, test_size=3000, random_state=77
)
model_regress = StackRegressor(X_cv, y_cv)
model_pipe, params_grid = model_regress.setup_rf_model(
    param_grid={
        "learn__n_estimators": [250, 500],
        "learn__max_depth": [7, 10, 13],
        "learn__min_samples_split": [2, 11],
    }
)
model_regress.grid_opts(model_pipe, params_grid, k=3, n_jobs=3)
model_regress.meta_model(X=x3n_train, y=y3_train, k=3)
model_regress.save_models(outname=f"{fname}_training.pkl")

predictions = model_regress.meta_model_predict(x3n_test, y3_test)
y_test = y3_test
for i in range(1):
    y0 = y_test
    y1 = predictions
    density_scatter_plot(
        y0[~np.isnan(y0)],
        y1[~np.isnan(y0)],
        file_name=f"{fname}_b{i}_xyscatter.png"
    )
    residual_box_plot(
        y0[~np.isnan(y0)],
        y1[~np.isnan(y0)],
        floating=True,
        outname=f"{fname}_b{i}_residual.png"
    )
    residual2_box_plot(
        y0[~np.isnan(y0)],
        y1[~np.isnan(y0)],
        floating=True,
        outname=f"{fname}_b{i}_residual2.png"
    )


#%% train RF (100m)

fname = 'output/unet_inputab_gedi_v2ab_n3n50_gabon/ridge_100m_model'
# fname = 'output/unet_inputab_gedi_v2ab_n3n50_gabon/rf_100m_model'

arr_patch = view_as_blocks(x1n_train, (1, 2, 2, 1))
x3n_train = arr_patch.reshape(-1, 11*4)
y3_train = y1_train.ravel()
x3n_train = x3n_train[~np.isnan(y3_train)]
# y3_train = y3_train[~np.isnan(y3_train)]
y3_train = y3_train[~np.isnan(y3_train)][:, None]

arr_patch = view_as_blocks(x1n_test, (1, 2, 2, 1))
x3n_test = arr_patch.reshape(-1, 11*4)
y3_test = y1_test.ravel()
x3n_test = x3n_test[~np.isnan(y3_test)]
# y3_test = y3_test[~np.isnan(y3_test)]
y3_test = y3_test[~np.isnan(y3_test)][:,None]

_, X_cv, _, y_cv = train_test_split(
    x3n_train, y3_train, test_size=3000, random_state=77
)
model_regress = StackRegressor(X_cv, y_cv)
# model_pipe, params_grid = model_regress.setup_rf_model(
#     param_grid={
#         "learn__n_estimators": [250, 500],
#         "learn__max_depth": [7, 10, 13],
#         "learn__min_samples_split": [2, 11],
#     }
# )
# model_pipe, params_grid = model_regress.setup_xgb_model(
#     param_grid={
#         # "pca": [None],
#         "learn__estimator__n_estimators": [250, 500],
#         "learn__estimator__max_depth": [6, 9, 12, 15],
#         "learn__estimator__colsample_bytree": [0.3, 0.6, 0.9],
#     }
# )
# model_pipe, params_grid = model_regress.setup_lgb_model(
#     param_grid={
#         "learn__estimator__n_estimators": [200, 300, 400, 500, 600],
#         "learn__estimator__num_leaves": [30, 45, 60],
#         "learn__estimator__learning_rate": [0.01, 0.001],
#     }
# )
model_pipe, params_grid = model_regress.setup_ridgecv_model(
    param_grid={
        "scale": [StandardScaler(), RobustScaler(), PowerTransformer(), QuantileTransformer()],
        "poly": [PolynomialFeatures(1), PolynomialFeatures(2), PolynomialFeatures(3),
                 ],
    }
)
model_regress.grid_opts(model_pipe, params_grid, k=3, n_jobs=3)
model_regress.meta_model(X=x3n_train, y=y3_train, k=3)
# model_regress.meta_model_biascorr(X=x3n_train, y=y3_train, k=3)
model_regress.save_models(outname=f"{fname}_training.pkl")

predictions = model_regress.meta_model_predict(x3n_test, y3_test)
# predictions = model_regress.meta_model_predict_biascorr(x3n_test, y3_test)
y_test = y3_test
for i in range(1):
    y0 = y_test
    y1 = predictions
    density_scatter_plot(
        y0[~np.isnan(y0)],
        y1[~np.isnan(y0)],
        file_name=f"{fname}_b{i}_xyscatter.png"
    )
    residual_box_plot(
        y0[~np.isnan(y0)],
        y1[~np.isnan(y0)],
        floating=True,
        outname=f"{fname}_b{i}_residual.png"
    )
    residual2_box_plot(
        y0[~np.isnan(y0)],
        y1[~np.isnan(y0)],
        floating=True,
        outname=f"{fname}_b{i}_residual2.png"
    )




#%% CNN predictions -------------------------------------------------------------------------------------------------
out_folder = "output/unet_inputab_gedi_v2ab_n3n50_gabon"
fname = f'{out_folder}/unet_in_a50b1000_out_a100b1000_model_deconv'
in_layers = [
    'xlyrs_50m_2019_v3_probaxlc8.vrt',
    'xlyrs_1km_2019.vrt',
]
out_masks = [
    'gedi_grids/gedi_002_l2av2_100m_raster.tif',
    'gedi_grids/gedi_002_l2av2_1km_raster.tif',
]


def custom_loss(y_true, y_pred):
    y_pred = tf.convert_to_tensor(y_pred)
    y_true = tf.cast(y_true, y_pred.dtype)
    y1p = y_pred[~tf.math.is_nan(y_true)]
    y1t = y_true[~tf.math.is_nan(y_true)]
    print(K.square(y1t - y1p).shape)
    custom_loss = K.square(y1t - y1p)
    return custom_loss


def xprep_model_2inputs(X_lst):
    x1_mean = np.array(
        [7.4959667e-03, 7.8050937e-03, 2.9671187e-02, 1.8402344e-02,
         3.8196947e-02, 1.4990924e-02, 6.1045795e+01, 7.6015475e-03,
         2.9896060e-02, 2.9678062e-02, 1.4992819e-02]
    )
    x1_std = np.array(
        [1.9405345e-02, 2.4188951e-02, 8.7912448e-02, 6.2409338e-02,
         1.2629978e-01, 4.3104343e-02, 1.9367101e+02, 2.1951362e-02,
         1.1801960e-01, 7.2492734e-02, 4.0671367e-02]
    )
    x2_mean = np.array(
        [2.9667496e+02, 1.9138973e+00, 3.6550235e-02, 8.3490945e-03,
         3.0013448e-01, 3.0399725e-02, 3.0032194e-01, 2.7977968e-02,
         6.7822106e-02, 1.1045272e-02]
    )
    x2_std = np.array(
        [2.7717951e+01, 4.8343521e-01, 1.3748568e-02, 3.8799932e-03,
         4.7333397e-02, 9.6730068e-03, 4.5781121e-02, 8.4985141e-03,
         2.5181061e-02, 5.5228625e-03]
    )
    X_lst[0] = (X_lst[0] - x1_mean[None, None, None, :]) / x1_std[None, None, None, :]
    X_lst[0] = np.where(np.isnan(X_lst[0]), np.zeros_like(X_lst[0]), X_lst[0])
    # X_lst[0] = X_lst[0][:, :-2]
    X_lst[1] = (X_lst[1] - x2_mean[None, None, None, :]) / x2_std[None, None, None, :]
    X_lst[1] = np.where(np.isnan(X_lst[1]), np.zeros_like(X_lst[1]), X_lst[1])

    return X_lst


def data_unet_prediction(
        inblk_id,   # ids for inputs
        outblk_id,  # ids for outputs
        in_layers,
        out_masks,
        cnn_model,
        bands=(np.arange(11), np.arange(10)),
        mask_band=6,
        in_chunks=(240, 12),
        in_patches=([256, 256], [16, 16]),
        out_chunks=(120, 12),
        out_patches=([128, 128], [16, 16]),
        scale=10,
        out_name="tmp"
):
    out_file1 = f"{out_name}_out0_{outblk_id[0][0]}_{outblk_id[0][1]}.tif"
    if os.path.isfile(out_file1):
        print(out_file1)
        return
    else:
        X_lst = []
        for i in range(len(in_layers)):
            data_mask = rioxarray.open_rasterio(in_layers[i], lock=False)
            arr_new, da1y, da1x, max_x, max_y = extract_block_data(
                data_mask, inblk_id[i], in_chunks[i], in_patches[i], (in_chunks[i], in_chunks[i]))
            print(arr_new.shape)
            if (i==0) & (~np.all(arr_new[mask_band, :, :] > -999)):
                return
            arr1 = arr_new[bands[i], :, :].transpose(1, 2, 0)[None, :, :, :]
            X_lst.append(arr1)
        X_lst = xprep_model_2inputs(X_lst)
        model_y_pred = cnn_model.predict(X_lst)

        # pred_lst = []
        for i in range(len(out_masks)):
            pred_i = (model_y_pred[i].transpose(0, 3, 1, 2)[0] * scale).astype(np.int16)
            data_mask = rioxarray.open_rasterio(out_masks[i], lock=False)
            crs = data_mask.rio.crs
            arr_new, da1y, da1x, _, _ = extract_block_data(
                data_mask, outblk_id[i], out_chunks[i], out_patches[i], (out_chunks[i], out_chunks[i]))
            print(arr_new.shape)
            print(da1y.shape)
            da1z = ('band', np.arange(1, pred_i.shape[0] + 1))
            buffer = (out_patches[i][0] - out_chunks[i]) // 2
            da2 = xr.DataArray(data=pred_i[:, buffer:-buffer, buffer:-buffer],
                               coords=(da1z, da1y[buffer:-buffer], da1x[buffer:-buffer]),
                               dims=('band', 'y', 'x'))
            da2 = da2.rio.set_crs(crs)
            da2 = da2.rio.set_nodata(-9999)
            out_file1 = f"{out_name}_out{i}_{outblk_id[0][0]}_{outblk_id[0][1]}.tif"
            da2.rio.to_raster(out_file1, compress='DEFLATE', predictor=2)

    return out_file1


cnn_model = tf.keras.models.load_model(fname, compile=False)

mask_band = 6
os.makedirs(f"{out_folder}/tiles", exist_ok=True)
out_prefix = f"{out_folder}/tiles/prediction_rh98_deconv"

in_chunks = (240, 12)
out_chunks = (120, 12)
da_mask = rioxarray.open_rasterio(in_layers[0], lock=False)
y0 = np.arange(np.floor(da_mask.shape[1] / in_chunks[0])) + 0.5
x0 = np.arange(np.floor(da_mask.shape[2] / in_chunks[0])) + 0.5
y1 = da_mask.y.values[(y0 * in_chunks[0]).astype(int)]
x1 = da_mask.x.values[(x0 * in_chunks[0]).astype(int)]
inblk_ids = []
for i in range(len(in_layers)):
    da_mask = rioxarray.open_rasterio(in_layers[i], lock=False)
    id0 = []
    for j in range(y0.shape[0]):
        for k in range(x0.shape[0]):
            i0 = np.abs(da_mask.y.values - y1[j]).argmin() / in_chunks[i] - 0.5
            j0 = np.abs(da_mask.x.values - x1[k]).argmin() / in_chunks[i] - 0.5
            id0.append((i0, j0))
    inblk_ids.append(id0)

outblk_ids = []
for i in range(len(out_masks)):
    da_mask = rioxarray.open_rasterio(out_masks[i], lock=False)
    id0 = []
    for j in range(y0.shape[0]):
        for k in range(x0.shape[0]):
            i0 = np.abs(da_mask.y.values - y1[j]).argmin() / out_chunks[i] - 0.5
            j0 = np.abs(da_mask.x.values - x1[k]).argmin() / out_chunks[i] - 0.5
            id0.append((i0, j0))
    outblk_ids.append(id0)


for i in range(len(inblk_ids[0])):
    print(i)
    data_unet_prediction(
        (inblk_ids[0][i], inblk_ids[1][i]),  # ids for inputs
        (outblk_ids[0][i], outblk_ids[1][i]),  # ids for outputs
        in_layers,
        out_masks,
        cnn_model,
        out_name=out_prefix,
    )

Parallel(n_jobs=-1, prefer="threads")(
    delayed(data_unet_prediction)(
        (inblk_ids[0][i], inblk_ids[1][i]),  # ids for inputs
        (outblk_ids[0][i], outblk_ids[1][i]),  # ids for outputs
        in_layers,
        out_masks,
        cnn_model,
        out_name=out_prefix
    ) for i in tqdm(range(len(inblk_ids[0]))))
print(time.time() - start)


for i in range(len(out_masks)):
    out_file = f"{out_folder}/prediction_rh98_deconv_out{i}.vrt"
    flist = f'{out_prefix}_out{i}*.tif'
    in_file = glob.glob(flist)
    build_vrt_mosaic(in_file, out_file)

    cog_file = f"{out_folder}/prediction_rh98_deconv_out{i}.tif"
    cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
           f"-co PREDICTOR=2 -co NUM_THREADS=ALL_CPUS"
    os.system(cmmd)



#%% CNN predictions (3lvdecov_2depth) ---------------------------------------------------------------------------------------
out_folder = "output/unet_inputab_gedi_v2ab_n3n50_gabon"
fname = f'{out_folder}/unet_in_a50b1000_out_a100b1000_model_3lvdecov_2depth'
in_layers = [
    'xlyrs_50m_2019_v3_probaxlc8_reg.tif',
    'xlyrs_1km_2019.vrt',
]
out_masks = [
    'gedi_grids/gedi_002_l2av2_100m_raster.tif',
    'gedi_grids/gedi_002_l2av2_1km_raster.tif',
    'gedi_grids/gedi_002_l2av2_500m_raster.tif',
]


def custom_loss(y_true, y_pred):
    y_pred = tf.convert_to_tensor(y_pred)
    y_true = tf.cast(y_true, y_pred.dtype)
    y1p = y_pred[~tf.math.is_nan(y_true)]
    y1t = y_true[~tf.math.is_nan(y_true)]
    print(K.square(y1t - y1p).shape)
    custom_loss = K.square(y1t - y1p)
    return custom_loss


def xprep_model_2inputs(X_lst):
    x1_mean = np.array(
        [7.4959667e-03, 7.8050937e-03, 2.9671187e-02, 1.8402344e-02,
         3.8196947e-02, 1.4990924e-02, 6.1045795e+01, 7.6015475e-03,
         2.9896060e-02, 2.9678062e-02, 1.4992819e-02]
    )
    x1_std = np.array(
        [1.9405345e-02, 2.4188951e-02, 8.7912448e-02, 6.2409338e-02,
         1.2629978e-01, 4.3104343e-02, 1.9367101e+02, 2.1951362e-02,
         1.1801960e-01, 7.2492734e-02, 4.0671367e-02]
    )
    x2_mean = np.array(
        [2.9667496e+02, 1.9138973e+00, 3.6550235e-02, 8.3490945e-03,
         3.0013448e-01, 3.0399725e-02, 3.0032194e-01, 2.7977968e-02,
         6.7822106e-02, 1.1045272e-02]
    )
    x2_std = np.array(
        [2.7717951e+01, 4.8343521e-01, 1.3748568e-02, 3.8799932e-03,
         4.7333397e-02, 9.6730068e-03, 4.5781121e-02, 8.4985141e-03,
         2.5181061e-02, 5.5228625e-03]
    )
    X_lst[0] = (X_lst[0] - x1_mean[None, None, None, :]) / x1_std[None, None, None, :]
    X_lst[0] = np.where(np.isnan(X_lst[0]), np.zeros_like(X_lst[0]), X_lst[0])
    # X_lst[0] = X_lst[0][:, :-2]
    X_lst[1] = (X_lst[1] - x2_mean[None, None, None, :]) / x2_std[None, None, None, :]
    X_lst[1] = np.where(np.isnan(X_lst[1]), np.zeros_like(X_lst[1]), X_lst[1])

    return X_lst


def data_unet_prediction(
        inblk_id,   # ids for inputs
        outblk_id,  # ids for outputs
        in_layers,
        out_masks,
        cnn_model,
        bands=(np.arange(11), np.arange(10)),
        mask_band=6,
        in_chunks=(160, 8),
        in_patches=([256, 256], [16, 16]),
        out_chunks=(80, 8, 16),
        # out_patches=([128, 128], [12, 12]),
        out_patches=([128, 128], [16, 16], [32, 32]),
        scale=10,
        out_name="tmp"
):
    out_file1 = f"{out_name}_out0_{outblk_id[0][0]}_{outblk_id[0][1]}.tif"
    if os.path.isfile(out_file1):
        print(out_file1)
        return
    else:
        X_lst = []
        for i in range(len(in_layers)):
            # print(in_layers[i])
            data_mask = rioxarray.open_rasterio(in_layers[i], lock=False)
            arr_new, da1y, da1x, max_x, max_y = extract_block_data(
                data_mask, inblk_id[i], in_chunks[i], in_patches[i], (in_chunks[i], in_chunks[i]))
            # print(arr_new.shape)
            if (i==0) & (~np.all(arr_new[mask_band, :, :] > -999)):
                return
            arr1 = arr_new[bands[i], :, :].transpose(1, 2, 0)[None, :, :, :]
            X_lst.append(arr1)
        X_lst = xprep_model_2inputs(X_lst)
        model_y_pred = cnn_model.predict(X_lst)

        # pred_lst = []
        for i in range(len(out_masks)):
            pred_i = (model_y_pred[i].transpose(0, 3, 1, 2)[0] * scale).astype(np.int16)
            data_mask = rioxarray.open_rasterio(out_masks[i], lock=False)
            crs = data_mask.rio.crs
            # print(out_masks[i])
            arr_new, da1y, da1x, _, _ = extract_block_data(
                data_mask, outblk_id[i], out_chunks[i], out_patches[i], (out_chunks[i], out_chunks[i]))
            # print(arr_new.shape)
            # print(da1y.shape)
            da1z = ('band', np.arange(1, pred_i.shape[0] + 1))
            buffer = (out_patches[i][0] - out_chunks[i]) // 2
            if buffer > 0:
                da2 = xr.DataArray(data=pred_i[:, buffer:-buffer, buffer:-buffer],
                                   coords=(da1z, da1y[buffer:-buffer], da1x[buffer:-buffer]),
                                   dims=('band', 'y', 'x'))
            else:
                da2 = xr.DataArray(data=pred_i,
                                   coords=(da1z, da1y, da1x),
                                   dims=('band', 'y', 'x'))
            da2 = da2.rio.set_crs(crs)
            da2 = da2.rio.set_nodata(-9999)
            out_file1 = f"{out_name}_out{i}_{outblk_id[0][0]}_{outblk_id[0][1]}.tif"
            da2.rio.to_raster(out_file1, compress='DEFLATE', predictor=2)

    return out_file1


cnn_model = tf.keras.models.load_model(fname, compile=False)

mask_band = 6
os.makedirs(f"{out_folder}/tiles", exist_ok=True)
out_prefix = f"{out_folder}/tiles/prediction_rh98_3lvdecov_2depth"

in_chunks = (100, 6)
out_chunks = (50, 6, 12)
da_mask = rioxarray.open_rasterio(in_layers[0], lock=False)
y0 = np.arange(np.floor(da_mask.shape[1] / in_chunks[0])) + 0.5
x0 = np.arange(np.floor(da_mask.shape[2] / in_chunks[0])) + 0.5
y1 = da_mask.y.values[(y0 * in_chunks[0]).astype(int)]
x1 = da_mask.x.values[(x0 * in_chunks[0]).astype(int)]
inblk_ids = []
for i in range(len(in_layers)):
    da_mask = rioxarray.open_rasterio(in_layers[i], lock=False)
    id0 = []
    for j in range(y0.shape[0]):
        for k in range(x0.shape[0]):
            i0 = np.abs(da_mask.y.values - y1[j]).argmin() / in_chunks[i] - 0.5
            j0 = np.abs(da_mask.x.values - x1[k]).argmin() / in_chunks[i] - 0.5
            id0.append((i0, j0))
    inblk_ids.append(id0)

outblk_ids = []
for i in range(len(out_masks)):
    da_mask = rioxarray.open_rasterio(out_masks[i], lock=False)
    id0 = []
    for j in range(y0.shape[0]):
        for k in range(x0.shape[0]):
            i0 = np.abs(da_mask.y.values - y1[j]).argmin() / out_chunks[i] - 0.5
            j0 = np.abs(da_mask.x.values - x1[k]).argmin() / out_chunks[i] - 0.5
            id0.append((i0, j0))
    outblk_ids.append(id0)


# for i in range(len(inblk_ids[0])):
#     print(i)
#     data_unet_prediction(
#         (inblk_ids[0][i], inblk_ids[1][i]),  # ids for inputs
#         (outblk_ids[0][i], outblk_ids[1][i]),  # ids for outputs
#         in_layers,
#         out_masks,
#         cnn_model,
#         in_chunks=in_chunks,
#         out_chunks=out_chunks,
#         out_name=out_prefix,
#     )

Parallel(n_jobs=-1, prefer="threads")(
    delayed(data_unet_prediction)(
        (inblk_ids[0][i], inblk_ids[1][i]),  # ids for inputs
        (outblk_ids[0][i], outblk_ids[1][i], outblk_ids[2][i]),  # ids for outputs
        in_layers,
        out_masks,
        cnn_model,
        in_chunks=in_chunks,
        out_chunks=out_chunks,
        out_name=out_prefix
    ) for i in tqdm(range(len(inblk_ids[0]))))
print(time.time() - start)


for i in range(len(out_masks)):
    out_file = f"{out_folder}/prediction_rh98_3lvdecov_2depth_out{i}.vrt"
    flist = f'{out_prefix}_out{i}*.tif'
    in_file = glob.glob(flist)
    build_vrt_mosaic(in_file, out_file)

    cog_file = f"{out_folder}/prediction_rh98_3lvdecov_2depth_out{i}.tif"
    cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
           f"-co PREDICTOR=2 -co NUM_THREADS=ALL_CPUS"
    os.system(cmmd)


