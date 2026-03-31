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
from sklearn.neighbors import NearestNeighbors
import tensorflow_addons as tfa
import learn2map.raster_tools as rt
import urllib3
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.append('/data2/a2105_global100')
from a2105_global100.ml_functions import load_tf, densenet_model, reorganize_block_data, data_cnn_prediction, \
    density_scatter_plot, residual_box_plot, residual2_box_plot, data_train_rfe, data_train_lgbbc, \
    regression_tfrecord_from_df
from a2105_global100.gedi_functions import field_lidar_overlap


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



start = time.time()
os.chdir("F:\Projects\\a1902alostexture\\test_data_drc")   # input folder


#%% get training csv
lidar_file = 'gedi_data/rh98_250m_5shot_mean.tiff'
da0 = rioxarray.open_rasterio(lidar_file, lock=False, chunks=(4, "auto", -1))[0,:,:].drop('band')


def get_training(rc, da0, chunk_size=284):
    da1 = da0[rc[0]:rc[0]+chunk_size, rc[1]:rc[1]+chunk_size]
    # da1 = da0.isel(x=slice(rc[0],rc[0]+chunk_size), y=slice(rc[1],rc[1]+chunk_size))
    daX = da1.stack(sample=("y", "x")).reset_index("sample")
    df1 = daX.to_pandas().rename('sample').to_frame()
    df1['y'] = daX.y.values
    df1['x'] = daX.x.values
    df2 = df1.dropna()
    return df2


# training
df0 = pd.read_csv('train_test_split/train.csv')
df_lst = Parallel(n_jobs=-1, prefer='threads')(
    # Parallel(n_jobs=-1)(
    delayed(get_training)(
        df0.iloc[i,:].values, da0,
    ) for i in tqdm(range(df0.shape[0]), desc='Main'))

df_train = pd.concat(df_lst, ignore_index=True)
df_train.to_csv('output/gedi_grids/lu_gedi_train.csv')

# validation
df0 = pd.read_csv('train_test_split/val.csv')
df_lst = Parallel(n_jobs=-1, prefer='threads')(
    # Parallel(n_jobs=-1)(
    delayed(get_training)(
        df0.iloc[i,:].values, da0,
    ) for i in tqdm(range(df0.shape[0]), desc='Main'))

df_val = pd.concat(df_lst, ignore_index=True)
df_val.to_csv('output/gedi_grids/lu_gedi_val.csv')

# test
df0 = pd.read_csv('train_test_split/test.csv')
df_lst = Parallel(n_jobs=-1, prefer='threads')(
    # Parallel(n_jobs=-1)(
    delayed(get_training)(
        df0.iloc[i,:].values, da0,
    ) for i in tqdm(range(df0.shape[0]), desc='Main'))

df_test = pd.concat(df_lst, ignore_index=True)
df_test.to_csv('output/gedi_grids/lu_gedi_test.csv')

#%%  pretrain (get training data)
path_tif = 'layers_2019/xlyrs_50m_2019_v3a.vrt'
path_tfrecord_prefix = f"output/tfrecords_n5/gedi006_training"
bands = list(range(11))
nbandsxy = 13
pix_size = 0.000449157642
offsets = 0.00005 + pix_size * 7.5
width = 15

df_train = pd.read_csv('output/gedi_grids/lu_gedi_train.csv', index_col=0)
# regression_tfrecord_from_df(
#     df_train,
#     path_tif,
#     f"{path_tfrecord_prefix}_training.tfrecord",
#     bands=bands,
#     x_cols="xvar",
#     y_cols="yvar",
#     response=['sample'],
#     loc=("y", "x"),
#     offset=(-offsets, offsets),
#     blocksize=(width, width)
# )
n = 631929
list_df = [df_train[i:i+n] for i in range(0, df_train.shape[0], n)]
Parallel(n_jobs=-1)(
    delayed(regression_tfrecord_from_df)(
        list_df[i],
        path_tif,
        f"{path_tfrecord_prefix}_train_{i}.tfrecord",
        bands=bands,
        x_cols="xvar",
        y_cols="yvar",
        response=['sample'],
        loc=("y", "x"),
        offset=(-offsets, offsets),
        blocksize=(width, width)
    ) for i in tqdm(range(6))
)

df_test = pd.read_csv('output/gedi_grids/lu_gedi_test.csv', index_col=0)
n = 85119
# list_df = [df_test[i:i+n].sample(20000) for i in range(0, df_test.shape[0], n)]
list_df = [df_test[i:i+n] for i in range(0, df_test.shape[0], n)]
Parallel(n_jobs=-1)(
    delayed(regression_tfrecord_from_df)(
        list_df[i],
        path_tif,
        f"{path_tfrecord_prefix}_test_{i}.tfrecord",
        bands=bands,
        x_cols="xvar",
        y_cols="yvar",
        response=['sample'],
        loc=("y", "x"),
        offset=(-offsets, offsets),
        blocksize=(width, width)
    ) for i in tqdm(range(6))
)


#%% pretrain - normalization

path_tfrecord = f"output/tfrecords_n5/gedi006_training_test_*.tfrecord"
ds_test1 = load_tf(
    path_tfrecord,
    x_features="xvar",
    y_feature="yvar",
    x_width=(width, width, nbandsxy),
    y_width=(1, ),
    compression="",
    n_jobs=AUTOTUNE,
)
list_n = Parallel(n_jobs=-1, prefer="threads")(
    delayed(int)(1) for _ in tqdm(ds_test1))
test_n = sum(list_n)
print(f'Test N = {test_n}')

X_list = []
y_list = []
for X, Y in ds_test1:
    X_list.append(X.numpy())
    y_list.append(Y.numpy())
X_test_all = np.stack(X_list, axis=0)
y_test_all = np.stack(y_list, axis=0)
X_mean = np.nanmean(X_test_all.reshape(-1, 13), axis=0)
X_std = np.nanstd(X_test_all.reshape(-1, 13), axis=0)
Y_mean = np.nanmean(y_test_all.reshape(-1, 1), axis=0)
Y_std = np.nanstd(y_test_all.reshape(-1, 1), axis=0)
print(f"X_mean: {X_mean}")
print(f"X_std: {X_std}")
print(f"y_mean: {Y_mean}")
print(f"y_std: {Y_std}")


# def batch_normalize_xy(X, Y):
#     sample_mean = tf.constant(
#         [
#             [
#                 [
#                     X_mean.tolist()
#                 ]
#             ]
#         ]
#     )
#     sample_std = tf.constant(
#         [
#             [
#                 [
#                     X_std.tolist()
#                 ]
#             ]
#         ]
#     )
#     X = (X - sample_mean) / sample_std
#     X = tf.where(tf.math.is_nan(X), tf.zeros_like(X), X)
#
#     y_mean = tf.constant(
#         [
#             Y_mean.tolist()
#         ]
#     )
#     y_std = tf.constant(
#         [
#             Y_std.tolist()
#         ]
#     )
#     Y = (Y - y_mean) / y_std
#     # indices = tf.constant(list(range(0,7)) + list(range(11,18)))
#     # Y = tf.gather(Y, indices)
#     return X, Y
print(1)

#%% train

X_mean = [7.6983102e-02, 2.4502775e-02, 1.8313158e-02, 7.3241010e-02,
          6.7899890e-02, 3.6598649e-02, 1.0807273e-02, 7.3024750e-02,
          1.8360019e-02, 4.3025210e-02, 3.2268964e+02,
          -2.3360593e+00, 4.6721187e+00
          ]
X_std = [1.3346817e-01, 4.1094091e-02, 2.5018973e-02, 1.3758929e-01, 9.2563801e-02,
         4.8549935e-02, 1.9571094e-02, 1.1792023e-01, 2.7928688e-02, 7.8132138e-02,
         5.5333026e+02,
         4.3230166e+00, 1.2227338e+01
         ]
Y_mean = [15.379028]
Y_std = [10.555689]


def batch_normalize_xy(X, Y):
    sample_mean = tf.constant(
        [
            [
                [
                    X_mean
                ]
            ]
        ]
    )
    sample_std = tf.constant(
        [
            [
                [
                    X_std
                ]
            ]
        ]
    )
    X = (X - sample_mean) / sample_std
    X = tf.where(tf.math.is_nan(X), tf.zeros_like(X), X)
    X = X[:,:,:,:]

    y_mean = tf.constant(
        [
            Y_mean
        ]
    )
    y_std = tf.constant(
        [
            Y_std
        ]
    )
    Y = (Y - y_mean) / y_std
    # indices = tf.constant(list(range(0,7)) + list(range(11,18)))
    # Y = tf.gather(Y, indices)
    return X, Y


path_tfrecord = f"output/tfrecords_n5/gedi006_training_train_*.tfrecord"
ds_train = load_tf(
    path_tfrecord,
    x_features="xvar",
    y_feature="yvar",
    x_width=(width, width, nbandsxy),
    y_width=(1, ),
    compression="",
    n_jobs=AUTOTUNE,
)
# list_n = Parallel(n_jobs=-1, prefer="threads")(
#     delayed(int)(1) for _ in tqdm(ds_train))
# train_n = sum(list_n)
train_n = 3791570
print(f'Train N = {train_n}')


ds1 = (
    ds_train.repeat()
        .shuffle(300000)
        .batch(BATCH_SIZE, )
        .map(batch_normalize_xy, num_parallel_calls=AUTOTUNE)
        .prefetch(AUTOTUNE)
)
ds_test = (
    ds_test1.repeat()
        .batch(BATCH_SIZE, )
        .map(batch_normalize_xy, num_parallel_calls=AUTOTUNE)
        .prefetch(AUTOTUNE)
)

fname = f"output/training_densenet_l1_model"
dn_structure = (12, 18, 24)
epochs = 100


# tf.debugging.set_log_device_placement(True)
# strategy = tf.distribute.MirroredStrategy()
# print("Number of devices: {}".format(strategy.num_replicas_in_sync))
#
# with strategy.scope():
if os.path.exists(fname):
    m = tf.keras.models.load_model(fname)
    print('Pretrained model loaded...')
else:
    m = densenet_model(dn_structure, width, nbandsxy, 1)
    m.compile(
        optimizer=tf.keras.optimizers.Adam(0.001),
        # loss=tf.keras.losses.get("MeanSquaredError"),
        loss=tf.keras.losses.get("MeanAbsoluteError"),
        metrics=[tf.keras.metrics.get(metric) for metric in ["RootMeanSquaredError"]],
    )
    print('Building new model...')

earlystop_callback = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', min_delta=0.01, verbose=1,
    patience=3, restore_best_weights=True)
tqdm_callback = tfa.callbacks.TQDMProgressBar()

history = m.fit(
    x=ds1,
    epochs=epochs,
    callbacks=[
        earlystop_callback,
        # tqdm_callback,
    ],
    # steps_per_epoch=int((total_n*9//10+train_n1) / BATCH_SIZE),
    steps_per_epoch=int(train_n / BATCH_SIZE),
    validation_data=ds_test,
    validation_steps=int(test_n / BATCH_SIZE),
    verbose=0,
)
m.save(fname)

plt.figure(figsize=(6, 4))
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(loc="upper right")
plt.savefig(f"{fname}_history.png", dpi=300, bbox_inches='tight')
plt.close()

X_list = []
y_list = []
for X, Y in ds_test.take(int(test_n / BATCH_SIZE)):
    X_list.append(X.numpy())
    y_list.append(Y.numpy())
X_test = np.concatenate(X_list)
y_test = np.concatenate(y_list)
idx_test = np.random.choice(X_test.shape[0], size=8000, replace=False)
X_test = X_test[idx_test, :]
y_test = y_test[idx_test, :]
y_test = y_test * np.array(Y_std)[None, :] + np.array(Y_mean)[None, :]
predictions = m.predict(X_test, verbose=1) * np.array(Y_std)[None, :] + np.array(Y_mean)[None, :]

Parallel(n_jobs=-1)(
    delayed(density_scatter_plot)(
        y_test[:, i_test][~np.isnan(y_test[:, i_test])],
        predictions[:, i_test][~np.isnan(y_test[:, i_test])],
        file_name=f"{fname}_xyscatter.png",
    ) for i_test in tqdm(range(y_test.shape[1]))
)
Parallel(n_jobs=-1)(
    delayed(residual_box_plot)(
        y_test[:, i_test][~np.isnan(y_test[:, i_test])],
        predictions[:, i_test][~np.isnan(y_test[:, i_test])],
        outname=f"{fname}_residual.png",
        floating=True,
    ) for i_test in tqdm(range(y_test.shape[1]))
)
Parallel(n_jobs=-1)(
    delayed(residual2_box_plot)(
        y_test[:, i_test][~np.isnan(y_test[:, i_test])],
        predictions[:, i_test][~np.isnan(y_test[:, i_test])],
        outname=f"{fname}_residual2.png",
        floating=True,
    ) for i_test in tqdm(range(y_test.shape[1]))
)


print(time.time() - start)




#%% CNN predictions -------------------------------------------------------------------------------------------------
chunk_size = 500
# path_tif = f"x_layers/xlyrs_50m_2019_v4_alosnewprobaxlc8.vrt"
path_tif = 'layers_2019/xlyrs_50m_2019_v3a.vrt'
out_folder = "output"

# config = tf.compat.v1.ConfigProto()
# config.gpu_options.allow_growth = True
# session = tf.compat.v1.Session(config=config)

# strategy = tf.distribute.MirroredStrategy()
# print("Number of devices: {}".format(strategy.num_replicas_in_sync))
# with strategy.scope():
cnn_model = tf.keras.models.load_model(fname)

mask_band = 5
os.makedirs(f"{out_folder}/tiles", exist_ok=True)
out_prefix = f"{out_folder}/tiles/gedi006_2019_prediction_rhs"

da_mask = rioxarray.open_rasterio(path_tif, lock=False)
ij_lst = [(i, j) for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))
          for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))]
random.shuffle(ij_lst)
print(ij_lst)

Parallel(n_jobs=-1, )(
# Parallel(n_jobs=-1, prefer="threads")(
    delayed(data_cnn_prediction)(
        ij,
        chunk_size,
        path_tif,
        cnn_model,
        bands=list(range(11)),
        mask_band=mask_band,
        nbands_out=1,
        patchsize=(width, width),
        strides=(5, 5),
        out_name=out_prefix
    ) for ij in tqdm(ij_lst))
print(time.time() - start)

out_file = f"{out_folder}/gedi006_2019_prediction_rhs_mosaic.vrt"
flist = f'{out_prefix}*.tif'
in_file = glob.glob(flist)
build_vrt_mosaic(in_file, out_file)

cog_file = f"{out_folder}/gedi006_2019_prediction_rhsx10_mosaic.tif"
cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
       f"-co PREDICTOR=2 -co NUM_THREADS=ALL_CPUS -ot Int16 -a_srs EPSG:4326"
       # f"-co PREDICTOR=3 -co NUM_THREADS=16 -ot Float32 -a_nodata 'nan'"
os.system(cmmd)

#
# da0 = rioxarray.open_rasterio(cog_file)
# df = pd.read_csv("mch_250m_training_v0v1_gabon.csv", index_col=0)
# x_pts = xr.DataArray(df.longitude.values, dims='sample')
# y_pts = xr.DataArray(df.latitude.values, dims='sample')
# X = da0.sel(y=y_pts, x=x_pts, method="nearest").values.transpose()[:, [3,4,5,6,7,8, 12,13,14,15,16,17]]
# y = df[['MCH']].values
# print(X.shape)
# xgb = data_train_rfe(X, y, outname=f"{out_folder}/gedi006_2019_predicted_mch_rfe2")
# # xgb = data_train_lgbbc(X, y, outname=f"{out_folder}/gedi006_2019_predicted_mch_lgbbc")
# r2, rmse = density_scatter_plot(
#     y.ravel(),
#     xgb[0].best_models[0].predict(X).ravel(),
#     file_name=f"{out_folder}/gedi006_2019_predicted_mch_rfe2_test_xyscatter.png",
# )

# cmmd = f"aws s3 sync {out_folder} " \
#        f"s3://access-jpl-xu-sagemaker-01/gedi_data/{out_folder}"
# os.system(cmmd)
