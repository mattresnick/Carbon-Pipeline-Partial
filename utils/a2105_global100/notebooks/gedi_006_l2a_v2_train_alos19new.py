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
import scipy.ndimage as ndimage
import tensorflow as tf
from sklearn.neighbors import NearestNeighbors
import tensorflow_addons as tfa
import urllib3
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.append('/data2/a2105_global100')
from a2105_global100.ml_functions import load_tf, densenet_model, data_cnn_prediction, \
    density_scatter_plot, residual_box_plot, residual2_box_plot, data_train_rfe, data_train_lgbbc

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


def batch_normalize_xy(X, Y):
    sample_mean = tf.constant(
        [
            [
                [
                    [4.6418205e-02, 1.6195051e-01, 8.7572202e-02,
                    1.3404459e-01, 4.0531594e-02, 5.4019067e+02,
                    1.5364012e-01, 1.6194092e-01,
                    1.45527076, 16.01359283]
                ]
            ]
        ]
    )
    sample_std = tf.constant(
        [
            [
                [
                    [3.5437502e-02, 1.0083786e-01, 6.3853748e-02,
                    9.6319959e-02, 2.8609153e-02, 3.7470444e+02,
                    8.2259081e-02, 6.7309268e-02,
                    21.18914223, 20.99400297]
                ]
            ]
        ]
    )
    X = (X - sample_mean) / sample_std
    X = tf.where(tf.math.is_nan(X), tf.zeros_like(X), X)

    y_mean = tf.constant(
        [[-3.7502663, -2.8419511, -1.9941893, -0.6060275, 1.1372564,
         3.4473672, 5.8165894, 7.119002, 8.298687, -2.789621,
         -1.868304, -0.93967277, 0.7211947, 3.2461333, 6.6754756,
         9.746811, 11.267772, 12.591354]]
    )
    y_std = tf.constant(
        [[0.6847215, 0.63653964, 0.7230444, 1.0795751, 1.8733281,
         3.0328674, 3.8487597, 4.1322875, 4.310326, 1.0997738,
         1.6690935, 2.226132, 3.1012874, 4.4880276, 6.0979066,
         7.0015607, 7.298829, 7.4801908]]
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
os.chdir("/data2")   # input folder

cmmd = f"aws configure set default.s3.max_concurrent_requests 64"
os.system(cmmd)

bands = [7, 8, 10, 0, 1, 6, 4, 5]  # l8 red/nir/swir2; hh/hv; srtm; pv nir/swir
# bands = [7, 8, 10, 4, 5, 6, 2, 3]
nbands2 = 10

pix_size = 0.000449157642
offsets = 0.00005 + pix_size * np.array([7.5])
width = np.array([15])
dn_structure = [
    (12, 18, 24),
]
epochs = [100, ]
res = [250, ]
response_col = ['rh2_mean', 'rh5_mean', 'rh10_mean', 'rh25_mean', 'rh50_mean', 'rh75_mean',
                'rh90_mean', 'rh95_mean', 'rh98_mean',
                'rh2_max', 'rh5_max', 'rh10_max', 'rh25_max', 'rh50_max', 'rh75_max',
                'rh90_max', 'rh95_max', 'rh98_max']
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

k = 0

# n_lst = [5, 7, 9, 11, 13, 15, 17, 19]
# n_lst = [3, 5, 7, 9, 11, 13, 15, 17]
n_lst = [5, ]
for n_i in n_lst:
    if (n_i>4) and (n_i<8):
        # train_dir = f'output/tfrecords/africa_power_alos19new_n{n_i}/test'
        train_dir = f'output/tfrecords/africa_power_alos19new_n{n_i}'
        test_dir = f'output/tfrecords/africa_power_alos19new_n{n_i}/test'
    else:
        train_dir = f'output/tfrecords/africa_power_alos19new_n{n_i}'

    # out_folder = f'output/cnn50m_africa_power_alos19new_n{n_i}_gabon'
    out_folder = f'output/cnn50m_africa_power_alos19new_n{n_i}'
    os.makedirs(out_folder, exist_ok=True)
    out_prefix = f'{out_folder}/gedi006_2019_{res[k]}m_width{width[k]}'
    fname = f"{out_prefix}_trained_l1_model"

    # pretrain ---------------------------------------------------------------------------------------------------------
    # path_tfrecord = f"{train_dir}/gedi005_training_*.tfrecord"
    # ds_train = load_tf(
    # # dst = load_tf(
    #     path_tfrecord,
    #     x_features="xvar",
    #     y_feature="yvar",
    #     x_width=(width[0], width[0], nbands2),
    #     y_width=(len(response_col),),
    #     compression="",
    #     n_jobs=AUTOTUNE,
    # )
    # # list_n = Parallel(n_jobs=-1, prefer="threads")(
    # #     delayed(int)(1) for _ in tqdm(ds_train))
    # # train_n = sum(list_n)
    # train_n = 30775803
    # print(f'Train N = {train_n}')
    #
    # path_tfrecord = f"{test_dir}/gedi005_training_*.tfrecord"
    # ds_test1 = load_tf(
    #     path_tfrecord,
    #     x_features="xvar",
    #     y_feature="yvar",
    #     x_width=(width[0], width[0], nbands2),
    #     y_width=(len(response_col),),
    #     compression="",
    #     n_jobs=AUTOTUNE,
    # )
    # # list_n = Parallel(n_jobs=-1, prefer="threads")(
    # #     delayed(int)(1) for _ in tqdm(ds_test1))
    # # test_n = sum(list_n)
    # test_n = 1095045
    # print(f'Test N = {test_n}')
    #
    # # test0_n = total_n // 10
    # # ds_test0 = dst.take(test0_n)
    # # ds_train0 = dst.skip(test0_n)
    # #
    # # X_list = []
    # # y_list = []
    # # geo_lst = []
    # # for X, Y in ds_test0:
    # #     X_list.append(X.numpy())
    # #     y_list.append(Y.numpy())
    # #     loc_y = X[width[k]//2, width[k]//2, -2]
    # #     loc_x = X[width[k]//2, width[k]//2, -1]
    # #     geo_lst.append(np.array([loc_y, loc_x]))
    # # X_test_all = np.stack(X_list, axis=0)
    # # y_test_all = np.stack(y_list, axis=0)
    # # geo_all = np.stack(geo_lst, axis=0)
    # #
    # # test_size = 5000
    # # idx2 = np.random.randint(test0_n, size=test_size)
    # # geo_test = geo_all[idx2, :]
    # # neigh = NearestNeighbors(n_neighbors=300, n_jobs=-1)
    # # neigh.fit(geo_all)
    # # dist, idx = neigh.kneighbors(geo_test)
    # # dist_flat = dist.ravel()
    # # idx_flat = idx.ravel()
    # # idx_select = idx_flat[dist_flat < 0.05]
    # # idx_uniq = np.unique(idx_select)
    # #
    # # X_test = X_test_all[idx2, :, :, :]
    # # y_test = y_test_all[idx2, :]
    # # test_n = y_test.shape[0]
    # # print("test_n = {}".format(test_n))
    # #
    # # X1b = np.delete(X_test_all, idx_uniq, axis=0)
    # # y1b = np.delete(y_test_all, idx_uniq, axis=0)
    # # train_n1 = y1b.shape[0]
    # # print(f"train_n1 = {train_n1}")
    # #
    # # ds_train1 = tf.data.Dataset.from_tensor_slices((X1b, y1b))
    # # ds_test1 = tf.data.Dataset.from_tensor_slices((X_test, y_test))
    # #
    # # ds_train = ds_train0.concatenate(ds_train1)
    #
    # ds1 = (
    #     ds_train.repeat()
    #         .shuffle(300000)
    #         .batch(BATCH_SIZE, )
    #         .map(batch_normalize_xy, num_parallel_calls=AUTOTUNE)
    #         .prefetch(AUTOTUNE)
    # )
    # ds_test = (
    #     ds_test1.repeat()
    #         .batch(BATCH_SIZE, )
    #         .map(batch_normalize_xy, num_parallel_calls=AUTOTUNE)
    #         .prefetch(AUTOTUNE)
    # )


    # CNN model training -----------------------------------------------------------------------------------------------
    print('training start')

    # # tf.debugging.set_log_device_placement(True)
    # strategy = tf.distribute.MirroredStrategy()
    # print("Number of devices: {}".format(strategy.num_replicas_in_sync))
    #
    # with strategy.scope():
    #     if os.path.exists(fname):
    #         m = tf.keras.models.load_model(fname)
    #         print('Pretrained model loaded...')
    #     else:
    #         m = densenet_model(dn_structure[k], width[k], nbands2, len(response_col))
    #         m.compile(
    #             optimizer=tf.keras.optimizers.Adam(0.001),
    #             # loss=tf.keras.losses.get("MeanSquaredError"),
    #             loss=tf.keras.losses.get("MeanAbsoluteError"),
    #             metrics=[tf.keras.metrics.get(metric) for metric in ["RootMeanSquaredError"]],
    #         )
    #         print('Building new model...')
    #
    # earlystop_callback = tf.keras.callbacks.EarlyStopping(
    #     monitor='val_loss', min_delta=0.01, verbose=0,
    #     patience=2, restore_best_weights=True)
    # tqdm_callback = tfa.callbacks.TQDMProgressBar()
    #
    # history = m.fit(
    #     x=ds1,
    #     epochs=epochs[k],
    #     callbacks=[
    #         earlystop_callback,
    #         tqdm_callback,
    #     ],
    #     # steps_per_epoch=int((total_n*9//10+train_n1) / BATCH_SIZE),
    #     steps_per_epoch=int(train_n / BATCH_SIZE),
    #     validation_data=ds_test,
    #     validation_steps=int(test_n / BATCH_SIZE),
    #     verbose=0,
    # )
    # m.save(fname)
    #
    # plt.figure(figsize=(6, 4))
    # plt.plot(history.history["loss"], label="Training")
    # plt.plot(history.history["val_loss"], label="Validation")
    # plt.xlabel("Epoch")
    # plt.ylabel("Loss")
    # plt.legend(loc="upper right")
    # plt.savefig(f"{out_prefix}_history.png", dpi=300, bbox_inches='tight')
    # plt.close()
    #
    # X_list = []
    # y_list = []
    # for X, Y in ds_test.take(int(test_n / BATCH_SIZE)):
    #     X_list.append(X.numpy())
    #     y_list.append(Y.numpy())
    # X_test = np.concatenate(X_list)
    # y_test = np.concatenate(y_list)
    # idx_test = np.random.choice(X_test.shape[0], size=8000, replace=False)
    # X_test = X_test[idx_test, :]
    # y_test = y_test[idx_test, :]
    # y_test = y_test * y_std[None, :] + y_mean[None, :]
    # predictions = m.predict(X_test, verbose=1) * y_std[None, :] + y_mean[None, :]
    #
    # Parallel(n_jobs=-1)(
    #     delayed(density_scatter_plot)(
    #         y_test[:, i_test][~np.isnan(y_test[:, i_test])],
    #         predictions[:, i_test][~np.isnan(y_test[:, i_test])],
    #         file_name=f"{out_prefix}_{response_col[i_test]}_xyscatter.png",
    #     ) for i_test in tqdm(range(y_test.shape[1]))
    # )
    # Parallel(n_jobs=-1)(
    #     delayed(residual_box_plot)(
    #         y_test[:, i_test][~np.isnan(y_test[:, i_test])],
    #         predictions[:, i_test][~np.isnan(y_test[:, i_test])],
    #         outname=f"{out_prefix}_{response_col[i_test]}_residual.png",
    #         floating=True,
    #     ) for i_test in tqdm(range(y_test.shape[1]))
    # )
    # Parallel(n_jobs=-1)(
    #     delayed(residual2_box_plot)(
    #         y_test[:, i_test][~np.isnan(y_test[:, i_test])],
    #         predictions[:, i_test][~np.isnan(y_test[:, i_test])],
    #         outname=f"{out_prefix}_{response_col[i_test]}_residual2.png",
    #         floating=True,
    #     ) for i_test in tqdm(range(y_test.shape[1]))
    # )
    print(time.time() - start)


    # CNN predictions -------------------------------------------------------------------------------------------------
    chunk_size = 1000
    # path_tif = f"x_layers/xlyrs_50m_2019_v4new_gabon_sub.tif"
    path_tif = f"x_layers/xlyrs_50m_2019_v4_alosnewprobaxlc8.vrt"

    # config = tf.compat.v1.ConfigProto()
    # config.gpu_options.allow_growth = True
    # session = tf.compat.v1.Session(config=config)

    strategy = tf.distribute.MirroredStrategy()
    print("Number of devices: {}".format(strategy.num_replicas_in_sync))
    with strategy.scope():
        cnn_model = tf.keras.models.load_model(fname)

    mask_band = 5
    os.makedirs(f"{out_folder}/tiles", exist_ok=True)
    out_prefix = f"{out_folder}/tiles/gedi006_2019_prediction_rhs"

    da_mask = rioxarray.open_rasterio(path_tif, lock=False)
    ij_lst = [(i, j) for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))
              for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))]
    random.shuffle(ij_lst)
    print(ij_lst)

    # Parallel(n_jobs=-1, )(
    Parallel(n_jobs=24, prefer="threads")(
        delayed(data_cnn_prediction)(
            ij,
            chunk_size,
            path_tif,
            cnn_model,
            bands=bands,
            mask_band=mask_band,
            nbands_out=18,
            patchsize=(width[0], width[0]),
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

    cmmd = f"aws s3 sync {out_folder} " \
           f"s3://access-jpl-xu-sagemaker-01/gedi_data/{out_folder}"
    os.system(cmmd)
