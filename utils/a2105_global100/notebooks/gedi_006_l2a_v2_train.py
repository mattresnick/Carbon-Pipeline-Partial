import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndimage
import tensorflow as tf
import tensorflow_addons as tfa
import urllib3
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.append('/data2/a2105_global100')
from a2105_global100.ml_functions import load_tf, densenet_model, density_scatter_plot, residual_box_plot

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE
BATCH_SIZE = 1024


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


start = time.time()
os.chdir("/data2")

# bands = [7, 8, 10, 0, 1, 6, 4, 5]  # l8 red/nir/swir2; hh/hv; srtm; pv nir/swir
bands = [7, 8, 10, 4, 5, 6, 2, 3]
nbands2 = 10

pix_size = 0.000449157642
offsets = 0.00005 + pix_size * np.array([7.5])
width = np.array([15])
dn_structure = [
    # (8, 12, 16),
    (12, 18, 24),
]
epochs = [1200, ]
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

# gedi_files = glob.glob("output/tfrecords/africa/gedi005_training_i*.tfrecord")
# n = len(gedi_files)
# rand_n = np.arange(n)
# np.random.shuffle(rand_n)
# train_n = rand_n[:n * 9 // 10]
# test_n = rand_n[n * 9 // 10:]
# for i in test_n:
#     fname = gedi_files[i]
#     print(fname)
#     os.rename(fname, f"output/tfrecords/africa/test/{os.path.basename(fname)}")

k = 0
# train_dir = 'output/tfrecords/africa'
# test_dir = 'output/tfrecords/africa/test'
train_dir = 'output/tfrecords/africa_power_alos17'
test_dir = 'output/tfrecords/africa_power_alos17/test'
out_prefix = f'output/cnn50m_africa_power_alos17_gpu/gedi006_2019_{res[k]}m_width{width[k]}'
# out_prefix = f'output/tensorflow-single-gpu-2021-06-23-23-33-22/gedi006_2019_{res[k]}m_width{width[k]}'

path_test = f"{test_dir}/gedi005_training_*.tfrecord"
dst = load_tf(
    path_test,
    x_features="xvar",
    y_feature="yvar",
    x_width=(width[0], width[0], nbands2),
    y_width=(len(response_col),),
    compression="ZLIB",
    n_jobs=AUTOTUNE,
)
# list_n = Parallel(n_jobs=-1, prefer="threads")(
#     delayed(int)(1) for _ in tqdm(dst))
# test_n = sum(list_n)
# test_n = 0
# for element in dst:
#     test_n += 1
test_n = 135787
print("records_n = {}".format(test_n))
ds_test = (
    dst.repeat()
        .batch(BATCH_SIZE, )
        .map(batch_normalize_xy, num_parallel_calls=AUTOTUNE)
        .prefetch(AUTOTUNE)
)

path_training = f"{train_dir}/gedi005_training_*.tfrecord"
ds1 = load_tf(
    path_training,
    x_features="xvar",
    y_feature="yvar",
    x_width=(width[k], width[k], nbands2),
    y_width=(len(response_col),),
    compression="ZLIB",
    n_jobs=AUTOTUNE,
)
# list_n = Parallel(n_jobs=-1, prefer="threads")(
#     delayed(int)(1) for _ in tqdm(ds1))
# train_n = sum(list_n)
# train_n = 0
# for element in ds1:
#     train_n += 1
train_n = 33138708
print("records_n = {}".format(train_n))
ds1 = (
    ds1.repeat()
        .shuffle(300000)
        .batch(BATCH_SIZE, )
        .map(batch_normalize_xy, num_parallel_calls=AUTOTUNE)
        # .map(augment, num_parallel_calls=AUTOTUNE)
        .prefetch(AUTOTUNE)
)

# CNN model
print('training start')
# device_type = 'GPU'
# devices = tf.config.experimental.list_physical_devices(device_type)
# devices_names = [d.name.split('e:')[1] for d in devices]
# print(devices_names)
# strategy = tf.distribute.MirroredStrategy(devices=devices_names)

# tf.debugging.set_log_device_placement(True)
strategy = tf.distribute.MirroredStrategy()
print("Number of devices: {}".format(strategy.num_replicas_in_sync))

with strategy.scope():
    # fname = "output/cnn50m_africa_power_alos17_gpu/gedi006_2019_250m_width15_trained_l1_model"
    fname = "output/cnn50m_africa_power_alos17_gpu/gedi006_2019_250m_width15_trained_l1_model_4km"
    if os.path.exists(fname):
        m = tf.keras.models.load_model(fname)
        print('Pretrained model loaded...')
    else:
        m = densenet_model(dn_structure[k], width[k], nbands2, 18)
        m.compile(
            optimizer=tf.keras.optimizers.Adam(0.001),
            # loss=tf.keras.losses.get("MeanSquaredError"),
            loss=tf.keras.losses.get("MeanAbsoluteError"),
            metrics=[tf.keras.metrics.get(metric) for metric in ["RootMeanSquaredError"]],
        )
        print('Building new model...')

earlystop_callback = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', min_delta=0.01, verbose=0,
    patience=80, restore_best_weights=True)
tqdm_callback = tfa.callbacks.TQDMProgressBar()
ckpt_callback = tf.keras.callbacks.ModelCheckpoint(
    filepath="output/cnn50m_africa_power_alos17_gpu/gedi006_l1_model_ckpt_{epoch}",
    save_best_only=True,
    monitor="val_loss",
)

history = m.fit(
    x=ds1,
    epochs=epochs[k], callbacks=[
        earlystop_callback,
        tqdm_callback,
        ckpt_callback,
    ],
    steps_per_epoch=int(train_n / BATCH_SIZE) // 100,
    validation_data=ds_test,
    validation_steps=int(test_n / BATCH_SIZE),
    verbose=0,
)
# history = m.fit(
#     x=ds1.take(10),
#     epochs=epochs[k], callbacks=[earlystop_callback],
#     steps_per_epoch=int(train_n / batch_size),
#     # steps_per_epoch=50,
#     validation_data=ds_test,
#     validation_steps=int(test_n / batch_size),
# )

plt.figure(figsize=(6, 4))
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(loc="upper right")
plt.savefig(f"{out_prefix}_history_3rd.png", dpi=300, bbox_inches='tight')
plt.close()
m.save(
    f"{out_prefix}_trained_l1_model_3rd",
)

m = tf.keras.models.load_model(
    f"{out_prefix}_trained_l1_model_3rd"
)
# m = tf.keras.models.load_model(f"output/tensorflow-single-gpu-2021-06-23-23-33-22/model")
print(m.summary())
X_list = []
y_list = []
for X, Y in ds_test.take(int(test_n / BATCH_SIZE)):
    X_list.append(X.numpy())
    y_list.append(Y.numpy())
X_test = np.concatenate(X_list)
y_test = np.concatenate(y_list)
y_test = y_test * y_std[None, :] + y_mean[None, :]
predictions = m.predict(X_test, verbose=1) * y_std[None, :] + y_mean[None, :]

Parallel(n_jobs=-1)(
    delayed(density_scatter_plot)(
        y_test[:, i_test][~np.isnan(y_test[:, i_test])],
        predictions[:, i_test][~np.isnan(y_test[:, i_test])],
        file_name=f"{out_prefix}_{response_col[i_test]}_xyscatter_3rd.png",
    ) for i_test in tqdm(range(y_test.shape[1]))
)

Parallel(n_jobs=-1)(
    delayed(residual_box_plot)(
        y_test[:, i_test][~np.isnan(y_test[:, i_test])],
        predictions[:, i_test][~np.isnan(y_test[:, i_test])],
        outname=f"{out_prefix}_{response_col[i_test]}_residual_3rd.png",
    ) for i_test in tqdm(range(y_test.shape[1]))
)

    # for i_test in range(y_test.shape[1]):
    #     r2, rmse = density_scatter_plot(
    #         y_test[:, i_test][~np.isnan(y_test[:, i_test])],
    #         predictions[:, i_test][~np.isnan(y_test[:, i_test])],
    #         file_name=f"output/cnn50m_africa_alos17/gedi006_2019_{res[k]}m_width{width[k]}_{response_col[i_test]}_xyscatter.png",
    #     )
    #     residual_box_plot(
    #         y_test[:, i_test][~np.isnan(y_test[:, i_test])],
    #         predictions[:, i_test][~np.isnan(y_test[:, i_test])],
    #         outname=f"output/cnn50m_africa_alos17/gedi006_2019_{res[k]}m_width{width[k]}_{response_col[i_test]}_residualbar.png",
    #     )

print(time.time() - start)
