import os
import subprocess
import sys
import time
import glob

import numpy as np
import rioxarray
import scipy.ndimage as ndimage
import tensorflow as tf
import urllib3
from joblib import Parallel, delayed
from tqdm import tqdm
import random

sys.path.append('/data2/a2105_global100')
from a2105_global100.ml_functions import data_cnn_prediction

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE


def build_vrt_mosaic(in_file, out_file):
    in_fname = 'merge_list.txt'
    with open(in_fname, 'w') as f:
        f.writelines("%s\n" % i for i in in_file)
    command = f'gdalbuildvrt -overwrite -input_file_list {in_fname} {out_file}'
    print(command)
    output = os.system(command)
    print(output)


def random_rotate_image(image):
    image = ndimage.rotate(image, np.random.uniform(-90, 90), reshape=False)
    return image


def augment(image, label):
    # print(image.shape)
    image = tf.image.random_brightness(image, max_delta=0.5)
    image = tf.image.random_contrast(image, 0.5, 1.5)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_flip_left_right(image)
    image = tf.image.resize_with_crop_or_pad(image, 20, 20)
    im_shape = image.shape
    [image, ] = tf.py_function(random_rotate_image, [image], [tf.float32])
    image.set_shape(im_shape)
    image = tf.image.random_crop(image, size=[15, 15, 10])
    return image, label


start = time.time()
os.chdir("/data2")
# os.chdir("/data6")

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
epochs = [36, ]
res = [250, ]
batch_size = 128
response_col = ['rh2_mean', 'rh5_mean', 'rh10_mean', 'rh25_mean', 'rh50_mean', 'rh75_mean',
                'rh90_mean', 'rh95_mean', 'rh98_mean',
                'rh2_max', 'rh5_max', 'rh10_max', 'rh25_max', 'rh50_max', 'rh75_max',
                'rh90_max', 'rh95_max', 'rh98_max']

chunk_size = 300
# path_tif = "x_layers/All_X_Layers.vrt"
# path_tif = "x_layers/subset_2019.tif"
# path_tif = f"x_layers/xlyrs_50m_2019_v3a_probahhhvlc8.tif"
path_tif = f"x_layers/xlyrs_50m_2019_v3a_probaxlc8_c2africa.tif"
# path_tif = f"/data4/africa_250m/input_layers/2019_v4/xlyrs_50m_2019_v3a_probahhhvlc8.tif"

# tf.debugging.set_log_device_placement(True)
strategy = tf.distribute.MirroredStrategy()
print("Number of devices: {}".format(strategy.num_replicas_in_sync))
with strategy.scope():
    cnn_model = tf.keras.models.load_model(f"output/cnn50m_africa_power_alos17_gpu/gedi006_2019_250m_width15_trained_l1_model_3rd")
    # cnn_model = tf.keras.models.load_model(f"/data2/output/tensorflow-cafrica-2021-07-04-18-27-01/model")

mask_band = 5
# out_prefix = "output/tensorflow-cafrica-2021-07-04-18-27-01/tiles/gedi007_2019_250m_width15_prediction_rhs"
out_prefix = "output/cnn50m_africa_power_alos17_gpu/tiles/gedi007_2019_250m_width15_prediction_rhs"

da_mask = rioxarray.open_rasterio(path_tif, lock=False)
ij_lst = [(i, j) for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))
          for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))]
random.shuffle(ij_lst)
# ij_lst = [(1, 30), (8, 114)]
print(ij_lst)

# Parallel(n_jobs=-1, )(
Parallel(n_jobs=-1, prefer="threads")(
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


os.chdir('output/cnn50m_africa_power_alos17_gpu')
# os.chdir('output/tensorflow-cafrica-2021-07-04-18-27-01')
out_file = f"gedi007_2019_250m_width15_prediction_rhs_mosaic.vrt"
flist = 'tiles/gedi007_2019_250m_width15_prediction_rhs*.tif'
in_file = glob.glob(flist)
build_vrt_mosaic(in_file, out_file)

cog_file = f"gedi007_2019_250m_width15_prediction_rhs_mosaic.tif"
cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
       f"-co PREDICTOR=3 -co NUM_THREADS=16 -ot Float32"
os.system(cmmd)

cmmd = f"aws configure set default.s3.max_concurrent_requests 64"
os.system(cmmd)
cmmd = f"aws s3 cp /data2/output/cnn50m_africa_power_alos17_gpu/gedi007_2019_250m_width15_prediction_rhs_mosaic.tif " \
       f"s3://access-jpl-xu-sagemaker-01/gedi_data/output/cnn50m_africa_power_alos17_gpu/gedi007_africa_2019_250m_width15_prediction_rhs_mosaic.tif"
# cmmd = f"aws s3 cp /data2/output/tensorflow-cafrica-2021-07-04-18-27-01/gedi007_2019_250m_width15_prediction_rhs_mosaic.tif " \
#        f"s3://access-jpl-xu-sagemaker-01/gedi_data/output/tensorflow-cafrica-2021-07-04-18-27-01/gedi007_africa_2019_250m_width15_prediction_rhs_mosaic.tif"
os.system(cmmd)
