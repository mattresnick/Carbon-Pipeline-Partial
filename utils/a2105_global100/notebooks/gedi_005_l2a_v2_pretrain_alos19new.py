import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import urllib3
from joblib import Parallel, delayed
from tqdm import tqdm
import matplotlib.pyplot as plt

sys.path.append('/data4/a2105_global100')
from a2105_global100.ml_functions import regression_tfrecord_from_df

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def filtered_training_npts(gedi_path_i, path_tif, path_tfrecord_prefix, bands, offsets, width, n=7):
    """
    Data filtering used in training.
    :param gedi_path_i:
    :param path_tif:
    :param path_tfrecord_prefix:
    :param bands:
    :param offsets:
    :param width:
    :param n:
    :return:
    """
    s = os.path.splitext(gedi_path_i)[0].split('_')
    suffix = f"{s[-2]}_{s[-1]}"
    df = pd.read_parquet(gedi_path_i)
    if n<=6:
        df2 = df[df.shot_count >= n]
        df2 = df2[
            (df2.rh25_mean > 8.44) |
            ((df2.rh25_mean > 0) & (df2.energy_total_mean>10000)) |
            ((df2.rh25_mean <= 0) & (df2.energy_total_mean > 5000))
            ]
    elif n>6:
        df2 = df[df.shot_count >= n]
        df2 = df2[
            (df2.rh2_mean > -3.11) & (df2.energy_total_mean > 4049) |
            (df2.rh2_mean <= -3.11) & (df2.energy_total_mean > 4858)
            ]
    else:
        print(f"n=={n} is not considered.")
        return
    df2 = df2[df2.landsat_vcf_mean >= 5]
    if df2.shape[0] > 0:
        regression_tfrecord_from_df(
            df2,
            path_tif,
            f"{path_tfrecord_prefix}_{suffix}.tfrecord",
            bands=bands,
            x_cols="xvar",
            y_cols="yvar",
            response=['rh2_mean', 'rh5_mean', 'rh10_mean', 'rh25_mean', 'rh50_mean', 'rh75_mean',
                      'rh90_mean', 'rh95_mean', 'rh98_mean',
                      'rh2_max', 'rh5_max', 'rh10_max', 'rh25_max', 'rh50_max', 'rh75_max',
                      'rh90_max', 'rh95_max', 'rh98_max'],
            loc=("y", "x"),
            offset=(-offsets, offsets),
            blocksize=(width, width)
        )


cmmd = f"aws configure set default.s3.max_concurrent_requests 66"
os.system(cmmd)


start = time.time()
os.chdir("/data4")

pix_size = 0.000449157642  # ~50m original resolution
offsets = 0.00005 + pix_size * np.array([7.5])
width = np.array([15])
res = [250]
dn_structure = [
    (12, 18, 24),
]
bands = [7, 8, 10, 0, 1, 6, 4, 5]  # l8 red/nir/swir2; hh/hv; srtm; pv nir/swir
# bands = [7, 8, 10, 4, 5, 6, 2, 3]

k = 0
# n_lst = [9, 11, 13, 15, 17, 19]
n_lst = [1, 3]
for n_i in n_lst:
    path_tif = f"africa_250m/input_layers/2019_v4/xlyrs_50m_2019_v4_alosnewprobaxlc8.vrt"
    # gedi_files = glob.glob("/data5/output/gedi_grids/africa_power/gedi_002_l2av2_250m_africa_*.pqt")
    gedi_files = glob.glob("/data5/output/gedi_grids/africa_power/gedi_002_l2av2_250m_africa_5?_[45]?.pqt")

    os.makedirs(f"output/tfrecords/africa_power_alos19new_n{n_i}/test", exist_ok=True)
    path_tfrecord_prefix = f"output/tfrecords/africa_power_alos19new_n{n_i}/gedi005_training"
    Parallel(n_jobs=18)(
        delayed(filtered_training_npts)(
            i_file,
            path_tif,
            path_tfrecord_prefix,
            bands,
            offsets[k],
            width[k],
            n=n_i,
        ) for i_file in tqdm(gedi_files)
    )
    print(time.time() - start)

    cmmd = f"aws s3 sync /data4/output/tfrecords/africa_power_alos19new_n{n_i}/ " \
           f"s3://access-jpl-xu-sagemaker-01/gedi_data/output/tfrecords/africa_power_alos19new_n{n_i}/ --delete"
    os.system(cmmd, )


print(time.time() - start)
