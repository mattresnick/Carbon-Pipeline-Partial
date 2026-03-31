# import modules (using ALOS/SRTM/L8 layers @ 100m)

import os
import sys
import time
import glob

import numpy as np
import pandas as pd
import urllib3
from joblib import Parallel, delayed

sys.path.append('/access-jpl-xu-sagemaker-01/codes/a2105_global100')
from a2105_global100.ml_functions import regression_tfrecord_from_df

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)



print(1)


start = time.time()
os.chdir("/work")

s3path = "/work/"
path_tif = f"/work/x_layers/All_X_Layers.vrt"

flst = glob.glob(f"/work/glas_lidar/source/agb/*.csv")
df_lst = []
for file in flst:
    print(file)
    df0 = pd.read_csv(file)
    df1 = df0[['lat','lon','agb']]
    if df1.shape[1] > 3:
        df1['weight'] = df1.iloc[:, 3]
    else:
        df1['weight'] = 1
    df_lst.append(df1)

df0 = pd.concat(df_lst, ignore_index=True)
path_tfrecord_prefix = f"glas_lidar/tfrecords/training_agb"

pix_size = 0.0009  # ~100m resolution
offsets = 0.00005 + pix_size * np.array([0.3])
width = np.array([1])
res = [100]
bands = list(range(7))
print(f"number of records: {df0.shape[0]}")
nchunks = 180

k = 0
i_lst = np.linspace(0, df0.shape[0], nchunks, dtype=int).tolist()
Parallel(n_jobs=36)(
    delayed(regression_tfrecord_from_df)(
    df0.iloc[i_lst[i]:i_lst[i + 1], :],
    path_tif,
    f"{path_tfrecord_prefix}_i{i_lst[i]}.tfrecord",
    bands=bands,
    x_cols="xvar",
    y_cols="yvar",
    response=['agb', 'weight'],
    loc=("lat", "lon"),
    offset=(-offsets[k], offsets[k]),
    blocksize=(width[k], width[k]),
) for i in range(len(i_lst) - 1))

print(time.time() - start)


