import os
import sys
import time
import glob
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dask.dataframe as dd
from sklearn.neighbors import NearestNeighbors
import scipy.ndimage as ndimage
import tensorflow as tf
import tensorflow_addons as tfa
import urllib3
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.append('a2105_global100')
from a2105_global100.ml_functions import load_tf, densenet_model, density_scatter_plot, residual_box_plot

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE
BATCH_SIZE = 1000

#%% test the average distance for pair of points
start = time.time()
os.chdir("E:\global_100m\gedi_data\gedi_grids\\africa_power\\africa_power\dist_test")


gedi_files = glob.glob("gedi_002_l2av2_250m_africa*.pqt")
print(gedi_files)
dist_lst = []
for i_tf in range(0, len(gedi_files)):
    df = pd.read_parquet(gedi_files)
    df2 = df[df.shot_count >= 5]
    df2 = df2[
        (df2.rh2_mean>-3.11) & (df2.energy_total_mean>4049) |
        (df2.rh2_mean <= -3.11) & (df2.energy_total_mean > 4858)
        ]
    df2 = df2[df2.landsat_vcf_mean >= 5]

    X = df2[['x','y']].values
    k = 3
    neigh = NearestNeighbors(n_neighbors=k, n_jobs=-1)
    neigh.fit(X)
    dist, _ = neigh.kneighbors(X)
    dist_mean = np.nanmean(dist[:, 1:], axis=1)
    dist_lst.append(dist_mean)
dist = np.concatenate(dist_lst)
fig, ax = plt.subplots(figsize=(4,3))
plt.hist(dist, bins=np.arange(0, 0.05, 0.002))
plt.xlabel('Distance (degree)')
plt.ylabel('Frequency')
plt.yscale('log')
plt.tight_layout()
plt.savefig(f'gedi_distance_frequency_histplot.png',
            dpi=300, bbox_inches='tight')




print(time.time() - start)
