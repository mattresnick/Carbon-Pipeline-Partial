# import modules
import glob
import os
import random
import subprocess
import sys
import time

from shapely.ops import nearest_points
import dask
import numpy as np
import pandas as pd
import geopandas as gpd
import requests as r
import rioxarray
import urllib3
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.append('/data4/a2105_global100')
from a2105_global100.gedi_functions import field_lidar_overlap
from a2105_global100.ml_functions import reorganize_block_data

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

os.chdir("/data5")
df1 = pd.read_csv("als_data/mch_250m_training_v0v1.csv")
df1 = df1[['latitude', 'longitude', 'MCH']]
miny = np.min(df1.latitude)
maxy = np.max(df1.latitude)
minx = np.min(df1.longitude)
maxx = np.max(df1.longitude)

start = time.time()
df2b = pd.read_parquet("tmp/Filtered_GEDI02_A_2019108032535_O01961_02_T03911_02_003_01_V002.pqt")
df2b = df2b[(df2b['lon'] >= minx) & (df2b['lon'] < maxx)]
df2b = df2b[(df2b['lat'] >= miny) & (df2b['lat'] < maxy)]
print(f"{miny}; {maxy}; {minx}; {maxx}")
print(time.time() - start)

# df3 = field_lidar_overlap(df2b, df1.values, yx_col1=['lat', 'lon'],
#                           max_distance=0.001588, p=2, thres=3,
#                           metrics=['mean', 'max'], keep_shape2=False)
# print(time.time() - start)
#

# df2b = pd.read_parquet("tmp/Filtered_GEDI02_A_2019108032535_O01961_02_T03911_02_003_01_V002.pqt")
# gdf = gpd.GeoDataFrame(
#     df2b, geometry=gpd.points_from_xy(df2b.lon, df2b.lat))
# gdf.to_parquet(f'/tmp/geodata.pqt')

start = time.time()
gdf = gpd.read_parquet(f'/tmp/geodata.pqt')
print(gdf.head())
print(gdf.has_sindex)
gdf.sindex
print(gdf.has_sindex)
start = time.time()
gdf = gdf.cx[minx:maxx, miny:maxy]
print(time.time() - start)

