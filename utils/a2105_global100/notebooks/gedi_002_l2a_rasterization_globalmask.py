# import modules
import glob
import os
import random
import subprocess
import sys
import time
import threading
import dask
import rasterio
import numpy as np
import pandas as pd
import requests as r
import xarray as xr
import rioxarray
import urllib3
from joblib import Parallel, delayed
from tqdm import tqdm
import learn2map.raster_tools as rt
import concurrent.futures

sys.path.append('/data4/a2105_global100')
from a2105_global100.gedi_functions import field_lidar_overlap
from a2105_global100.ml_functions import reorganize_block_data

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def save_geotiff_0(da1, out_name="20022017"):
    out_file1 = f"{out_name}.nc"
    ds1 = xr.Dataset({"da": da1})
    ds1.to_netcdf(out_file1)
    out_file2 = out_file1.replace(".nc", ".tif")
    gdal_cmmd = (
        f'gdal_translate -of GTiff -ot Float32 -co COMPRESS=DEFLATE -co ZLEVEL=1 -co PREDICTOR=3 '
        f'-a_srs "+proj=longlat +datum=WGS84 +no_defs" '
        f'NETCDF:"{out_file1}":da "{out_file2}" -co NUM_THREADS=ALL_CPUS --config GDAL_CACHEMAX 20000'
    )
    subprocess.check_output(gdal_cmmd, shell=True)
    os.remove(out_file1)


os.chdir('C:\\Users\\xuliang\\Downloads')
in_file = 'cgls_vcf.vrt'
# out_file = 'cgls_mask_100m.tif'
# expression = "(A>=0)*1"
# cmmd = f'python C:\\Users\\xuliang\\Anaconda3\\envs\\py38g\\Scripts\\gdal_calc.py -A {in_file} --outfile={out_file} --calc="{expression}" --type=Byte --overwrite ' \
#        f'--co="COMPRESS=DEFLATE" --co="PREDICTOR=2"'
# os.system(cmmd)

out_name = 'cgls_mask_100m.tif'

ref_file = "All_X_Layers.vrt"
rt.raster_clip(ref_file, in_file, out_name)

# da0 = rioxarray.open_rasterio(in_file )
# da1 = da0.where(da0>=0, 1)
# save_geotiff_0(da1, out_name)

# with rasterio.open(in_file) as src:
#     profile = src.profile
#     profile.update(blockxsize=1024, blockysize=1024, tiled=True,
#                    driver='GTiff', dtype='uint8', compress='deflate', predictor=2)
#
#     with rasterio.open(out_name, "w", **profile) as dst:
#         windows = [window for ij, window in dst.block_windows()]
#         # print(windows)
#
#         read_lock = threading.Lock()
#         write_lock = threading.Lock()
#
#
#         def process(window):
#             with read_lock:
#                 src_array = src.read(window=window)
#                 src_array[src_array>=0] = 1
#
#             with write_lock:
#                 dst.write(src_array, window=window)
#
#
#         with concurrent.futures.ThreadPoolExecutor(
#             max_workers=66
#         ) as executor:
#             executor.map(process, windows)
#
#         # Parallel(n_jobs=-1)(
#         #     delayed(process)(
#         #         window
#         #     ) for window in