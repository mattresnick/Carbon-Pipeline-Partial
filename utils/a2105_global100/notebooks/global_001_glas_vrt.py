# import modules (using ALOS/SRTM/L8 layers @ 100m)
import os
import subprocess
import time
import glob
# import gdal
import h5py
import a1902alos.gee_app as ga
import a1902alos.grid_models as ggm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rioxarray
import xarray as xr
from joblib import Parallel, delayed
from scipy import spatial
from scipy import interpolate
from scipy.stats import spearmanr
from scipy.cluster import hierarchy
import scipy.ndimage as ndimage
import dask
import dask.array as dskda
import dask.dataframe as dd
import seaborn as sns
import learn2map.raster_tools as rt
from scipy.interpolate import UnivariateSpline
from sklearn.metrics import confusion_matrix
from sklearn.metrics import mean_squared_error, r2_score, precision_score
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import (
    train_test_split,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from dask.diagnostics import ProgressBar
import zarr
from zarr import blosc
import urllib3

print(1)


def save_geotiff_0(da1, out_name="20022017"):
    out_file1 = f"{out_name}.nc"
    ds1 = xr.Dataset({"da": da1})
    ds1.to_netcdf(out_file1)
    out_file2 = out_file1.replace(".nc", ".tif")
    gdal_cmmd = (
        f'gdal_translate -of GTiff -ot Float32 -co COMPRESS=DEFLATE -co ZLEVEL=1 -co PREDICTOR=3 '
        # f'-a_srs "+proj=longlat +datum=WGS84 +no_defs" '
        f'-a_srs EPSG:4326 '
        f'NETCDF:"{out_file1}":da "{out_file2}"'
    )
    subprocess.check_output(gdal_cmmd, shell=True)
    os.remove(out_file1)



#%% vrt creation

# os.chdir('E:\\global_100m')
os.chdir('F:\Projects\\a1902alostexture\global\\x_layers')

# out_file ='ALOS_2010.vrt'
# in_file = glob.glob('a2010/alos2a_*.tif')
# in_fname = 'merge_list.txt'
# with open(in_fname, 'w') as f:
#     f.writelines("%s\n" % i for i in in_file)
# command = f'gdalbuildvrt -overwrite -input_file_list "{in_fname}" "{out_file}" --config GDAL_CACHEMAX 2000'
# output = subprocess.check_output(command)
#
# out_file ='ALOS_2015.vrt'
# in_file = glob.glob('a2015/alos2a_*.tif')
# in_fname = 'merge_list.txt'
# with open(in_fname, 'w') as f:
#     f.writelines("%s\n" % i for i in in_file)
# command = f'gdalbuildvrt -overwrite -te -180 -60 180 -88 -input_file_list "{in_fname}" "{out_file}" --config GDAL_CACHEMAX 2000'
# output = subprocess.check_output(command)
#
# out_file ='gfc_lossgain.vrt'
# in_file = glob.glob('gfc_lossgain/gfc_lossgain_*.tif')
# in_fname = 'merge_list.txt'
# with open(in_fname, 'w') as f:
#     f.writelines("%s\n" % i for i in in_file)
# command = f'gdalbuildvrt -overwrite -input_file_list "{in_fname}" "{out_file}" --config GDAL_CACHEMAX 2000'
# output = subprocess.check_output(command)
#
# out_file ='srtm_100m.vrt'
# in_file = glob.glob('srtm/*.tif')
# in_fname = 'merge_list.txt'
# with open(in_fname, 'w') as f:
#     f.writelines("%s\n" % i for i in in_file)
# command = f'gdalbuildvrt -overwrite -te -180 -60 180 -88 -input_file_list "{in_fname}" "{out_file}" --config GDAL_CACHEMAX 2000'
# output = subprocess.check_output(command)


out_file ='cgls_vcf_2015.vrt'
in_file = glob.glob('cgls_vcf/*_2015-*.tif')
in_fname = 'merge_list.txt'
with open(in_fname, 'w') as f:
    f.writelines("%s\n" % i for i in in_file)
command = f'gdalbuildvrt -overwrite -input_file_list "{in_fname}" "{out_file}" --config GDAL_CACHEMAX 2000'
output = subprocess.check_output(command)


out_file ='cgls_vcf_2019.vrt'
in_file = glob.glob('cgls_vcf/*_2019-*.tif')
in_fname = 'merge_list.txt'
with open(in_fname, 'w') as f:
    f.writelines("%s\n" % i for i in in_file)
command = f'gdalbuildvrt -overwrite -input_file_list "{in_fname}" "{out_file}" --config GDAL_CACHEMAX 2000'
output = subprocess.check_output(command)


out_file ='cgls_with_mangrove.vrt'
in_file = glob.glob('class_mangrove/global_cgls_*.tif')
in_fname = 'merge_list.txt'
with open(in_fname, 'w') as f:
    f.writelines("%s\n" % i for i in in_file)
command = f'gdalbuildvrt -overwrite -input_file_list "{in_fname}" "{out_file}" --config GDAL_CACHEMAX 2000'
output = subprocess.check_output(command)


out_file ='All_X_Layers_2015.vrt'
in_file = [
    'globe_l8_2013_2017.vrt',
    'ALOS_2015.vrt',
    'srtm_100m.vrt',
    'cgls_vcf_2015.vrt',
    'cgls_with_mangrove.vrt',
    'gfc_lossgain.vrt',
]
in_fname = 'merge_list.txt'
with open(in_fname, 'w') as f:
    f.writelines("%s\n" % i for i in in_file)
rt.build_stack_vrt(in_fname, out_file)


out_file ='All_Xlc_Layers_2015.vrt'
in_file = [
    'globe_l8_2013_2017.vrt',
    'ALOS_2015.vrt',
    'srtm_100m.vrt',
    'cgls_vcf_2015.vrt',
    'cgls_with_mangrove_float.vrt',
]
in_fname = 'merge_list.txt'
with open(in_fname, 'w') as f:
    f.writelines("%s\n" % i for i in in_file)
rt.build_stack_vrt(in_fname, out_file)


os.chdir('F:\Projects\\a1902alostexture\input')
out_file ='All_Xlc_Layers_2015.vrt'
in_file = [
    'globe_l8_2013_2017.vrt',
    'xlyrs_50m_2019_v4_alos1920new.vrt',
    'srtm_100m.vrt',
    'cgls_vcf_2015.vrt',
    'cgls_with_mangrove_float.vrt',
]
in_fname = 'merge_list.txt'
with open(in_fname, 'w') as f:
    f.writelines("%s\n" % i for i in in_file)
rt.build_stack_vrt(in_fname, out_file)


os.chdir('F:\Projects\\a1902alostexture\input')
in_file ='xlyrs_50m_2019_v4_alos1920new.vrt'
out_file ='xlyrs_50m_2019_v4reg_alos1920new.tif'
ref_file ='2019_v4/xlyrs_50m_2019_v3a_probahhhvlc8.tif'
rt.raster_clip(ref_file, in_file, out_file)


in_file = [
    'xlyrs_50m_2019_v4reg_alos1920newhhhv.tif',
    'xlyrs_50m_2019_v3a_probaxlc8.tif',
]
out_file ='xlyrs_50m_2019_v4_alosnewprobaxlc8.vrt'
in_fname = 'merge_list.txt'
with open(in_fname, 'w') as f:
    f.writelines("%s\n" % i for i in in_file)
rt.build_stack_vrt(in_fname, out_file)


os.chdir('I:\\global_100m_b')
out_file ='globe_l8_2020.vrt'
in_file = glob.glob('lc8_2020/globe_*.tif')
in_fname = 'merge_list.txt'
with open(in_fname, 'w') as f:
    f.writelines("%s\n" % i for i in in_file)
command = f'gdalbuildvrt -overwrite -input_file_list "{in_fname}" "{out_file}" --config GDAL_CACHEMAX 2000'
output = subprocess.check_output(command)


os.chdir('I:\\global_100m_b')
out_file ='ALOS_2020.vrt'
in_file = glob.glob('alos_2020/alos2a_*.tif')
in_fname = 'merge_list.txt'
with open(in_fname, 'w') as f:
    f.writelines("%s\n" % i for i in in_file)
command = f'gdalbuildvrt -overwrite -input_file_list "{in_fname}" "{out_file}" --config GDAL_CACHEMAX 2000'
output = subprocess.check_output(command)


os.chdir('I:\\global_100m_b')
out_file ='All_Xlc_Layers_2020.vrt'
in_file = [
    'globe_l8_2020.vrt',
    'ALOS_2020.vrt',
    'srtm_100m.vrt',
    'cgls_vcf_2015.vrt',
    'cgls_with_mangrove_float.vrt',
]
in_fname = 'merge_list.txt'
with open(in_fname, 'w') as f:
    f.writelines("%s\n" % i for i in in_file)
rt.build_stack_vrt(in_fname, out_file)

