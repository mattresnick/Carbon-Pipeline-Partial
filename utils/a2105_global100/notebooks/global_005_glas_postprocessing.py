import os
import subprocess
import sys
import time

import numpy as np
import rioxarray
import xarray as xr
import urllib3
import learn2map.raster_tools as rt
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.append('/access-jpl-xu-sagemaker-01/codes/a2105_global100')
from a2105_global100 import gedi_functions

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def build_vrt_mosaic(in_file, out_file):
    in_fname = 'merge_list.txt'
    with open(in_fname, 'w') as f:
        f.writelines("%s\n" % i for i in in_file)
    command = f'gdalbuildvrt -overwrite -input_file_list {in_fname} {out_file}'
    print(command)
    output = subprocess.check_output(command)
    print(output)


def build_overview(in_file):
    cmmd = f"gdaladdo -ro --config COMPRESS_OVERVIEW DEFLATE {in_file} 2 4 8 16 32"
    print(cmmd)
    subprocess.check_output(cmmd, shell=True)


def register_geotiff(ref_file, in_file, out_file):
    xds = rioxarray.open_rasterio(in_file)
    xds_match = rioxarray.open_rasterio(ref_file)
    xds_repr_match = xds.rio.reproject_match(xds_match)
    xds_repr_match.rio.to_raster(out_file,
                                 driver='COG',
                                 compress='DEFLATE',
                                 predictor=3,
                                 bigtiff='YES',
                                 dtype="float32")


def register_geotiff_bigdata(ref_file, in_file, out_file):
    cmmd = f"rio warp --like {ref_file} {in_file} {out_file}"
           # f"--overwrite --resampling average --driver COG --threads 12 " \
           # f"--co COMPRESSION=DEFLATE --co PREDICTOR=3 --co BIGTIFF=YES "
    print(cmmd)
    os.system(cmmd)


def mask_fun2(da_lst):
    da0 = da_lst[0]
    for i in range(1, len(da_lst)):
        da_lst[i]['y'] = da0.y.values
        da_lst[i]['x'] = da0.x.values
    rh100 = da_lst[1][5,:,:]
    # vcf = da_lst[0][0,:,:]
    # da2 = xr.where((vcf>=5) | np.isnan(vcf) | (da0.y<78.25), rh100*2, 0).astype('uint8').expand_dims(dim='band', axis=0)
    lc = da_lst[0][0,:,:]
    da2 = xr.where(((lc>0) & (lc<50)) & (da0.y<85) & (da0.x<185) & (da0.y>-58.5), rh100*2, 0).astype('uint8').expand_dims(dim='band', axis=0)
    return da2


def raster_opts(file_lst, exec_fun, n_block, out_prefix, n_jobs=12):
    da0 = rioxarray.open_rasterio(file_lst[0], chunks=(-1, 3000, 3000))
    y_lst = np.linspace(0, da0.shape[1], n_block).astype(int)
    x_lst = np.linspace(0, da0.shape[2], n_block).astype(int)
    dim_y_lst = [(y_lst[i], y_lst[i+1]) for i in range(len(y_lst) - 1)]
    dim_x_lst = [(x_lst[i], x_lst[i+1]) for i in range(len(x_lst) - 1)]
    dim_y_arr = [dim_y_lst[i] for i in range(len(dim_y_lst)) for j in range(len(dim_x_lst))]
    dim_x_arr = [dim_x_lst[j] for i in range(len(dim_y_lst)) for j in range(len(dim_x_lst))]
    out_lst = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(gedi_functions.block_process)(
            dim_y_arr[i_dim],
            dim_x_arr[i_dim],
            file_lst,
            exec_fun,
            out_name=out_prefix
        ) for i_dim in tqdm(range(len(dim_x_arr))))
    out_file = f"{out_prefix}.vrt"
    gedi_functions.build_vrt_mosaic(out_lst, out_file)
    return out_file


# if __name__ == "__main__":

start = time.time()
os.chdir("/work/output")

# out_file = "/work/output/global_004_glas_xgbbc_mosaic.vrt"
# # in_files = glob.glob("global_004_glas_xgbbc/global_004_*.tif")
# # build_vrt_mosaic(in_files, out_file)
# cmmd = f"gdalbuildvrt {out_file} /work/output/global_004_glas_xgbbc/global_004_*.tif"
# print(cmmd)
# output = subprocess.check_output(cmmd)

# cog_file = "global_004_glas_xgbbc_mosaic.tif"
# cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE -co PREDICTOR=3 -co NUM_THREADS=16"
# output = os.system(cmmd)

# in_file = "/work/x_layers/cgls_vcf.vrt"
# out_file = "/work/x_layers/cgls_vcf_reg.tif"

# rt.raster_clip(cog_file, in_file, out_file, resampling_method='near')
# # register_geotiff_bigdata(cog_file, in_file, out_file)
#
# vcf = rioxarray.open_rasterio(out_file)[0, :, :]
# da_rhs = rioxarray.open_rasterio(cog_file)
# vcf = vcf.assign_coords({
#     "x": da_rhs.x,
#     "y": da_rhs.y,
# })
# da2 = da_rhs.where(~np.isnan(vcf), 65535)
# da2 = (da2.where((vcf >= 5) | np.isnan(vcf), 0) * 100).astype('uint16')
# da2.rio.to_raster("global_004_glas_xgbbc_mosaic_masked_rhx100.tif",
#                   driver='COG',
#                   compress='DEFLATE',
#                   predictor=2,
#                   bigtiff='YES',
#                   dtype="uint16")


# da2 = da_rhs.where(~np.isnan(vcf), 65535)
# da2 = (da2.where((vcf >= 5) | np.isnan(vcf), 0) * 100).astype('uint16')

os.chdir('/work/output/')
out_prefix = "global_004_glas_xgbbc_mosaic_masked_rh100scale2"
raster_opts([
    # "/work/x_layers/cgls_vcf_2015.vrt",
    "/work/x_layers/cgls_with_mangrove.vrt",
    "/work/output/global_004_glas_xgbbc_mosaic.tif",
], mask_fun2, 40, out_prefix, n_jobs=-1)

cog_file = f"{out_prefix}.tif"
cmmd = f"gdal_translate {out_prefix}.vrt {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
       f"-co PREDICTOR=2 -co NUM_THREADS=16 -ot Byte"
os.system(cmmd)

a1km_file = f"{out_prefix}_1km_max.tif"
cmmd = f"gdalwarp {cog_file} {a1km_file} -of GTiff -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
       f"-co PREDICTOR=2 " \
       f"-co NUM_THREADS=16 " \
       f"-multi -tr 0.01 0.01 -r max"
os.system(cmmd)




def mask_fun2(da_lst):
    da0 = da_lst[0]
    for i in range(1, len(da_lst)):
        da_lst[i]['y'] = da0.y.values
        da_lst[i]['x'] = da0.x.values
    arr15 = da_lst[0]
    arr20 = da_lst[1]
    da2 = arr20 - arr15
    return da2


os.chdir("F:\Projects\\a1902alostexture\global\global_006c")
out_prefix = "global_006c_agblc_model_prediction_2020-2015"
raster_opts([
    "global_006c_agblc_model_prediction_2015_mosaic.tif",
    "global_006c_agblc_model_prediction_2020_mosaic.tif",
], mask_fun2, 40, out_prefix, n_jobs=4)
