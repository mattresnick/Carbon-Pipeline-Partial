import glob
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import rioxarray
import urllib3
import learn2map.raster_tools as rt
from joblib import Parallel, delayed
from tqdm import tqdm
import random

# sys.path.append('/access-jpl-xu-sagemaker-01/codes/a2105_global100')
sys.path.append('/data4/a2105_global100')
from a2105_global100.ml_functions import StackRegressor, data_xgbbc_prediction

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def build_vrt_mosaic(in_file, out_file):
    in_fname = 'merge_list.txt'
    with open(in_fname, 'w') as f:
        f.writelines("%s\n" % i for i in in_file)
    command = f'gdalbuildvrt -overwrite -input_file_list {in_fname} {out_file}'
    print(command)
    output = os.system(command)
    print(output)


if __name__ == "__main__":
    start = time.time()
    # os.chdir("/work")
    os.chdir("/data6/global_100m")

    # chunk_size = 3000
    # path_tif = "x_layers/All_X_Layers.vrt"
    #
    # pipeX = pickle.load(open("output/global_003_x_preprocessing_mdl.pkl", "rb"))
    # pipeY = pickle.load(open("output/global_003_y_preprocessing_mdl.pkl", "rb"))
    #
    # df = pd.read_csv(f"glas_lidar/csvs/training_agb__i0.csv")
    # X_cv = df.loc[:, 'X0':'X8'].values
    # y_cv = df.loc[:, 'agb'].values
    # lgb_model = StackRegressor(X_cv, y_cv)
    # model_name = "output/global_003_plotalsglas_lgbbc_model_agb"
    # lgb_model.load_models(outname=f"{model_name}_training.pkl")
    #
    # bands = list(range(7))
    # mask_band = 6
    # out_prefix = "output/global_004_agb_lgbbc/global_004_agb_lgbbc_prediction"
    #
    # da_mask = rioxarray.open_rasterio(path_tif, lock=False)
    # ij_lst = [(i, j) for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))
    #           for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))]
    # # ij_lst = [(8, 109), (13, 102)]
    # # ij_lst = [(1, 30), (8, 114)]
    # random.shuffle(ij_lst)
    # print(ij_lst)
    #
    # # Parallel(n_jobs=-2, prefer="threads")(
    # Parallel(n_jobs=-1, prefer="processes")(
    # # Parallel(n_jobs=-1, )(
    #     delayed(data_xgbbc_prediction)(
    #         ij,
    #         chunk_size,
    #         path_tif,
    #         pipeX,
    #         pipeY,
    #         lgb_model,
    #         bands=bands,
    #         mask_band=mask_band,
    #         nbands_out=1,
    #         patchsize=(1, 1),
    #         strides=(1, 1),
    #         out_name=out_prefix
    #     ) for ij in tqdm(ij_lst, desc='Main'))

    # in_files = glob.glob("output/global_004_agb_lgbbc/global_004_*.tif")
    # # build_vrt_mosaic(in_files, out_file)
    #
    # def convert_cog(in_file):
    #     base_name = os.path.basename(in_file)
    #     # vcf_file = "x_layers/mask/cgls_vcf.vrt"
    #     vcf_reg = f"x_layers/mask/cgls_{base_name}"
    #     # cmmd = f'rio warp {vcf_file} {vcf_reg} --like {in_file} --overwrite --co COMPRESS=DEFLATE'
    #     # os.system(cmmd)
    #     da_agb = rioxarray.open_rasterio(in_file)
    #     da_agb.rio.to_raster(f"output/global_004_agb_lgbbc_cog/{base_name}",
    #                          driver='COG',
    #                          compress='DEFLATE',
    #                          predictor=3,
    #                          dtype="float32",
    #                          )
    #     vcf = rioxarray.open_rasterio(vcf_reg)[0, :, :]
    #     vcf = vcf.assign_coords({
    #         "x": da_agb.x,
    #         "y": da_agb.y,
    #     })
    #     da2 = (da_agb.where((da_agb > 0) & ((vcf >= 5) | np.isnan(vcf)), 0) * 10).astype('uint16')
    #     da2 = da2.where(~np.isnan(vcf), 65535)
    #     da2.rio.to_raster(f"output/global_004_agb_lgbbc_cog_masked/{base_name}",
    #                       driver='COG',
    #                       compress='DEFLATE',
    #                       predictor=2,
    #                       dtype="uint16",
    #                       nodata=65535,
    #                       )
    #
    #
    # Parallel(n_jobs=-1, )(
    #     delayed(convert_cog)(
    #         ij
    #     ) for ij in tqdm(in_files, desc='Main'))
    #
    # out_file = "output/global_004_agb_lgbbc_mosaic.vrt"
    # in_files = glob.glob("output/global_004_agb_lgbbc_cog/global_004_*.tif")
    # build_vrt_mosaic(in_files, out_file)
    #
    # out_file = "output/global_004_agb_lgbbc_masked_mosaic.vrt"
    # in_files = glob.glob("output/global_004_agb_lgbbc_cog_masked/global_004_*.tif")
    # build_vrt_mosaic(in_files, out_file)
    #
    # # cog_file = "output/global_004_agb_lgbbc_mosaic.tif"
    # # cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
    # #        f"-co PREDICTOR=3 -ot Float32 -co NUM_THREADS=72"
    # # # cmmd = f"gdalwarp  {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE -co PREDICTOR=2 " \
    # # #        f"-ot Float32 -multi -wo NUM_THREADS=ALL_CPUS"
    # # output = os.system(cmmd)
    #
    # # in_file = "x_layers/cgls_vcf.vrt"
    # # out_file = "x_layers/cgls_vcf_reg.tif"
    # # rt.raster_clip(cog_file, in_file, out_file, resampling_method='near')
    # #
    # # vcf = rioxarray.open_rasterio(out_file)[0, :, :]
    # # da_agb = rioxarray.open_rasterio(cog_file)
    # # vcf = vcf.assign_coords({
    # #     "x": da_agb.x,
    # #     "y": da_agb.y,
    # # })
    # # da2 = da_agb.where(~np.isnan(vcf), 65535)
    # # da2 = (da2.where((vcf >= 5) | np.isnan(vcf), 0) * 10).astype('uint16')
    # # da2.rio.to_raster("output/global_004_agb_lgbbc_mosaic_masked_agbx10.tif",
    # #                   driver='COG',
    # #                   compress='DEFLATE',
    # #                   predictor=2,
    # #                   bigtiff='YES',
    # #                   dtype="uint16")
    #
    # cmmd = f"aws configure set default.s3.max_concurrent_requests 64"
    # os.system(cmmd)
    # cmmd = f"aws s3 sync output/ " \
    #        f"s3://access-jpl-xu-sagemaker-01/global_100m/output/"
    # os.system(cmmd)


    # out_file = "output/global_004_agb_lgbbc_masked_mosaic.vrt"
    # region_names = ['NAmerica','SAmerica','Africa','Europe','Asia','Oceania']
    # bounds = [
    #     '-180 86 -30 13',
    #     '-180 13 -30 -60',
    #     '-30 38 60 -60',
    #     '-30 86 60 10',
    #     '60 86 180 5',
    #     '60 5 180 -60',
    # ]
    #
    # def clip_regions(i):
    #     cog_file = f"output/global_004_agb_lgbbc_masked_{region_names[i]}.tif"
    #     cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
    #            f"-co PREDICTOR=2 -ot UInt16 -co NUM_THREADS=ALL_CPUS -projwin {bounds[i]}"
    #     os.system(cmmd)
    #
    #
    # Parallel(n_jobs=-1, )(
    #     delayed(clip_regions)(
    #         i
    #     ) for i in tqdm(range(len(region_names)), desc='Main'))

    # for i in range(len(region_names)):
    #     cog_file = f"output/global_004_agb_lgbbc_masked_{region_names[i]}.tif"
    #     cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
    #            f"-co PREDICTOR=2 -ot UInt16 -co NUM_THREADS=ALL_CPUS -projwin {bounds[i]}"
    #     output = os.system(cmmd)


    out_file = "output/global_004_agb_lgbbc_masked_mosaic.vrt"
    cog_file = f"output/global_004_agb_lgbbc_masked_mosaic.tif"
    cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
           f"-co PREDICTOR=2 -ot UInt16 -co NUM_THREADS=ALL_CPUS -projwin -180 86 180 -60"
    os.system(cmmd)


    cmmd = f"aws configure set default.s3.max_concurrent_requests 72"
    os.system(cmmd)
    cmmd = f"aws s3 sync output/ " \
           f"s3://access-jpl-xu-sagemaker-01/global_100m/output/"
    os.system(cmmd)
