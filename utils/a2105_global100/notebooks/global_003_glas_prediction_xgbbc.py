import glob
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import rioxarray
import urllib3
from joblib import Parallel, delayed

sys.path.append('/work/codes/a2105_global100')
from a2105_global100.ml_functions import StackRegressor, data_xgbbc_prediction
from a2105_global100 import gedi_functions

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

if __name__ == "__main__":
    start = time.time()
    os.chdir("/work")
    out_name = "output/global_003"
    out_tiles = f"{out_name}_tiles"
    os.makedirs(out_tiles, exist_ok=True)
    out_prefix = f"{out_name}_tiles/pred"

    chunk_size = 3000
    bands = list(range(7))
    mask_band = 6

    df = pd.read_csv(f"glas_lidar/csvs/training_yan106__i0.csv")
    X_cv = df.loc[:, 'X0':'X8'].values
    y_cv = df.loc[:, 'RH10':'RH100'].values
    xgb_model = StackRegressor(X_cv, y_cv)
    xgb_model.load_models(outname=f"{out_name}_glas_xgbbc_model_training.pkl")

    path_tif = "x_layers/All_X_Layers.vrt"
    pipeX = pickle.load(open(f"{out_name}_x_preprocessing_mdl.pkl", "rb"))
    pipeY = pickle.load(open(f"{out_name}_y_preprocessing_mdl.pkl", "rb"))
    da_mask = rioxarray.open_rasterio(path_tif, lock=False)
    ij_lst = [(i, j) for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))
              for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))]
    print(ij_lst)

    Parallel(n_jobs=-1, prefer="threads")(
        delayed(data_xgbbc_prediction)(
            ij,
            chunk_size,
            path_tif,
            pipeX,
            pipeY,
            xgb_model,
            bands=bands,
            mask_band=mask_band,
            nbands_out=6,
            patchsize=(1, 1),
            strides=(1, 1),
            out_name=out_prefix
        ) for ij in ij_lst)

    out_file = f"{out_name}_prediction_mosaic.vrt"
    flist = f'{out_prefix}*.tif'
    in_files = glob.glob(flist)
    gedi_functions.build_vrt_mosaic(in_files, out_file)

    cog_file = out_file.replace(".vrt", ".tif")
    cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
           f"-co PREDICTOR=2 -co NUM_THREADS=16"
    os.system(cmmd)
