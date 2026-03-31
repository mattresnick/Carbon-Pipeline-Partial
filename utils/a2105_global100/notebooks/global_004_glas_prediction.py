import os
import pickle
import sys
import time

import dask
import numpy as np
import pandas as pd
import rioxarray
import urllib3
from dask.diagnostics import ProgressBar
import multiprocessing as mp
from joblib import Parallel, delayed

sys.path.append('/work/codes/a2105_global100')
from a2105_global100.ml_functions import StackRegressor, data_xgb_prediction

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


if __name__ == "__main__":
    start = time.time()
    os.chdir("/work")

    chunk_size = 3000
    path_tif = "x_layers/All_X_Layers.vrt"

    pipeX = pickle.load(open("output/global_003_x_preprocessing_mdl.pkl", "rb"))
    pipeY = pickle.load(open("output/global_003_y_preprocessing_mdl.pkl", "rb"))

    df = pd.read_csv(f"glas_lidar/csvs/training_yan106__i0.csv")
    X_cv = df.loc[:, 'X0':'X8'].values
    y_cv = df.loc[:, ['agb']].values
    xgb_model = StackRegressor(X_cv, y_cv)
    model_name = "output/global_003_glas_xgbbc_model_rh"
    xgb_model.load_models(outname=f"{model_name}_training.pkl")

    bands = list(range(7))
    mask_band = 6
    out_prefix = "output/global_004_glas_xgbbc/global_004_glas_xgbbc_prediction_rhs"

    da_mask = rioxarray.open_rasterio(path_tif, lock=False)
    # ij_lst = [(i, j) for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))
    #           for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))]
    # ij_lst = [(8, 109), (13, 102)]
    ij_lst = [(1, 30), (8, 114)]
    print(ij_lst)

    Parallel(n_jobs=-1, prefer="threads")(
        delayed(data_xgb_prediction)(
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

    # with mp.Pool(30) as pool:
    #     multiple_results = [pool.apply_async(data_xgb_prediction,
    #                                          args=(ij, chunk_size, path_tif, pipeX, pipeY, xgb_model),
    #                                          kwds=dict(
    #                                              bands=bands,
    #                                              mask_band=mask_band,
    #                                              nbands_out=6,
    #                                              patchsize=(1, 1),
    #                                              strides=(1, 1),
    #                                              out_name=out_prefix
    #                                              )) for ij in ij_lst]
    # print(1)


    # from dask.distributed import Client, LocalCluster
    # cluster = LocalCluster()
    # print(cluster)
    # client = Client(cluster)
    #
    # results = []
    # for ij in ij_lst:
    #     output_ij = dask.delayed(data_xgb_prediction)(
    #         ij,
    #         chunk_size,
    #         path_tif,
    #         pipeX,
    #         pipeY,
    #         xgb_model,
    #         bands=bands,
    #         mask_band=mask_band,
    #         nbands_out=6,
    #         patchsize=(1, 1),
    #         strides=(1, 1),
    #         out_name=out_prefix
    #     )
    #     results.append(output_ij)
    # with ProgressBar():
    #     s = dask.compute(*results)



