import os
import pickle
import sys
import time
import pandas as pd
import numpy as np
import rioxarray
import xarray as xr
import dask.dataframe as dd

if __name__ == "__main__":
    start = time.time()
    os.chdir("F:\Projects\\a1902alostexture\global\global_008")

    da0 = rioxarray.open_rasterio('global_008_06dc_agb_mean_prediction_2020_mosaic_veg_gfccorr_Africa.tif', chunks=True, lock=False)
    da0 = da0.where((da0>0), 0)
    da0 = da0.where((da0<5000), 5000)
    da1 = (da0 / 20).astype('uint8')
    da1.rio.to_raster('global_008_06dc_agb_mean_prediction_2020_mosaic_veg_gfccorr_Africa_byte.tif',
                      driver='GTiff', compress='lzw', dtype='uint8', num_threads='all_cpus', BIGTIFF='IF_SAFER')

    print(time.time()-start)

