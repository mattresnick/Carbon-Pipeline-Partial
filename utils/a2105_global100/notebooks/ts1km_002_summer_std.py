# import modules
import os
from osgeo import gdal
import rioxarray

from dask.diagnostics import ProgressBar
ProgressBar().register()

# os.chdir('D:\data00\\a03qscat\data\input')
os.chdir('/work/yy/monthly_data')

gdal.SetConfigOption('GDAL_MAX_DATASET_POOL_SIZE', '899')
CHUNK_SIZE = 1500
OVERLAP = 150
BUFFER = 1


for iyr in range(2022, 2023):
    # get vrt
    orig_name = [
        f'xlayers_nbar_b1_{iyr}',
        f'xlayers_nbar_b2_{iyr}',
        f'xlayers_nbar_b5_{iyr}',
        f'xlayers_nbar_b6_{iyr}',
        f'xlayers_nbar_b7_{iyr}',
        f'xlayers_lst_night_{iyr}',
        f'xlayers_lst_day_{iyr}',
    ]
    in_files_all = [
        [
            f'NBAR_b1_monthly_1km_{iyr}.tif',
        ],
        [
            f'NBAR_b2_monthly_1km_{iyr}.tif',
        ],
        [
            f'NBAR_b5_monthly_1km_{iyr}.tif',
        ],
        [
            f'NBAR_b6_monthly_1km_{iyr}.tif',
        ],
        [
            f'NBAR_b7_monthly_1km_{iyr}.tif',
        ],
        [
            f'lst_Night_monthly_1km_{iyr}.tif',
        ],
        [
            f'lst_Day_monthly_1km_{iyr}.tif',
        ],
    ]

    for ifile in range(len(in_files_all)):
        xarr0 = rioxarray.open_rasterio(in_files_all[ifile][0], chunks=(-1, CHUNK_SIZE, CHUNK_SIZE), lock=False)
        xarr1 = xarr0[4:9,:,:].mean('band')
        xarr2 = xarr0.mean('band')
        xarr3 = xarr0.std('band')

        xarr1.rio.to_raster(
            f"{orig_name[ifile]}_summer.tif",
            driver="COG",
            num_threads="all_cpus",
            BIGTIFF="IF_SAFER",
            dtype="float32",
            compress="lzw",
        )

        xarr2.rio.to_raster(
            f"{orig_name[ifile]}_mean.tif",
            driver="COG",
            num_threads="all_cpus",
            BIGTIFF="IF_SAFER",
            dtype="float32",
            compress="lzw",
        )

        xarr3.rio.to_raster(
            f"{orig_name[ifile]}_std.tif",
            driver="COG",
            num_threads="all_cpus",
            BIGTIFF="IF_SAFER",
            dtype="float32",
            compress="lzw",
        )

