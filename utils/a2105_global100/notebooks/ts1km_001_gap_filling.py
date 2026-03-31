# import modules
import os
import time
from osgeo import gdal
import rioxarray
import numpy as np
import xarray as xr
import dask.array as da
import learn2map.raster_tools as rt
from sklearn.impute import KNNImputer

from dask.diagnostics import ProgressBar
ProgressBar().register()

# os.chdir('D:\data00\\a03qscat\data\input')
os.chdir('/work/yy/monthly_data')

gdal.SetConfigOption('GDAL_MAX_DATASET_POOL_SIZE', '899')
CHUNK_SIZE = 1500
OVERLAP = 150
BUFFER = 1


def map_gap_fill(da0, buffer=10, mask_band=0, overlap=None):
    if overlap is None:
        overlap = buffer
    da_lst = [np.arange(da0.shape[0]*(buffer*2+1)*(buffer*2+1)), ]
    k = 0
    for i in range(buffer, da0.shape[1]-buffer):
        for j in range(buffer, da0.shape[2] - buffer):
            if da0[mask_band, i, j] > 0:
                da1 = da0[:, i-buffer:i+buffer+1, j-buffer:j+buffer+1].ravel()
                k = k + 1
                da_lst.append(da1)
    if k > 0:
        da2 = np.stack(da_lst, axis=0)
        imputer = KNNImputer()
        da3 = imputer.fit_transform(da2)
        da3 = da3[1:, :]
        print(da3.shape)
        print(da0.shape)

        k = 0
        for i in range(buffer, da0.shape[1]-buffer):
            for j in range(buffer, da0.shape[2] - buffer):
                if da0[mask_band, i, j] > 0:
                    tmp1 = da3[k, :].reshape(da0.shape[0], buffer*2+1, buffer*2+1)
                    da0[:, i, j] = tmp1[:, buffer, buffer]
                    k = k + 1
    return da0[:, overlap:da0.shape[1]-overlap, overlap:da0.shape[2]-overlap]


# in_files = [
#     # f'lst_Night_monthly_1km_',
#     # f'lst_Day_monthly_1km_',
#     # f'NBAR_b1_monthly_1km_',
#     # f'NBAR_b2_monthly_1km_',
#     # f'NBAR_b5_monthly_1km_',
#     f'NBAR_b6_monthly_1km_',
#     f'NBAR_b7_monthly_1km_',
# ]
#
# for ifile in in_files:
#     xarr_lst = []
#     for iyr in range(2000, 2022):
#         orig_name = f'{ifile}{iyr}.tif'
#         xarr = rioxarray.open_rasterio(orig_name, chunks='auto', lock=False)
#         xarr_lst.append(xarr)
#     xarr_out = xr.concat(xarr_lst, dim='year').mean('year')
#     xarr_out.rio.write_crs("epsg:4326", inplace=True)
#     xarr_out.rio.write_nodata(np.nan, inplace=True)
#     xarr_out.attrs = {}
#     out = xarr_out.rio.to_raster(
#         f"{ifile}mean0022.tif",
#         driver="COG",
#         num_threads="all_cpus",
#         BIGTIFF="IF_SAFER",
#         dtype="float32",
#         compress="lzw",
#     )


for iyr in range(2000, 2022):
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
            'globe_DEM_1km_mean.tif',
            f'NBAR_b1_monthly_1km_mean0022.tif',
            f'lst_Day_monthly_1km_mean0022_mean.tif',
        ],
        [
            f'NBAR_b2_monthly_1km_{iyr}.tif',
            'globe_DEM_1km_mean.tif',
            f'NBAR_b2_monthly_1km_mean0022.tif',
            f'lst_Day_monthly_1km_mean0022_mean.tif',
        ],
        [
            f'NBAR_b5_monthly_1km_{iyr}.tif',
            'globe_DEM_1km_mean.tif',
            f'NBAR_b5_monthly_1km_mean0022.tif',
            f'lst_Day_monthly_1km_mean0022_mean.tif',
        ],
        [
            f'NBAR_b6_monthly_1km_{iyr}.tif',
            'globe_DEM_1km_mean.tif',
            f'NBAR_b6_monthly_1km_mean0022.tif',
            f'lst_Day_monthly_1km_mean0022_mean.tif',
        ],
        [
            f'NBAR_b7_monthly_1km_{iyr}.tif',
            'globe_DEM_1km_mean.tif',
            f'NBAR_b7_monthly_1km_mean0022.tif',
            f'lst_Day_monthly_1km_mean0022_mean.tif',
        ],
        [
            f'lst_Night_monthly_1km_{iyr}.tif',
            'globe_DEM_1km_mean.tif',
            f'lst_Night_monthly_1km_mean0022.tif',
            f'lst_Day_monthly_1km_mean0022_mean.tif',
        ],
        [
            f'lst_Day_monthly_1km_{iyr}.tif',
            'globe_DEM_1km_mean.tif',
            f'lst_Day_monthly_1km_mean0022.tif',
            f'lst_Day_monthly_1km_mean0022_mean.tif',
        ],
    ]
    cut_band = 12
    mask_band = -1

    for ifile in range(len(in_files_all)):
        in_fname = 'merge_list.txt'
        with open(in_fname, 'w') as f:
            f.writelines("%s\n" % i for i in in_files_all[ifile])
        rt.build_stack_vrt(in_fname, f"{orig_name[ifile]}.vrt")


        # gap filling
        stt = time.time()
        in_file = f"{orig_name[ifile]}.vrt"
        out_name = f"{orig_name[ifile]}_filled"

        xarr0 = rioxarray.open_rasterio(in_file, chunks=(-1, CHUNK_SIZE, CHUNK_SIZE), lock=False)
        ds = xr.Dataset({'da': xarr0})
        ds.to_zarr(f"{in_file}.zarr", mode='w')

        xarr0 = xr.open_zarr(f"{in_file}.zarr")['da']
        print(xarr0.chunks)
        darr0 = da.overlap.overlap(
            xarr0.data, depth=(0, OVERLAP, OVERLAP), boundary="nearest"
        )
        print(darr0.chunks)
        out_chunks = xarr0.chunks

        darr_out = darr0.map_blocks(
            map_gap_fill,
            chunks=out_chunks,
            buffer=BUFFER,
            overlap=OVERLAP,
            mask_band=mask_band,
            meta=np.array((), dtype=np.float32),
        )
        xarr_out = xr.DataArray(darr_out, coords=xarr0.coords, dims=xarr0.dims)
        xarr_out = xarr_out[:cut_band, :, :]

        ds = xr.Dataset({'da': xarr_out})
        ds.to_zarr(f"{out_name}.zarr", mode='w')

        xarr_out = xr.open_zarr(f"{out_name}.zarr")['da']
        xarr_out.rio.write_crs("epsg:4326", inplace=True)
        xarr_out.rio.write_nodata(np.nan, inplace=True)
        xarr_out.attrs = {}

        out = xarr_out.rio.to_raster(
            f"{out_name}.tif",
            driver="COG",
            num_threads="all_cpus",
            BIGTIFF="IF_SAFER",
            dtype="float32",
            compress="lzw",
        )

        print(time.time()-stt)
