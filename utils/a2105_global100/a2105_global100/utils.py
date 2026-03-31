import os

import dask
import dask.array as da
import dask.dataframe as dd
import dask_geopandas as dg
import numpy as np
import pandas as pd
import rioxarray
import xarray as xr
from osgeo import gdal, osr


def _bbox(coord_y, coord_x, chip_size=0):
    res_y = coord_y[1] - coord_y[0]
    res_x = coord_x[1] - coord_x[0]
    bound_y1 = coord_y[chip_size] - res_y / 2
    bound_y2 = coord_y[len(coord_y) - chip_size - 1] + res_y / 2
    bound_x1 = coord_x[chip_size] - res_x / 2
    bound_x2 = coord_x[len(coord_x) - chip_size - 1] + res_x / 2
    return bound_y1, bound_y2, bound_x1, bound_x2


def define_column_names(X_bands, width=1):
    if width == 1:
        X_cols = [f"{i}" for i in X_bands]
    else:
        X_cols = [f"{i}_{j}" for i in X_bands for j in range(width * width)]
    return X_cols


def raster_to_file(
    xarr,
    out_path="/tmp/tmp01.tif",
    dtype="float32",
    driver="COG",
    crs=None,
    nodata=None,
):
    if crs is not None:
        xarr.rio.write_crs(crs, inplace=True)
    if nodata is not None:
        xarr.rio.write_nodata(nodata, encoded=True, inplace=True)
    xarr.rio.to_raster(
        out_path,
        driver=driver,
        dtype=dtype,
        compress="lzw",
        predictor=2,
        num_threads="all_cpus",
        BIGTIFF="IF_SAFER",
    )


def raster_adding_yxgrid(
    xarr,
    y1,
    x1,
    block_info=None,
):
    # print(block_info)
    id_y = block_info[0]['array-location'][1]
    id_x = block_info[0]['array-location'][2]
    y1_sub = y1[id_y[0]:id_y[1]]
    x1_sub = x1[id_x[0]:id_x[1]]
    xv, yv = np.meshgrid(x1_sub, y1_sub)
    img_stack = np.concatenate([xarr, yv[None, :, :], xv[None, :, :]], axis=0)
    return img_stack


def raster_adding_ygrid(
    xarr,
    y1,
    block_info=None,
):
    id_y = block_info[0]['array-location'][1]
    id_x = block_info[0]['array-location'][2]
    y1_sub = y1[id_y[0]:id_y[1]]
    y1v = np.tile(y1_sub[:, None], [1, np.ptp(id_x)])[None, :, :]
    return y1v


def raster_adding_xgrid(
    xarr,
    x1,
    block_info=None,
):
    id_y = block_info[0]['array-location'][1]
    id_x = block_info[0]['array-location'][2]
    x1_sub = x1[id_x[0]:id_x[1]]
    x1v = np.tile(x1_sub[None, :], [np.ptp(id_y), 1])[None, :, :]
    return x1v


def map_gdf_to_raster(df, out_path, geotransform,
                      col_names=None, col_location=["y", "x"],
                      fill_value=np.nan, crs="EPSG:4326",
                      partition_info=None):
    if (geotransform[1] != 0) or (geotransform[3] != 0):
        raise ValueError("GeoTransform not appropriate for assigning coordinates.")
    loc_ltln = df[col_location].values
    rev_tfm = ~geotransform
    loc_idx = rev_tfm * [loc_ltln[:, 1], loc_ltln[:, 0]]
    df['col'] = loc_idx[0].astype(int)
    df['row'] = loc_idx[1].astype(int)
    df_unique = df.groupby(['col', 'row']).mean().reset_index()
    range_x0 = [df_unique['col'].min(), df_unique['col'].max() + 1]
    range_y0 = [df_unique['row'].min(), df_unique['row'].max() + 1]
    arr0 = np.full([len(col_names), range_y0[1]-range_y0[0], range_x0[1]-range_x0[0]], fill_value, dtype='float32')
    # for i in range(len(col_names)):
    #     arr0[i, df_unique['y'], df_unique['x']] = df_unique[col_names[i]].values
    arr0[:, df_unique['row']-range_y0[0], df_unique['col']-range_x0[0]] = df_unique[col_names].values.T
    x0, _ = geotransform * [np.arange(range_x0[0], range_x0[1]) + 0.5, 0.5]
    _, y0 = geotransform * [0.5, np.arange(range_y0[0], range_y0[1]) + 0.5]
    da0 = xr.DataArray(arr0, coords=[('band', col_names), ('y', y0), ('x', x0)], dims=('band', 'y', 'x'))
    out_name = f"{out_path}_{partition_info['number']}.tif"
    raster_to_file(da0, out_path=out_name, crs=crs, nodata=fill_value)
    return out_name


def raster_create_from_ddf_nochip(
        arr,
        ddf_name,
        col_names=None,
        col_location=("y", "x"),
        fill_value=np.nan,
):
    coord_y = arr[-2, :, 0]
    coord_x = arr[-1, 0, :]
    res_y = coord_y[1] - coord_y[0]
    res_x = coord_x[1] - coord_x[0]
    bound_y1, bound_y2, bound_x1, bound_x2 = _bbox(coord_y, coord_x, chip_size=0)

    if col_names is None:
        raise ValueError("Column names need to be predefined.")
    all_cols = col_names + col_location

    arr_new = np.full(
        (len(col_names), arr.shape[1], arr.shape[2]), fill_value, dtype=np.float32
    )

    ddf = dg.read_parquet(ddf_name)
    df = ddf.cx[
          min(bound_x1, bound_x2): max(bound_x1, bound_x2),
          min(bound_y1, bound_y2): max(bound_y1, bound_y2),
          ].compute()

    # df = dd.read_parquet(ddf_name, engine="pyarrow-dataset",
    #                      filters=[('x', '>=', min(bound_x1, bound_x2)),
    #                               ('x', '<', max(bound_x1, bound_x2)),
    #                               ('y', '>=', min(bound_y1, bound_y2)),
    #                               ('y', '<', max(bound_y1, bound_y2)), ],
    #                      columns=all_cols,
    #                      ).compute()
    # ddf = dd.read_parquet(ddf_name, engine='pyarrow')
    # gdf = ddf[
    #     (ddf.x >= min(bound_x1, bound_x2)) & (ddf.x < max(bound_x1, bound_x2)) &
    #     (ddf.y >= min(bound_y1, bound_y2)) & (ddf.y < max(bound_y1, bound_y2))
    # ].persist()
    # if len(gdf) > 0:
    #     df = gdf[all_cols]
    if len(df) > 0:
        id_y = (df[col_location[0]].values - bound_y1) // res_y
        id_x = (df[col_location[1]].values - bound_x1) // res_x
        idx = (id_y < arr.shape[1]) & (id_x < arr.shape[2])
        id_y_valid = id_y[idx]
        id_x_valid = id_x[idx]
        df_values = df[col_names].values[idx, :]
        if len(id_y_valid > 0):
            print(len(id_y_valid))
            arr_new[:, id_y_valid.astype(int), id_x_valid.astype(int)] = df_values.T

    # del arr
    # del df
    return arr_new


@dask.delayed
def raster_to_points_nochip(arr, col_names=None, valid_range=None, mask_band=0):
    sample = arr.reshape(arr.shape[0], -1).T
    if valid_range is None:
        valid_sample = sample[sample[:, mask_band], :]
    else:
        valid_sample = sample[
            (sample[:, mask_band] > valid_range[0])
            & (sample[:, mask_band] < valid_range[1]),
            :,
        ]
    if col_names is None:
        col_names = [f"b{i}" for i in range(sample.shape[1])]
    df = pd.DataFrame(valid_sample, columns=col_names)
    return df


class MapMosaic:
    def __init__(
            self, xarr0, keep_ltln=True, col_names=None, chip_size=0, chunk_size="auto"
    ):
        self.nband = xarr0.shape[0]
        self.xarr = xarr0
        self.crs = xarr0.rio.crs
        self.resolution = xarr0.rio.resolution()[::-1]  # pixel size: (y, x)
        self.col_names = col_names
        self.keep_ltln = keep_ltln
        self.chip_size = chip_size
        self.chunk_size = chunk_size
        self.width = self.chip_size * 2 + 1
        if keep_ltln:
            y1 = xarr0.y.values
            x1 = xarr0.x.values
            self.nband = self.nband + 2

            new_coords = [
                ('band', xarr0.band.values.tolist() + ['y_grid', 'x_grid']),
                ('y', xarr0.y.values),
                ('x', xarr0.x.values),
            ]
            self.xarr = self.raster_to_raster(raster_adding_yxgrid, y1, x1,
                                              drop_axis=[0],
                                              new_axis=[0],
                                              chunks=(self.nband, xarr0.chunks[1], xarr0.chunks[2]),
                                              coords=new_coords,
                                              )

            # new_coords = [
            #     ('band', ['y_grid']),
            #     ('y', xarr0.y.values),
            #     ('x', xarr0.x.values),
            # ]
            # xarr_y = self.raster_to_raster(raster_adding_ygrid, y1,
            #                                drop_axis=[0],
            #                                new_axis=[0],
            #                                coords=new_coords,
            #                                )
            # new_coords = [
            #     ('band', ['x_grid']),
            #     ('y', xarr0.y.values),
            #     ('x', xarr0.x.values),
            # ]
            # xarr_x = self.raster_to_raster(raster_adding_xgrid, x1,
            #                                drop_axis=[0],
            #                                new_axis=[0],
            #                                coords=new_coords,
            #                                )
            # self.xarr = xr.concat([xarr0, xarr_y, xarr_x], dim='band')

            # y1 = xr.DataArray(xarr0.y.values, dims='y').chunk(chunks={'y': self.chunk_size})
            # x1 = xr.DataArray(xarr0.x.values, dims='x').chunk(chunks={'x': self.chunk_size})
            # y2, x2 = xr.broadcast(y1, x1)
            # y2b = y2.expand_dims({"band": ["lat2d"]}, axis=0).chunk(chunks=(1, self.chunk_size, self.chunk_size))
            # x2b = x2.expand_dims({"band": ["lon2d"]}, axis=0).chunk(chunks=(1, self.chunk_size, self.chunk_size))
            # print(y2b)
            # y2b.to_netcdf('tmp_y2.nc')
            # x2b.to_netcdf('tmp_x2.nc')
            # y2b = xr.open_dataarray('tmp_y2.nc', chunks=(1, self.chunk_size, self.chunk_size))
            # x2b = xr.open_dataarray('tmp_x2.nc', chunks=(1, self.chunk_size, self.chunk_size))
            # # y2b = y2b.chunk(chunks=(1, self.chunk_size, self.chunk_size))
            # # x2b = x2b.chunk(chunks=(1, self.chunk_size, self.chunk_size))
            # self.xarr = xr.concat([xarr0, y2b, x2b], dim="band")

        if chunk_size is not None:
            self.xarr = self.xarr.chunk(
                chunks=(self.nband, self.chunk_size, self.chunk_size)
            )

    def get_default_col_names(self, target_cols=None, chip_target=False):
        all_bands = self.xarr.band.values
        if target_cols is not None:
            mask = np.isin(np.arange(len(all_bands)), target_cols)
            X_bands = all_bands[~mask]
            y_bands = all_bands[mask]
            X_cols = define_column_names(X_bands, width=self.width)
            if chip_target:
                y_cols = define_column_names(y_bands, width=self.width)
            else:
                y_cols = define_column_names(y_bands, width=1)
            print(f"X columns: {X_cols}")
            print(f"y columns: {y_cols}")
            self.col_names = X_cols + y_cols
        else:
            self.col_names = define_column_names(all_bands, width=self.width)
        # print(f"Output columns: {self.col_names}")
        return self.col_names

    def _get_overlapped_darr(self, chip_size=None):
        if chip_size is None:
            chip_size = self.chip_size
        darr = self.xarr.data
        if chip_size > 0:
            darr = da.overlap.overlap(
                darr, depth=(0, chip_size, chip_size), boundary="nearest"
            )
        print(darr)
        return darr

    def raster_to_ddf(self, func, col_names=None, meta=None, **kwargs):
        if col_names is None:
            col_names = self.col_names
        darr = self._get_overlapped_darr()
        tiles = darr.to_delayed().ravel()
        if meta is None:
            meta = dd.utils.make_meta([(col_i, np.float64) for col_i in col_names])
        results = [
            dd.from_delayed(func(tile, col_names=col_names, **kwargs), meta=meta)
            for tile in tiles
        ]
        ddf = dd.concat(results)
        return ddf

    def raster_to_raster(
            self,
            func,
            *args,
            chunks=None,
            drop_axis=[],
            new_axis=None,
            coords=None,
            dims=None,
            **kwargs,
    ):
        darr = self._get_overlapped_darr()
        darr_out = darr.map_blocks(
            func, *args, chunks=chunks, drop_axis=drop_axis, new_axis=new_axis, dtype='float32', **kwargs
        )
        if self.chip_size > 0:
            darr_out = da.overlap.trim_internal(
                darr_out, {0: 0, 1: self.chip_size, 2: self.chip_size}
            )

        if dims is None:
            dims = self.xarr.dims
        if coords is None:
            coords = self.xarr.coords
        xarr_out = xr.DataArray(darr_out, coords=coords, dims=dims)
        xarr_out.rio.write_crs(self.crs, inplace=True)
        return xarr_out


