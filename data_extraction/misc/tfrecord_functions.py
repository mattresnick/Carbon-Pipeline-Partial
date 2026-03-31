import os
import numpy as np

import rioxarray
import tensorflow as tf
import xarray as xr

from .lib.s3_read_write import write_parquet_s3


def regression_tfrecord_from_df(
        df,
        path_tif,
        path_tfrecord=None,
        bands=[3, 4, 6, 7],
        x_cols="xvar",
        y_cols="yvar",
        response=["NA"],
        loc=("Y", "X"),
        offset=(0, 0),
        blocksize=(1, 1),
        pix_size=0.0009,
        partition_info=None,
):
    """
    Extract the image stack for training data
    :param df: dataframe containing training target variable(s) with location info
    :param path_tif: input raster file containing all bands as X layers
    :param path_tfrecord: output training file (in tfrecord)
    :param bands: selected bands as X layers
    :param x_cols: name of x variables
    :param y_cols: name of y variables
    :param response: selected column(s) in the input df as target variable(s)
    :param loc: Location columns (Y and X coordinates) in the input df
    :param offset: offset to the center location
    :param blocksize: number of pixels (in Y and X) to include as an image stack
    :return: None (all records saved in path_tfrecord)
    """
    y1 = df[loc[0]]  # loc[0]: y or lat
    x1 = df[loc[1]]  # loc[1]: x or lon
    if response == ["NA"]:
        y_data = np.full([y1.shape[0], 1], np.nan)
    else:
        y_data = df[response].values
    
    y_width = blocksize[0]
    x_width = blocksize[1]
    y_offset = y1.values - offset[0]
    x_offset = x1.values - offset[1]
    
    if os.path.splitext(path_tif)[1] == '.tif':
        da1 = rioxarray.open_rasterio(path_tif, lock=False)
    elif os.path.splitext(path_tif)[1] == '.zarr':
        da1 = xr.open_zarr(path_tif)['da']
    else:
        raise ValueError('File not supported')
    
    da1y = da1.y.values
    da1x = da1.x.values
    nbands = len(bands)
    
    # Define dictionary to contain result data.
    data_dict = {f'X{i}':[] for i in range(nbands+2)}
    for r in response:
        data_dict[r] = []
    
    X_lst = []
    y_lst = []
    for i in np.arange(df.shape[0]):
        print ('\r{:100}'.format(f'{i+1}/{df.shape[0]}'),end='')
        
        dy0 = np.abs(da1y - y1.values[i]).min()
        dx0 = np.abs(da1x - x1.values[i]).min()
        if (dy0 > np.abs(pix_size) * 0.8) or (dx0 > np.abs(pix_size) * 0.8):
            continue
        else:
            id1y = np.abs(da1y - y_offset[i]).argmin()
            id1x = np.abs(da1x - x_offset[i]).argmin()
            id2y = id1y + y_width
            id2x = id1x + x_width
            
            id1y, id1x  = max(0, id1y), max(0, id1x)
            id2y, id2x = min(da1y.shape[0], id2y), min(da1x.shape[0], id2x)
            
            img = da1.isel(y=slice(id1y, id2y), x=slice(id1x, id2x)).transpose("y", "x", "band")
            img = img.values
            
            xv, yv = np.meshgrid(da1x[slice(id1x, id2x)], da1y[slice(id1y, id2y)])
            img_stack = np.concatenate([img[:, :, bands], yv[:, :, None], xv[:, :, None]], axis=-1)
            
            multi_array = np.full([y_width, x_width, nbands + 2], np.nan, dtype='float32')
            multi_array[: img.shape[0], : img.shape[1], :] = img_stack
            
            X_lst.append(multi_array)
            y_lst.append(y_data[i, :])
            
            # Populate data dictionary X values.
            for outer in multi_array:
                for inner in outer:
                    for ind, val in enumerate(inner):
                        data_dict[f'X{ind}'].append(val)
            
            # Populate Y values.
            for ind, name in enumerate(response):
                data_dict[name].append(y_data[i][ind])

    if path_tfrecord is None:
        return X_lst, y_lst, data_dict, xv
    else:
        write_parquet_s3(data_dict=data_dict, 
                         s3_uri=path_tfrecord, 
                         write_info='tfrecord extraction',
                         source_path=path_tif)



