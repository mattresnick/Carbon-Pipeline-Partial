import os
import numpy as np
import rioxarray
import tensorflow as tf
import xarray as xr
import glob
import random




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

    X_lst = []
    y_lst = []
    for i in np.arange(df.shape[0]):
        dy0 = np.abs(da1y - y1.values[i]).min()
        dx0 = np.abs(da1x - x1.values[i]).min()
        if (dy0 > np.abs(pix_size) * 0.8) or (dx0 > np.abs(pix_size) * 0.8):
            continue
        else:
            id1y = np.abs(da1y - y_offset[i]).argmin()
            id1x = np.abs(da1x - x_offset[i]).argmin()
            id2y = id1y + y_width
            id2x = id1x + x_width
            id1y = max(0, id1y)
            id1x = max(0, id1x)
            id2y = min(da1y.shape[0], id2y)
            id2x = min(da1x.shape[0], id2x)
            img = da1.isel(y=slice(id1y, id2y), x=slice(id1x, id2x)).transpose("y", "x", "band").values
            xv, yv = np.meshgrid(da1x[slice(id1x, id2x)], da1y[slice(id1y, id2y)])
            img_stack = np.concatenate([img[:, :, bands], yv[:, :, None], xv[:, :, None]], axis=-1)
            # multi_array = np.zeros([y_width, x_width, nbands + 2], 'float32')
            multi_array = np.full([y_width, x_width, nbands + 2], np.nan, dtype='float32')
            multi_array[: img.shape[0], : img.shape[1], :] = img_stack
            X_lst.append(multi_array)
            y_lst.append(y_data[i, :])

    if path_tfrecord is None:
        return X_lst, y_lst
    else:
        if partition_info is not None:
            path_tfrecord = f"{path_tfrecord}_{partition_info['number']}.tfrecord"
        else:
            path_tfrecord = f"{path_tfrecord}_{np.random.randint(99999999)}.tfrecord"
        with tf.io.TFRecordWriter(path_tfrecord) as writer:
            for i in range(len(y_lst)):
                example = serialize_example(X_lst[i], y_lst[i], x_cols, y_cols)
                writer.write(example)
        return 0





def serialize_example(
        multi_array, response_data, x_cols="X", y_col="Y", ml_type="regression"
):
    """
    Function called in regression_tfrecord_from_df
    :param multi_array: image stack
    :param response_data: target/response variable(s)
    :param x_cols: name of x variables
    :param y_col: name of y variables
    :param ml_type: ML type (regression: floating target, classification: int target)
    :return:
    """
    features = {x_cols: _float_feature(multi_array.ravel())}
    if ml_type == "regression":
        features[y_col] = _float_feature(response_data.ravel())
    else:
        features[y_col] = _int64_feature(response_data.ravel())
    example_proto = tf.train.Example(features=tf.train.Features(feature=features))
    return example_proto.SerializeToString()


def _int64_feature(value):
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))


def _float_feature(value):
    return tf.train.Feature(float_list=tf.train.FloatList(value=value))



def load_tf(
        path_tfrecord,
        x_features="xvar",
        y_feature="yvar",
        x_width=(1, 1),
        y_width=(1,),
        compression="",
        n_jobs=-1,
):
    """
    load tfrecord files as TFRecordDataset
    :param path_tfrecord: path to the tfrecord file(s)
    :param x_features: name of x variables
    :param y_feature: name of y variables
    :param x_width: shape of x variables
    :param y_width: shape of y variables
    :param compression: compression type
    :return: parsed TFRecordDataset, number of records
    """

    feature_columns = {
        x_features: tf.io.FixedLenFeature(x_width, dtype=tf.float32),
        y_feature: tf.io.FixedLenFeature(y_width, dtype=tf.float32),
    }
    print(feature_columns)

    filenames = glob.glob(path_tfrecord)
    random.seed(7)
    random.shuffle(filenames)
    dataset = tf.data.TFRecordDataset(filenames, compression_type=compression, num_parallel_reads=n_jobs)
    # dataset = tf.data.Dataset.from_tensor_slices(filenames).interleave(
    #     lambda x: tf.data.TFRecordDataset(x, compression_type=compression),
    #     num_parallel_calls=n_jobs,
    # )
    parsed = dataset.map(
        lambda example: tf.io.parse_single_example(example, feature_columns),
        num_parallel_calls=n_jobs,
    )
    parsed = parsed.map(
        lambda example: (example.get(x_features), example.get(y_feature)),
        num_parallel_calls=n_jobs,
    )

    print('Parsed tfrecord dataset')
    return parsed