# import modules   # add activity data to the training
import os
import pickle
import sys
import time
import glob

import dask.dataframe as dd
import pandas as pd
import numpy as np
import xarray as xr
import rioxarray
import tensorflow as tf
import urllib3
import learn2map.raster_tools as rt
from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler, PowerTransformer, QuantileTransformer
)
from sklearn.model_selection import (
    train_test_split,
)
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.append('/work/yy/code/a2105_global100')
from a2105_global100.ml_functions import (
    regression_tfrecord_from_df,
    load_tf,
    data_catest_prediction,
    data_train_lgbbc,
    data_train_lgb,
    data_train_rfbc,
    density_scatter_plot,
    residual_box_plot,
    residual2_box_plot,
    StackRegressor
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE


def build_vrt_mosaic(in_file, out_file):
    in_fname = 'merge_list.txt'
    with open(in_fname, 'w') as f:
        f.writelines("%s\n" % i for i in in_file)
    command = f'gdalbuildvrt -overwrite -input_file_list {in_fname} {out_file}'
    print(command)
    output = os.system(command)
    print(output)


start = time.time()
os.chdir("/work/yy/gedi_1km/new_dataset")
# os.chdir("F:\Projects\\a1902alostexture\global\gedi_1km\\input/new_dataset")
print(1)

#%% get vrt
yrs = list(range(2015, 2021))
for iyr in yrs:
    os.chdir("/work/yy/gedi_1km/new_dataset")

    out_file = f'X_data_{iyr}_plus_actv.vrt'
    in_file = [
        f'xlayers/ALOS_pct_{iyr}.tif',
        f'xlayers/ALOS_pct_{iyr}_idx.tif',
        f'xlayers/landsat8_1km_medi_{iyr}.tif',
        f'xlayers/landsat8_1km_q1q3_{iyr}.tif',
        f'xlayers/NBAR_1km_sw_b1_{iyr}.tif',
        f'xlayers/NBAR_1km_sw_b2_{iyr}.tif',
        f'xlayers/NBAR_1km_sw_b5_{iyr}.tif',
        # f'xlayers/NBAR_1km_sw_b6_{iyr}.tif',
        f'xlayers/NBAR_1km_sw_b7_{iyr}.tif',
        f'xlayers/NBAR_b1_1km_meanstd{iyr}.tif',
        f'xlayers/NBAR_b2_1km_meanstd{iyr}.tif',
        f'xlayers/NBAR_b5_1km_meanstd{iyr}.tif',
        # f'xlayers/NBAR_b6_1km_meanstd{iyr}.tif',
        f'xlayers/NBAR_b7_1km_meanstd{iyr}.tif',
        f'xlayers/NBAR_NDVI_1km_{iyr}.tif',
        f'xlayers/LST_Night_1kmsw{iyr}.tif',
        f'xlayers/LST_Night_1km_meanstd{iyr}.tif',
        f'xlayers/LST_Day_1km_sw{iyr}.tif',
        f'xlayers/LST_Day_1km_meanstd{iyr}.tif',
        f"xlayers/gfc_loss_{iyr}.tif",
        f"xlayers/mcd64a_1km_p_{iyr}.tif",
        f'gedi_1km_kmeans_121_mangrove.tif',
    ]
    in_fname = 'merge_list.txt'
    with open(in_fname, 'w') as f:
        f.writelines("%s\n" % i for i in in_file)
    rt.build_stack_vrt(in_fname, out_file)


iyr = 2014
out_file = f'X_data_{iyr}_plus_actv.vrt'
in_file = [
    f'xlayers/ALOS_pct_2015.tif',
    f'xlayers/ALOS_pct_2015_idx.tif',
    f'xlayers/landsat8_1km_medi_{iyr}.tif',
    f'xlayers/landsat8_1km_q1q3_{iyr}.tif',
    f'xlayers/NBAR_1km_sw_b1_{iyr}.tif',
    f'xlayers/NBAR_1km_sw_b2_{iyr}.tif',
    f'xlayers/NBAR_1km_sw_b5_{iyr}.tif',
    # f'xlayers/NBAR_1km_sw_b6_{iyr}.tif',
    f'xlayers/NBAR_1km_sw_b7_{iyr}.tif',
    f'xlayers/NBAR_b1_1km_meanstd{iyr}.tif',
    f'xlayers/NBAR_b2_1km_meanstd{iyr}.tif',
    f'xlayers/NBAR_b5_1km_meanstd{iyr}.tif',
    # f'xlayers/NBAR_b6_1km_meanstd{iyr}.tif',
    f'xlayers/NBAR_b7_1km_meanstd{iyr}.tif',
    f'xlayers/NBAR_NDVI_1km_{iyr}.tif',
    f'xlayers/LST_Night_1kmsw{iyr}.tif',
    f'xlayers/LST_Night_1km_meanstd{iyr}.tif',
    f'xlayers/LST_Day_1km_sw{iyr}.tif',
    f'xlayers/LST_Day_1km_meanstd{iyr}.tif',
    f"xlayers/gfc_loss_{iyr}.tif",
    f"xlayers/mcd64a_1km_p_{iyr}.tif",
    f'gedi_1km_kmeans_121_mangrove.tif',
]
in_fname = 'merge_list.txt'
with open(in_fname, 'w') as f:
    f.writelines("%s\n" % i for i in in_file)
rt.build_stack_vrt(in_fname, out_file)


iyr = 2021
out_file = f'X_data_{iyr}_plus_actv.vrt'
in_file = [
    f'xlayers/ALOS_pct_2020.tif',
    f'xlayers/ALOS_pct_2020_idx.tif',
    f'xlayers/landsat8_1km_medi_{iyr}.tif',
    f'xlayers/landsat8_1km_q1q3_{iyr}.tif',
    f'xlayers/NBAR_1km_sw_b1_{iyr}.tif',
    f'xlayers/NBAR_1km_sw_b2_{iyr}.tif',
    f'xlayers/NBAR_1km_sw_b5_{iyr}.tif',
    # f'xlayers/NBAR_1km_sw_b6_{iyr}.tif',
    f'xlayers/NBAR_1km_sw_b7_{iyr}.tif',
    f'xlayers/NBAR_b1_1km_meanstd{iyr}.tif',
    f'xlayers/NBAR_b2_1km_meanstd{iyr}.tif',
    f'xlayers/NBAR_b5_1km_meanstd{iyr}.tif',
    # f'xlayers/NBAR_b6_1km_meanstd{iyr}.tif',
    f'xlayers/NBAR_b7_1km_meanstd{iyr}.tif',
    f'xlayers/NBAR_NDVI_1km_{iyr}.tif',
    f'xlayers/LST_Night_1kmsw{iyr}.tif',
    f'xlayers/LST_Night_1km_meanstd{iyr}.tif',
    f'xlayers/LST_Day_1km_sw{iyr}.tif',
    f'xlayers/LST_Day_1km_meanstd{iyr}.tif',
    f"xlayers/gfc_loss_{iyr}.tif",
    f"xlayers/mcd64a_1km_p_{iyr}.tif",
    f'gedi_1km_kmeans_121_mangrove.tif',
]
in_fname = 'merge_list.txt'
with open(in_fname, 'w') as f:
    f.writelines("%s\n" % i for i in in_file)
rt.build_stack_vrt(in_fname, out_file)

print(1)


#%% extract training
fname = f'output/global_028_global_rs_agb_training_samples.pqt'
df0 = pd.read_parquet(fname).astype(float)

path_tif = f'X_data_{2019}_plus_actv.vrt'
dim0 = df0.shape[0]
print(df0.shape)
out_name = "output/global_033_global_rs_agb_training"
path_tfrecord_prefix = f"{out_name}/tfrecords_training"
os.makedirs(out_name, exist_ok=True)

pix_size = 0.009  # ~1000m resolution
offsets = 0.0000 + pix_size * np.array([0.01])
width = np.array([1])
bands = np.arange(47)

print(f"number of records: {dim0}")
nchunks = 250

k = 0
i_lst = np.linspace(0, dim0, nchunks, dtype=int).tolist()
Parallel(n_jobs=-1)(
    delayed(regression_tfrecord_from_df)(
        df0.iloc[i_lst[i]:i_lst[i + 1], :],
        path_tif,
        f"{path_tfrecord_prefix}_i{i_lst[i]}",
        bands=bands,
        x_cols="xvar",
        y_cols="yvar",
        response=['target',],
        loc=("y", "x"),
        offset=(-offsets[k], offsets[k]),
        blocksize=(width[k], width[k]),
        pix_size=pix_size,
        partition_info={'number': i},
    ) for i in tqdm(range(len(i_lst) - 1)))

print(time.time() - start)

path_tfrecord = f"{path_tfrecord_prefix}_i*.tfrecord"


def tf_to_csv(j, element, outname):
    arr = np.concatenate([element[1], element[0].reshape(element[1].shape[0], -1)], axis=1)
    col_names = ['target', ] + \
                [f'X{i}' for i in range(len(bands) + 2)]
    df1 = pd.DataFrame(arr, columns=col_names)
    df1.to_csv(f"{outname}_i{j}.csv")


k = 0
ds = load_tf(
    path_tfrecord,
    x_features="xvar",
    y_feature="yvar",
    x_width=(width[k], width[k], len(bands) + 2),
    y_width=(1,),
    # compression="ZLIB",
    compression="",
    n_jobs=-1
)
# list_n = Parallel(n_jobs=-1, prefer="threads")(
#     delayed(int)(1) for _ in tqdm(ds))
# print(f'number of records: {sum(list_n)}')

ds1 = ds.batch(177000).prefetch(AUTOTUNE)

Parallel(n_jobs=-1)(
    delayed(tf_to_csv)(
        ituple[0],
        ituple[1],
        f'{path_tfrecord_prefix}',
    ) for ituple in tqdm(enumerate(ds1.as_numpy_iterator()))
)



#%% train
print(0)
y_cat = ['target', ]
out_name = "output/global_033_kmeans_gedicesat2_noyx_0626"
path_tfrecord_prefix = f"output/global_033_global_rs_agb_training/tfrecords_training"
train_prefix = "output/global_033_kmeans_gedicesat2_noyx_0626"
os.makedirs(f"{train_prefix}/", exist_ok=True)

df = dd.read_csv(f"{path_tfrecord_prefix}_i*.csv").compute()

idx = df.loc[:, 'X46'] >= 0  # kmeans cluster

X = df.loc[:, 'X0':'X46'].values  # no yx locations
estimators = [
    ("scale", StandardScaler()),
    ("impute", SimpleImputer()),
    # ("pca", MiniBatchSparsePCA(n_jobs=-1)),
]
pipe0 = Pipeline(estimators)
pipe0.fit(X)
pickle.dump([pipe0, ], open(f"{train_prefix}_x_preprocessing_mdl.pkl", "wb"))
x_prep_lst = pickle.load(open(f"{train_prefix}_x_preprocessing_mdl.pkl", "rb"))
pipe0 = x_prep_lst[0]
X_new0 = pipe0.transform(X)
print(X.shape)

chunk_size = 1500
mask_band = 2
lc_band = 46
bands = np.arange(47)

path_tif = f'X_data_{2019}_plus_actv.vrt'

cases = [0, ]
for icase in cases[:1]:
    start = time.time()
    y = df.loc[:, [y_cat[icase]]].values

    X_new = X_new0[idx, :]
    y = y[idx, :]
    cluster = df.loc[:, 'X46'].values
    cluster = cluster[idx]

    model_lst = []
    k_lst = []
    y0_lst = []
    yhat_lst = []
    for k in range(121):
        out_prefix = f"{train_prefix}_model_{icase}_kmeans{k}"
        idx1 = cluster==k
        if np.sum(idx1) > 2000:
            print(f"cluster: {k}")
            model_regress, y0, yhat, X_train, y_train, X_test = \
                data_train_lgbbc(X_new[idx1,:], y[idx1,:], outname=f"{out_prefix}_{icase}")
            y0_lst.append(y0)
            yhat_lst.append(yhat)
            model_lst.append(model_regress)
            k_lst.append(k)
    y_test = np.concatenate(y0_lst, axis=0)
    y_pred = np.concatenate(yhat_lst, axis=0)

    for i in range(y_test.shape[1]):
        y0 = y_test[:, i]
        if isinstance(y0, pd.core.series.Series):
            y0 = y0.values
        r2, rmse = density_scatter_plot(
            y0[~np.isnan(y0)],
            y_pred[~np.isnan(y0), i],
            file_name=f"{train_prefix}_model_{icase}_kmeans_all_scatter_i{i}.png",
        )
        residual_box_plot(
            y0[~np.isnan(y0)],
            y_pred[~np.isnan(y0), i],
            outname=f"{train_prefix}_model_{icase}_kmeans_all_resid_i{i}.png",
            floating=False,
        )
        residual2_box_plot(
            y0[~np.isnan(y0)],
            y_pred[~np.isnan(y0), i],
            outname=f"{train_prefix}_model_{icase}_kmeans_all_resid2_i{i}.png",
            floating=False,
        )
    print(f'training done. time ({time.time()-start})')


    # predictions
    start = time.time()

    for iyr in range(2014, 2022):
        path_tif = f'X_data_{iyr}_plus_actv.vrt'
        da_mask = rioxarray.open_rasterio(path_tif, lock=False)
        ij_lst = [(i, j) for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))
                  for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))]
        print(ij_lst)

        out_prefix = f"{train_prefix}_model_{icase}_{iyr}/model_prediction"
        os.makedirs(f"{train_prefix}_model_{icase}_{iyr}", exist_ok=True)

        Parallel(n_jobs=60, )(
            delayed(data_catest_prediction)(
                ij,
                chunk_size,
                path_tif,
                x_prep_lst,
                k_lst,
                model_lst,
                bands=bands,
                mask_band=mask_band,
                lc_band=lc_band,
                nbands_out=1,
                patchsize=(1, 1),
                strides=(1, 1),
                yprep_model=None,
                withxy=False,
                # withxy=True,
                scale=1,
                out_type=np.float32,
                out_name=f"{out_prefix}"
            ) for ij in tqdm(ij_lst, desc='Main'))

        out_file = f"{train_prefix}_model_{icase}_{iyr}_prediction_mosaic.vrt"
        flist = f'{out_prefix}*.tif'
        in_files = glob.glob(flist)
        build_vrt_mosaic(in_files, out_file)

        cog_file = out_file.replace(".vrt", ".tif")
        cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
               f"-co PREDICTOR=2 -co NUM_THREADS=16"
        os.system(cmmd)

        print(f'prediction done. time ({time.time()-start})')

