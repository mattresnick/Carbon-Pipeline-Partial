# import modules
import os
import sys
import time
import random
import glob
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rioxarray
import tensorflow as tf
import tensorflow_addons as tfa
import urllib3
from joblib import Parallel, delayed
from tqdm import tqdm

# sys.path.append('a2105_global100')
sys.path.append('/data2/a2105_global100')
from a2105_global100.ml_functions import get_layers, load_tf_xxy, \
    write_tfdata_change, write_tfdata_nochange, DenseNet, \
    density_scatter_plot, residual_box_plot, residual2_box_plot, \
    cnn_change_prediction
from a2105_global100 import gedi_functions

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE
BATCH_SIZE = 256


def batch_normalize_x1(input, output):
    sample_mean = tf.constant(
        [
            [
                [
                    [
                        4.6418205e-02, 1.6195051e-01, 8.7572202e-02,          # l8 red/nir/swir2
                        1.3404459e-01,  4.0531594e-02, 5.4019067e+02,         # hh/hv/dem
                        1.5364012e-01, 1.6194092e-01,                         # pv nir/swir
                        1.45527076, 16.01359283,                              # lat/lon
                        4.6418205e-02, 1.6195051e-01, 8.7572202e-02,  # l8 red/nir/swir2
                        1.3404459e-01, 4.0531594e-02,                 # hh/hv
                        1.5364012e-01, 1.6194092e-01,  # pv nir/swir
                    ]
                ]
            ]
        ]
    )
    sample_std = tf.constant(
        [
            [
                [
                    [
                        3.5437502e-02, 1.0083786e-01, 6.3853748e-02,
                        9.6319959e-02, 2.8609153e-02, 3.7470444e+02,
                        8.2259081e-02, 6.7309268e-02,
                        21.18914223, 20.99400297,
                        3.5437502e-02, 1.0083786e-01, 6.3853748e-02,
                        9.6319959e-02, 2.8609153e-02,
                        8.2259081e-02, 6.7309268e-02,
                    ]
                ]
            ]
        ]
    )
    X = input["cnn_input"]
    X = (X - sample_mean) / sample_std
    X = tf.where(tf.math.is_nan(X), tf.zeros_like(X), X)
    input["cnn_input"] = X

    input["y0_input"] = tf.where(
        tf.math.is_nan(input["y0_input"]),
        tf.zeros_like(input["y0_input"]),
        input["y0_input"]
    )
    output["dy_output"] = tf.where(
        tf.math.is_nan(output["dy_output"]),
        tf.zeros_like(output["dy_output"]),
        output["dy_output"]
    )
    return input, output


def batch_normalize_x2(input, output):
    sample_mean = tf.constant(
        [
            [
                [
                    [
                        4.6418205e-02, 1.6195051e-01, 8.7572202e-02,          # l8 red/nir/swir2
                        1.3404459e-01,  4.0531594e-02, 5.4019067e+02,         # hh/hv/dem
                        1.5364012e-01, 1.6194092e-01,                         # pv nir/swir
                        1.45527076, 16.01359283,                              # lat/lon
                        4.6418205e-02, 1.6195051e-01, 8.7572202e-02,  # l8 red/nir/swir2
                        1.3404459e-01, 4.0531594e-02,                 # hh/hv
                    ]
                ]
            ]
        ]
    )
    sample_std = tf.constant(
        [
            [
                [
                    [
                        3.5437502e-02, 1.0083786e-01, 6.3853748e-02,
                        9.6319959e-02, 2.8609153e-02, 3.7470444e+02,
                        8.2259081e-02, 6.7309268e-02,
                        21.18914223, 20.99400297,
                        3.5437502e-02, 1.0083786e-01, 6.3853748e-02,
                        9.6319959e-02, 2.8609153e-02,
                    ]
                ]
            ]
        ]
    )
    X = input["cnn_input"]
    X = (X - sample_mean) / sample_std
    X = tf.where(tf.math.is_nan(X), tf.zeros_like(X), X)
    input["cnn_input"] = X

    input["y0_input"] = tf.where(
        tf.math.is_nan(input["y0_input"]),
        tf.zeros_like(input["y0_input"]),
        input["y0_input"]
    )
    output["dy_output"] = tf.where(
        tf.math.is_nan(output["dy_output"]),
        tf.zeros_like(output["dy_output"]),
        output["dy_output"]
    )
    return input, output


x2015_mean = np.array(
            [
                [
                    [
                        [
                            4.6418205e-02, 1.6195051e-01, 8.7572202e-02,  # l8 red/nir/swir2
                            1.3404459e-01, 4.0531594e-02, 5.4019067e+02,  # hh/hv/dem
                            1.5364012e-01, 1.6194092e-01,  # pv nir/swir
                            1.45527076, 16.01359283,  # lat/lon
                            4.6418205e-02, 1.6195051e-01, 8.7572202e-02,  # l8 red/nir/swir2
                            1.3404459e-01, 4.0531594e-02,  # hh/hv
                            1.5364012e-01, 1.6194092e-01,  # pv nir/swir
                        ]
                    ]
                ]
            ]
        )
x2015_std = np.array(
            [
                [
                    [
                        [
                            3.5437502e-02, 1.0083786e-01, 6.3853748e-02,
                            9.6319959e-02, 2.8609153e-02, 3.7470444e+02,
                            8.2259081e-02, 6.7309268e-02,
                            21.18914223, 20.99400297,
                            3.5437502e-02, 1.0083786e-01, 6.3853748e-02,
                            9.6319959e-02, 2.8609153e-02,
                            8.2259081e-02, 6.7309268e-02,
                        ]
                    ]
                ]
            ]
        )
x2010_mean = np.array(
            [
                [
                    [
                        [
                            4.6418205e-02, 1.6195051e-01, 8.7572202e-02,  # l8 red/nir/swir2
                            1.3404459e-01, 4.0531594e-02, 5.4019067e+02,  # hh/hv/dem
                            1.5364012e-01, 1.6194092e-01,  # pv nir/swir
                            1.45527076, 16.01359283,  # lat/lon
                            4.6418205e-02, 1.6195051e-01, 8.7572202e-02,  # l8 red/nir/swir2
                            1.3404459e-01, 4.0531594e-02,  # hh/hv
                        ]
                    ]
                ]
            ]
        )
x2010_std = np.array(
            [
                [
                    [
                        [
                            3.5437502e-02, 1.0083786e-01, 6.3853748e-02,
                            9.6319959e-02, 2.8609153e-02, 3.7470444e+02,
                            8.2259081e-02, 6.7309268e-02,
                            21.18914223, 20.99400297,
                            3.5437502e-02, 1.0083786e-01, 6.3853748e-02,
                            9.6319959e-02, 2.8609153e-02,
                        ]
                    ]
                ]
            ]
        )


class NormalizeX:
    def __init__(self, x_mean, x_std):
        self.x_mean = x_mean
        self.x_std = x_std

    def transform(self, X):
        X = (X - self.x_mean) / self.x_std
        X[np.isnan(X)] = 0
        return X


if __name__ == "__main__":
    start = time.time()
    os.chdir("/data2")  # input folder

    mask_file = f"output/cnn50m_africa_power_alos19new_n5/gedi006_2019_prediction_agb_v3_mask.tif"
    da0 = rioxarray.open_rasterio(mask_file, chunks=(-1, 3000, 3000))
    bands1 = [7, 8, 10, 0, 1, 6, 4, 5]  # l8 red/nir/swir2; hh/hv; srtm; pv nir/swir
    bands2 = [
        [7, 8, 10, 4, 5, 2, 3],  # l8 red/nir/swir2; hh/hv; pv nir/swir
        [0, 1, 3, 4, 5],  # l8 red/nir/swir2; hh/hv
    ]
    pix_size = 0.000449157642
    offsets = 0.00005 + pix_size * np.array([7.5])
    width = np.array([15])
    dn_structure = [
        (12, 18, 24),
    ]
    epochs = [100, ]
    res = [250, ]

    lat0 = [[-35, 38], [-35, 38], [-35, 38], [-5, 6], [-5, 6]]
    lon0 = [[-20, 52], [-20, 52], [-20, 52], [8, 30], [8, 30]]
    years = [2015, 2010]
    path_tif_1 = f"x_layers/xlyrs_50m_2019_v4_alosnewprobaxlc8.vrt"
    path_tif_2 = [
        "x_layers/xlyrs_50m_probaxlc8_2015_v3.vrt",
        "x_layers/xlyrs_50m_nbar_2010_v2.vrt",
    ]
    responses = ['z1', ]
    output_dir = f"output/gedi009_agb_prediction_powern5_change2010"
    train_dir = f"{output_dir}/train"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(train_dir, exist_ok=True)


    # sample_n = [800000, 820000, 840000, 500000, 520000]
    # df_lst = []
    # for i in range(len(sample_n)):
    #     df1 = gedi_functions.get_random_loc(lat0[i], lon0[i], mask_file, n1=sample_n[i])
    #     print(df1.shape)
    #     df_lst.append(df1)
    #     path_tfrecord_1 = f"{train_dir}/training_009_x2020_i{i}"
    #     X_1, y_1 = get_layers(path_tif_1, path_tfrecord_1, df1,
    #                           width[0], offsets[0], pix_size, bands1, responses,
    #                           locations=('y1', 'x1'), batch_size=50000, n_jobs=30)
    #     print(X_1.shape)
    #
    #     for iyr in range(1, 2):
    #         path_tfrecord_2 = f"{train_dir}/training_009_x{years[iyr]}_i{i}"
    #         X_2, y_2 = get_layers(path_tif_2[iyr], path_tfrecord_2, df1,
    #                               width[0], offsets[0], pix_size, bands2[iyr], responses,
    #                               locations=('y1', 'x1'), batch_size=50000, n_jobs=30)
    #
    #         n1 = np.sqrt(X_1.shape[0]).astype(int) // 1
    #         n2 = np.sqrt(X_1.shape[0]).astype(int) // 3
    #         print(f"Change N = {n1 * n2}")
    #         id1 = np.random.choice(X_1.shape[0], n1, replace=False)
    #         Parallel(n_jobs=30, prefer='threads')(
    #         # Parallel(n_jobs=-1)(
    #             delayed(write_tfdata_change)(
    #                 X_1, X_2[:,:,:,:-2], y_1, i_change,
    #                 np.random.choice(X_1.shape[0], n2, replace=False),
    #                 f"{train_dir}/training_009_X1X2y1_change{years[iyr]}_i{i}",
    #             ) for i_change in id1[:n1]
    #         )
    #         print(f"No Change N = {X_1.shape[0]}")
    #         write_tfdata_nochange(X_1, X_2[:, :, :, :-2], y_1, f"{train_dir}/training_009_X1X2y1_change{years[iyr]}_i{i}")
    #
    #     df_all = pd.concat(df_lst, ignore_index=True)
    #     df_all.to_csv(f"{train_dir}/training_009_change2020_locations2b_i{i}.csv")


    # # # train cnn
    output_dir = f"output/gedi009_agb_prediction_powern5_change2010"

    path_tif_0 = f"output/cnn50m_africa_power_alos19new_n5/gedi006_2019_prediction_agb_v3_mosaic.tif"
    path_tif_1 = f"x_layers/xlyrs_50m_2019_v4_alosnewprobaxlc8.vrt"
    path_tif_2 = [
        "x_layers/xlyrs_50m_probaxlc8_2015_v3.vrt",
        "x_layers/xlyrs_50m_nbar_2010_v2.vrt",
    ]

    batch_norm_lst = [batch_normalize_x1, batch_normalize_x2]
    for iyr in range(1, 2):
        batch_size = 256
        train_dir = f"{output_dir}/train"
        test_dir = f"{output_dir}/train/test"
        out_prefix = f"{output_dir}/trained_chang{years[iyr]}"
        fname = f"{out_prefix}_l1_model"
        # train_tfrecord = f"{train_dir}/training_009_X1X2y1_change{years[iyr]}*.tfrecord"
        # ds_train = load_tf_xxy(
        #     train_tfrecord,
        #     x1_features="cnn_input",
        #     x2_features="y0_input",
        #     y_feature="dy_output",
        #     x_width=(width[0], width[0], len(bands1)+2+len(bands2[iyr])),
        #     y_width=(len(responses),),
        #     compression="",
        #     n_jobs=-1
        # )
        # test_tfrecord = f"{test_dir}/training_009_X1X2y1_change{years[iyr]}*.tfrecord"
        # ds_test = load_tf_xxy(
        #     test_tfrecord,
        #     x1_features="cnn_input",
        #     x2_features="y0_input",
        #     y_feature="dy_output",
        #     x_width=(width[0], width[0], len(bands1)+2+len(bands2[iyr])),
        #     y_width=(len(responses),),
        #     compression="",
        #     n_jobs=-1
        # )
        # list_n = Parallel(n_jobs=-1, prefer="threads")(
        #     delayed(int)(1) for _ in tqdm(ds_train))
        # train_n = sum(list_n)
        # # train_n = 1234492
        # print(f'Train N = {train_n}')
        # list_n = Parallel(n_jobs=-1, prefer="threads")(
        #     delayed(int)(1) for _ in tqdm(ds_test))
        # test_n = sum(list_n)
        # # test_n = 1796
        # print(f'Test N = {test_n}')
        #
        # ds1 = (
        #     ds_train.repeat()
        #         .shuffle(300000)
        #         .batch(BATCH_SIZE, )
        #         .map(batch_norm_lst[iyr], num_parallel_calls=AUTOTUNE)
        #         .prefetch(AUTOTUNE)
        # )
        # ds2 = (
        #     ds_test
        #         .batch(BATCH_SIZE, )
        #         .map(batch_norm_lst[iyr], num_parallel_calls=AUTOTUNE)
        #         .prefetch(AUTOTUNE)
        # )
        #
        # k = 0
        # # strategy = tf.distribute.MirroredStrategy(devices=["/gpu:0", "/gpu:1", "/gpu:2", "/gpu:3"],
        # #                                           cross_device_ops=tf.distribute.HierarchicalCopyAllReduce()
        # #                                           )
        # strategy = tf.distribute.MirroredStrategy()
        # print("Number of devices: {}".format(strategy.num_replicas_in_sync))
        # with strategy.scope():
        #     if os.path.exists(fname):
        #         m = tf.keras.models.load_model(fname)
        #         print('Pretrained model loaded...')
        #     else:
        #         inputs = tf.keras.Input(batch_shape=(None, width[k], width[k], len(bands1)+2+len(bands2[iyr])),
        #                                 name='cnn_input')
        #         mlayer = DenseNet(
        #             num_layers_in_each_block=dn_structure[k],
        #             growth_rate=8,
        #             dropout_rate=0.2,
        #             weight_decay=1e-4,
        #             compression=0.5,
        #             bottleneck=True,
        #             include_top=False,
        #         )(inputs)
        #         m2 = tf.keras.layers.GlobalAveragePooling2D()(mlayer)
        #         inputs2 = tf.keras.Input(batch_shape=(None, 1), name='y0_input')
        #         m2 = tf.keras.layers.concatenate([m2, inputs2], axis=-1)
        #         m2 = tf.keras.layers.Dense(512)(m2)
        #         outputs = tf.keras.layers.Dense(1, name='dy_output')(m2)
        #         m = tf.keras.Model(inputs=[inputs, inputs2], outputs=outputs)
        #         m.compile(
        #             optimizer=tf.keras.optimizers.Adam(0.001),
        #             loss=tf.keras.losses.get("MeanSquaredError"),
        #             metrics=[tf.keras.metrics.get(metric)
        #                      for metric in ["MeanAbsoluteError", "RootMeanSquaredError"]],
        #         )
        #
        # m.summary()
        #
        # earlystop_callback = tf.keras.callbacks.EarlyStopping(
        #     monitor='val_loss', min_delta=0.01, verbose=1,
        #     patience=5, restore_best_weights=True)
        # tqdm_callback = tfa.callbacks.TQDMProgressBar()
        # history = m.fit(
        #     ds1,
        #     epochs=epochs[k],
        #     callbacks=[earlystop_callback, tqdm_callback],
        #     validation_data=ds2,
        #     steps_per_epoch=int(train_n / batch_size),
        #     validation_steps=int(test_n / batch_size),
        #     verbose=0,
        # )
        # m.save(fname)
        #
        # plt.figure(figsize=(6, 4))
        # plt.plot(history.history["loss"], label="Training")
        # plt.plot(history.history["val_loss"], label="Validation")
        # plt.xlabel("Epoch")
        # plt.ylabel("Loss")
        # plt.legend(loc="upper right")
        # plt.savefig(f"{out_prefix}_history.png", dpi=300, bbox_inches='tight')
        # plt.close()
        #
        # predictions = m.predict(ds2, verbose=1)
        # ylst = []
        # for element in ds2.as_numpy_iterator():
        # #    print(len(element))
        #     ylst.append(element[1]['dy_output'])
        # y_test = np.concatenate(ylst, axis=0)
        #
        # density_scatter_plot(y_test[~np.isnan(y_test)], predictions[~np.isnan(y_test)],
        #                      file_name=f"{out_prefix}_agbdiff_xyscatter.png")
        # residual_box_plot(y_test[~np.isnan(y_test)], predictions[~np.isnan(y_test)],
        #                   outname=f"{out_prefix}_agbdiff_residual.png")
        # residual2_box_plot(y_test[~np.isnan(y_test)], predictions[~np.isnan(y_test)],
        #                    outname=f"{out_prefix}_agbdiff_residual2.png")


        # # # predictions
        chunk_size = 1000
        out_prefix = f"{output_dir}/tiles/gedi009_agb_change2020to{years[iyr]}_prediction"
        out_file = f"{output_dir}/gedi009_agb_change2020to{years[iyr]}_prediction.vrt"
        os.makedirs(f"{output_dir}/tiles/", exist_ok=True)

        # strategy = tf.distribute.MirroredStrategy(devices=["/gpu:0", "/gpu:1", "/gpu:2", "/gpu:3"],
        #                                           cross_device_ops=tf.distribute.HierarchicalCopyAllReduce()
        #                                           )
        strategy = tf.distribute.MirroredStrategy()
        print("Number of devices: {}".format(strategy.num_replicas_in_sync))
        with strategy.scope():
            cnn_model = tf.keras.models.load_model(fname)
        mask_band = 5

        da_mask = rioxarray.open_rasterio(path_tif_1, lock=False)
        ij_lst = [(i, j) for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))
                  for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))]
        random.shuffle(ij_lst)
        print(ij_lst)

        norm_x2010 = NormalizeX(x2010_mean, x2010_std)
        # Parallel(n_jobs=-1, )(
        Parallel(n_jobs=15, prefer="threads")(
            delayed(cnn_change_prediction)(
                ij,
                chunk_size,
                path_tif_0,
                path_tif_1,
                path_tif_2[iyr],
                norm_x2010,
                cnn_model,
                bands1=bands1,
                bands2=bands2[iyr],
                mask_band=mask_band,
                nbands_out=1,
                patchsize=(width[0], width[0]),
                strides=(5, 5),
                scale=1,
                out_name=out_prefix
            ) for ij in tqdm(ij_lst))
        print(time.time() - start)

        flist = f'{out_prefix}*.tif'
        in_file = glob.glob(flist)
        gedi_functions.build_vrt_mosaic(in_file, out_file)

        cog_file = out_file.replace('.vrt', '.tif')
        cmmd = f"gdal_translate {out_file} {cog_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
               f"-co PREDICTOR=2 -co NUM_THREADS=16 -ot Int16"
        os.system(cmmd)


        region_names = ['NAmerica','SAmerica','Africa','Europe','Asia','Oceania']
        bounds = [
            '-180 86 -30 13',
            '-180 13 -30 -60',
            '-30 38 60 -60',
            '-30 86 60 10',
            '60 86 180 5',
            '60 5 180 -60',
        ]

        def clip_regions(i):
            reg_file = cog_file.replace(".tif", f"_{region_names[i]}.tif")
            cmmd = f"gdal_translate {cog_file} {reg_file} -of COG -co BIGTIFF=YES -co COMPRESS=DEFLATE " \
                   f"-co PREDICTOR=2 -co NUM_THREADS=16 -projwin {bounds[i]}"
            os.system(cmmd)

        Parallel(n_jobs=6, )(
            delayed(clip_regions)(
                i
            ) for i in tqdm(range(len(region_names)), desc='Main'))


        cmmd = f"aws s3 sync {output_dir} " \
               f"s3://access-jpl-xu-sagemaker-01/gedi_data/{output_dir}"
        os.system(cmmd)


