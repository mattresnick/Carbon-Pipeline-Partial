# Necessary Imports
import argparse
import os
import numpy as np
import scipy.ndimage as ndimage
import tensorflow as tf
from joblib import Parallel, delayed

AUTOTUNE = tf.data.experimental.AUTOTUNE
WIDTH = 15
XBAND = 10
Y_COL = ['rh2_mean', 'rh5_mean', 'rh10_mean', 'rh25_mean', 'rh50_mean', 'rh75_mean',
                'rh90_mean', 'rh95_mean', 'rh98_mean',
                'rh2_max', 'rh5_max', 'rh10_max', 'rh25_max', 'rh50_max', 'rh75_max',
                'rh90_max', 'rh95_max', 'rh98_max']
DN_LAYER = (12, 18, 24)


l2 = tf.keras.regularizers.l2


class ConvBlock(tf.keras.Model):
    """Convolutional Block consisting of (batchnorm->relu->conv).
  Arguments:
    num_filters: number of filters passed to a convolutional layer.
    data_format: "channels_first" or "channels_last"
    bottleneck: if True, then a 1x1 Conv is performed followed by 3x3 Conv.
    weight_decay: weight decay
    dropout_rate: dropout rate.
  """

    def __init__(
        self, num_filters, data_format, bottleneck, weight_decay=1e-4, dropout_rate=0.2
    ):
        super(ConvBlock, self).__init__()
        axis = -1 if data_format == "channels_last" else 1
        inter_filter = num_filters * 4
        self.bottleneck = bottleneck
        self.bn1 = tf.keras.layers.BatchNormalization(axis=axis)
        self.relu1 = tf.keras.layers.ReLU()
        self.dropout = tf.keras.layers.Dropout(dropout_rate)
        self.conv2 = tf.keras.layers.Conv2D(
            num_filters,
            3,
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
            kernel_regularizer=l2(weight_decay),
        )

        if self.bottleneck:
            self.conv1 = tf.keras.layers.Conv2D(
                inter_filter,
                1,
                padding="same",
                use_bias=False,
                kernel_initializer="he_normal",
                kernel_regularizer=l2(weight_decay),
            )
            self.bn2 = tf.keras.layers.BatchNormalization(axis=axis)
            self.relu2 = tf.keras.layers.ReLU()

    def call(self, x, training=True):
        output = self.bn1(x, training=training)
        output = self.relu1(output)
        if self.bottleneck:
            output = self.conv1(output)
            output = self.bn2(output, training=training)
            output = self.relu2(output)
        output = self.conv2(output)
        output = self.dropout(output, training=training)
        return output


class TransitionBlock(tf.keras.Model):
    """Transition Block to reduce the number of features.
  Arguments:
    num_filters: number of filters passed to a convolutional layer.
    data_format: "channels_first" or "channels_last"
    weight_decay: weight decay
    dropout_rate: dropout rate.
  """

    def __init__(self, num_filters, data_format, weight_decay=1e-4, dropout_rate=0):
        super(TransitionBlock, self).__init__()
        axis = -1 if data_format == "channels_last" else 1

        self.batchnorm = tf.keras.layers.BatchNormalization(axis=axis)
        self.conv = tf.keras.layers.Conv2D(
            num_filters,
            (1, 1),
            padding="same",
            use_bias=False,
            data_format=data_format,
            kernel_initializer="he_normal",
            kernel_regularizer=l2(weight_decay),
        )
        self.avg_pool = tf.keras.layers.AveragePooling2D(data_format=data_format)

    def call(self, x, training=True):
        output = self.batchnorm(x, training=training)
        output = self.conv(tf.nn.relu(output))
        output = self.avg_pool(output)
        return output


class DenseBlock(tf.keras.Model):
    """Dense Block.
  It consists of ConvBlocks where each block's output is concatenated
  with its input.
  Arguments:
    num_layers: Number of layers in each block.
    growth_rate: number of filters to add per conv block.
    data_format: "channels_first" or "channels_last"
    bottleneck: boolean, that decides which part of ConvBlock to call.
    weight_decay: weight decay
    dropout_rate: dropout rate.
  """

    def __init__(
        self,
        num_layers,
        growth_rate,
        data_format,
        bottleneck,
        weight_decay=1e-4,
        dropout_rate=0,
    ):
        super(DenseBlock, self).__init__()
        self.num_layers = num_layers
        self.axis = -1 if data_format == "channels_last" else 1

        self.blocks = []
        for _ in range(int(self.num_layers)):
            self.blocks.append(
                ConvBlock(
                    growth_rate, data_format, bottleneck, weight_decay, dropout_rate
                )
            )

    def call(self, x, training=True):
        for i in range(int(self.num_layers)):
            output = self.blocks[i](x, training=training)
            x = tf.concat([x, output], axis=self.axis)

        return x


class DenseNet(tf.keras.Model):
    """Creating the Densenet Architecture.
  Arguments:
    growth_rate: number of filters to add per conv block.
    output_classes: number of output classes.
    num_layers_in_each_block: number of layers in each block.
                              If -1, then we calculate this by (depth-3)/4.
                              If positive integer, then it is used as the
                                number of layers per block.
                              If list or tuple, then this list is used directly.
    data_format: "channels_first" or "channels_last"
    bottleneck: boolean, to decide which part of conv block to call.
    compression: reducing the number of inputs(filters) to the transition block.
    weight_decay: weight decay
    dropout_rate: dropout rate.
    pool_initial: If True add a 7x7 conv with stride 2 followed by 3x3 maxpool
                  else, do a 3x3 conv with stride 1.
    include_top: If true, GlobalAveragePooling Layer and Dense layer are
                 included.
  """

    def __init__(
        self,
        growth_rate=12,
        output_classes=1,
        num_layers_in_each_block=[4, 4, 4],
        data_format="channels_last",
        bottleneck=True,
        compression=0.5,
        weight_decay=1e-4,
        dropout_rate=0.2,
        pool_initial=False,
        include_top=True,
    ):
        super(DenseNet, self).__init__()
        self.growth_rate = growth_rate
        self.output_classes = output_classes
        self.num_layers_in_each_block = num_layers_in_each_block
        self.data_format = data_format
        self.bottleneck = bottleneck
        self.compression = compression
        self.weight_decay = weight_decay
        self.dropout_rate = dropout_rate
        self.pool_initial = pool_initial
        self.include_top = include_top

        axis = -1 if self.data_format == "channels_last" else 1
        self.num_of_blocks = len(num_layers_in_each_block)

        # setting the filters and stride of the initial covn layer.
        if self.pool_initial:
            init_filters = (7, 7)
            stride = (2, 2)
        else:
            init_filters = (3, 3)
            stride = (1, 1)

        self.num_filters = 2 * self.growth_rate

        # first conv and pool layer
        self.conv1 = tf.keras.layers.Conv2D(
            self.num_filters,
            init_filters,
            strides=stride,
            padding="same",
            use_bias=False,
            data_format=self.data_format,
            kernel_initializer="he_normal",
            kernel_regularizer=l2(self.weight_decay),
        )
        if self.pool_initial:
            self.pool1 = tf.keras.layers.MaxPooling2D(
                pool_size=(3, 3),
                strides=(2, 2),
                padding="same",
                data_format=self.data_format,
            )
            self.batchnorm1 = tf.keras.layers.BatchNormalization(axis=axis)

        self.batchnorm2 = tf.keras.layers.BatchNormalization(axis=axis)

        # calculating the number of filters after each block
        num_filters_after_each_block = [self.num_filters]
        for i in range(1, self.num_of_blocks):
            temp_num_filters = num_filters_after_each_block[i - 1] + (
                self.growth_rate * self.num_layers_in_each_block[i - 1]
            )
            # using compression to reduce the number of inputs to the
            # transition block
            temp_num_filters = int(temp_num_filters * compression)
            num_filters_after_each_block.append(temp_num_filters)

        # dense block initialization
        self.dense_blocks = []
        self.transition_blocks = []
        for i in range(self.num_of_blocks):
            self.dense_blocks.append(
                DenseBlock(
                    self.num_layers_in_each_block[i],
                    self.growth_rate,
                    self.data_format,
                    self.bottleneck,
                    self.weight_decay,
                    self.dropout_rate,
                )
            )
            if i + 1 < self.num_of_blocks:
                self.transition_blocks.append(
                    TransitionBlock(
                        num_filters_after_each_block[i + 1],
                        self.data_format,
                        self.weight_decay,
                        self.dropout_rate,
                    )
                )

        # last pooling and fc layer
        if self.include_top:
            self.last_pool = tf.keras.layers.GlobalAveragePooling2D(
                data_format=self.data_format
            )
            self.last_dense = tf.keras.layers.Dense(1024, activation="relu")
            self.last_dropout = tf.keras.layers.Dropout(self.dropout_rate)
            self.classifier = tf.keras.layers.Dense(self.output_classes)

    def call(self, x, training=True):
        output = self.conv1(x)

        if self.pool_initial:
            output = self.batchnorm1(output, training=training)
            output = tf.nn.relu(output)
            output = self.pool1(output)

        for i in range(self.num_of_blocks - 1):
            output = self.dense_blocks[i](output, training=training)
            output = self.transition_blocks[i](output, training=training)

        output = self.dense_blocks[self.num_of_blocks - 1](output, training=training)
        output = self.batchnorm2(output, training=training)
        output = tf.nn.relu(output)

        if self.include_top:
            output = self.last_pool(output)
            output = self.classifier(output)

        return output


def densenet_model(dn_structure, width, nbands_in, nbands_out):
    inputs = tf.keras.Input(batch_shape=(None, width, width, nbands_in))
    mlayer = DenseNet(
        num_layers_in_each_block=dn_structure,
        growth_rate=8,
        dropout_rate=0.2,
        weight_decay=1e-4,
        compression=0.5,
        bottleneck=True,
        include_top=False,
    )(inputs)
    m2 = tf.keras.layers.GlobalAveragePooling2D()(mlayer)
    m2 = tf.keras.layers.Dense(64)(m2)
    outputs = tf.keras.layers.Dense(nbands_out)(m2)
    m = tf.keras.Model(inputs, outputs)
    return m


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
    glob = tf.io.gfile.glob(path_tfrecord)
    dataset = tf.data.TFRecordDataset(glob, compression_type=compression, num_parallel_reads=n_jobs)
    feature_columns = {
        x_features: tf.io.FixedLenFeature(x_width, dtype=tf.float32),
        y_feature: tf.io.FixedLenFeature(y_width, dtype=tf.float32),
    }
    print(feature_columns)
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


def sample_normalize_xy(X, Y):
    sample_mean = tf.constant(
        [
            [
                [
                    4.6418205e-02, 1.6195051e-01, 8.7572202e-02,
                    1.3404459e-01, 4.0531594e-02, 5.4019067e+02,
                    1.5364012e-01, 1.6194092e-01,
                    1.45527076, 16.01359283
                ]
            ]
        ]
    )
    sample_std = tf.constant(
        [
            [
                [
                    3.5437502e-02, 1.0083786e-01, 6.3853748e-02,
                    9.6319959e-02, 2.8609153e-02, 3.7470444e+02,
                    8.2259081e-02, 6.7309268e-02,
                    21.18914223, 20.99400297
                ]
            ]
        ]
    )
    X = (X - sample_mean) / sample_std
    X = tf.where(tf.math.is_nan(X), tf.zeros_like(X), X)

    y_mean = tf.constant(
        [-3.7502663, -2.8419511, -1.9941893, -0.6060275, 1.1372564,
         3.4473672, 5.8165894, 7.119002, 8.298687, -2.789621,
         -1.868304, -0.93967277, 0.7211947, 3.2461333, 6.6754756,
         9.746811, 11.267772, 12.591354]
    )
    y_std = tf.constant(
        [0.6847215, 0.63653964, 0.7230444, 1.0795751, 1.8733281,
         3.0328674, 3.8487597, 4.1322875, 4.310326, 1.0997738,
         1.6690935, 2.226132, 3.1012874, 4.4880276, 6.0979066,
         7.0015607, 7.298829, 7.4801908]
    )
    Y = (Y - y_mean) / y_std
    # indices = tf.constant(list(range(0,7)) + list(range(11,18)))
    # Y = tf.gather(Y, indices)
    return X, Y


def random_rotate_image(image):
    image = ndimage.rotate(image, np.random.uniform(-90, 90), reshape=False)
    return image


def augment(image, label):
    # print(image.shape)
    image = tf.image.random_brightness(image, max_delta=0.5)
    image = tf.image.random_contrast(image, 0.5, 1.5)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_flip_left_right(image)
    image = tf.image.resize_with_crop_or_pad(image, 20, 20)
    im_shape = image.shape
    [image, ] = tf.py_function(random_rotate_image, [image], [tf.float32])
    image.set_shape(im_shape)
    image = tf.image.random_crop(image, size=[15, 15, 10])
    return image, label


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--epochs', type=int, default=36)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--model_dir', type=str)
    parser.add_argument('--train', type=str, default=os.environ.get('SM_CHANNEL_TRAIN'))
    parser.add_argument('--test', type=str, default=os.environ.get('SM_CHANNEL_TEST'))
    args, _ = parser.parse_known_args()

    epochs = args.epochs
    lr = args.learning_rate
    batch_size = args.batch_size
    model_dir = args.model_dir
    training_dir = args.train
    test_dir = args.test

    ds1 = load_tf(
        f"{training_dir}/gedi005_training_5*.tfrecord",
        x_features="xvar",
        y_feature="yvar",
        x_width=(WIDTH, WIDTH, XBAND),
        y_width=(len(Y_COL),),
        compression="ZLIB",
        n_jobs=AUTOTUNE,
    )
    # ds1b = load_tf(
    #     f"{training_dir}/gedi005_training_6*.tfrecord",
    #     x_features="xvar",
    #     y_feature="yvar",
    #     x_width=(WIDTH, WIDTH, XBAND),
    #     y_width=(len(Y_COL),),
    #     compression="ZLIB",
    #     n_jobs=AUTOTUNE,
    # )
    # ds1 = ds1a.concatenate(ds1b)

    list_n = Parallel(n_jobs=-1, prefer="threads")(
        delayed(int)(1) for _ in ds1)
    train_n = sum(list_n)
    # train_n = 9537213
    print("train_n = {}".format(train_n))
    ds1 = (
        ds1.repeat().shuffle(100000)
            .map(sample_normalize_xy, num_parallel_calls=AUTOTUNE)
            # .cache()
            .map(augment, num_parallel_calls=AUTOTUNE)
            .batch(batch_size, )
            .prefetch(AUTOTUNE)
    )

    dst = load_tf(
        f"{test_dir}/*.tfrecord",
        x_features="xvar",
        y_feature="yvar",
        x_width=(WIDTH, WIDTH, XBAND),
        y_width=(len(Y_COL),),
        compression="ZLIB",
        n_jobs=AUTOTUNE,
    )
    list_n = Parallel(n_jobs=-1, prefer="threads")(
        delayed(int)(1) for _ in dst)
    test_n = sum(list_n)
    # test_n = 39011
    print("test_n = {}".format(test_n))
    ds_test = (
        dst
            .map(sample_normalize_xy, num_parallel_calls=AUTOTUNE)
            .batch(batch_size, )
    )

    model = densenet_model(DN_LAYER, WIDTH, XBAND, len(Y_COL))
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss=tf.keras.losses.get("MeanAbsoluteError"),
                  metrics=[tf.keras.metrics.get("RootMeanSquaredError")])
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', min_delta=0.01,
        patience=1, restore_best_weights=True)
    model.fit(x=ds1,
              epochs=epochs,
              steps_per_epoch=int(train_n / batch_size),
              validation_data=ds_test,
              callbacks=[early_stop])

    # Storing model artifacts
    model.save(model_dir, 'my_model.h5')

