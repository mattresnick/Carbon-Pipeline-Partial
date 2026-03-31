import numpy as np

import lightgbm as lgb
import sklearn.datasets
import sklearn.metrics
from sklearn.model_selection import train_test_split
from ray import train, tune
from ray.tune.schedulers import ASHAScheduler
from ray.tune.integration.lightgbm import TuneReportCheckpointCallback, TuneReportCallback
from ray.air.config import RunConfig, ScalingConfig
from ray.train.lightgbm import LightGBMTrainer
from ray.data import from_pandas
from ray.tune import Callback

from .lib import s3_read_write as s3rw
from ..input_preprocessing import input_preprocessing as preproc

# Additional requirements: lightgbm, lightgbm-ray, fastparquet


class CustomCallback(Callback):
    def on_trial_result(self, iteration, trials, trial, result, **info):
        print(f"Got result: {result}")


def dataset_reader(
        s3_uri,
        data_labels,
        target_labels,
        er_label_code=None,
        file_type='parquet',
        return_type='ray',
        ):
    '''
    Reads in a flat (i.e. one sample per row) dataset from file(s) in S3 and 
    returns the data as a python object.
    
    Parameters
    ----------
    s3_uri : str
        S3 URI of input file, or folder where input files are located if parquet.
    data_labels : list
        List of string labels in dataset for the training data.
    target_labels : list
        List of string labels in dataset for the training target values.
    er_label_code : tuple, optional
        Tuple of ecoregion (label, code), where label is the string label in the
        dataset and code is in the integer ecoregion code. The default is None.
    file_type : str, optional
        Input file type. Can be one of 'parquet', 'pq', or 'csv'. 
        The default is 'parquet'.
    return_type : str, optional
        Format the data should be returned as. Can be 'ray', 'pandas', or 'numpy'.
        The default is 'ray'.

    Returns
    -------
    Ray data object, pandas DataFrame, or tuple of numpy ndarrays

    '''
    
    assert file_type in ['parquet', 'pq', 'csv']
    assert return_type in ['ray', 'df', 'pandas', 'pd', 'numpy', 'np']
    
    # Read data from S3.
    if file_type in ['parquet', 'pq']:
        df = s3rw.parquet_dataset_from_s3(s3_uri)
    elif file_type=='csv':
        df = s3rw.csv_dataset_from_s3(s3_uri)
    
    # Extract one ecoregion, if provided.
    if er_label_code is not None:
        df = df.loc[df[er_label_code[0]] == er_label_code[1]]
    
    # Preprocessing.
    preprocessor = preproc.DfPreprocessingToDf(
        norm_type='standardscaler',
        target_labels=target_labels,
        )
    df = df[data_labels+target_labels]
    df = preprocessor.format_input_preproc(df)
    
    # Return data in correct format.
    if return_type=='ray':
        return from_pandas(df)
    elif return_type in ['df', 'pandas', 'pd']:
        return df
    elif return_type in ['numpy', 'np']:
        data = df[data_labels].to_numpy()
        targets = df[target_labels].to_numpy()
        return data, targets


def trainable_manual(config, data_args_dict):
    
    data, target = dataset_reader(**data_args_dict)
    
    train_x, test_x, train_y, test_y = train_test_split(data, target, test_size=0.1)
    
    train_set = lgb.Dataset(train_x, label=train_y)
    test_set = lgb.Dataset(test_x, label=test_y)
    
    gbm = lgb.train(
        **config,
        train_set=train_set,
        valid_sets=[test_set],
        valid_names=["eval"],
        verbose_eval=False,
        callbacks=[
            TuneReportCheckpointCallback(
                {
                    "regression_error": "eval-regression_error",
                    "regression_logloss": "eval-regression_logloss",
                }
            )
        ],
        
    )
    
    preds = gbm.predict(test_x)
    pred_labels = np.rint(preds)
    
    train.report(
        {
            "mean_accuracy": sklearn.metrics.accuracy_score(test_y, pred_labels),
            "done": True,
        }
    )

    
def train_one_region(data_args_dict):

    tune_run_name='one_region_fixed_run'
    ray_data_all = dataset_reader(**data_args_dict)
    train_data, test_data = ray_data_all.train_test_split(test_size=0.1)

    tune_config = tune.TuneConfig(
                    metric="train-l2",
                    mode="min",
                    scheduler=ASHAScheduler(),
                    num_samples=1,
                    )
    
    scaling_config = ScalingConfig(
                        num_workers=1,
                        #num_workers=tune.grid_search([2, 4]),
                        use_gpu=True,
                        resources_per_worker={
                            "CPU": 1,
                            #"CPU": tune.grid_search([1, 2]),
                            },
                        )
    
    params = {
        "valid_sets":[test_data],
        "valid_names":["eval"],
        "objective": "regression",
        "metric": "mse",
        "verbose": -1,
        "boosting_type": tune.grid_search(["gbdt", "dart"]),
        "num_leaves": tune.randint(10, 100),
        "learning_rate": tune.loguniform(1e-4, 1e-1),
        #"max_depth": tune.randint(1, 12),
        "callbacks":[
            TuneReportCheckpointCallback(
                metrics={"train-l2": "train-l2",
                          "eval-l2": "eval-l2",},
                filename = 'chkpt.mdl'
            )
        ]
    }
    
    checkpoint_config=train.CheckpointConfig(num_to_keep=2,
                                             checkpoint_frequency=10, 
                                             checkpoint_at_end=True,
                                             checkpoint_score_attribute='eval-l2',
                                             checkpoint_score_order='min')
    
    
    run_config = RunConfig(name=tune_run_name,
                           checkpoint_config = checkpoint_config,
                           storage_path='C:\\Users\\Matt\\ray_results\\',
                           #callbacks=[CustomCallback()],
                           # callbacks=[
                           #     TuneReportCheckpointCallback(
                           #         metrics={"train-l2": "train-l2",
                           #                  "eval-l2": "eval-l2",}
                           #         )
                           #     ],
                            #storage_path="s3://bucket-name/sub-path/",
                            )
    
    
    trainable = LightGBMTrainer(
                    label_column='RH98',
                    params={},
                    scaling_config=None,
                    datasets={"train": train_data, 'eval':test_data},
                    run_config = run_config,
                    )
    
    
    tuner = tune.Tuner(
        trainable = trainable,
        tune_config = tune_config,
        param_space= {
            "scaling_config": scaling_config,
            "params": params,
            "num_boost_round": tune.grid_search([1000,]),
        },
        run_config = run_config
        )
    results = tuner.fit()
    
    return results


def train_one_region_consolidated(master_config,
                                  train_data, 
                                  test_data,
                                  label_column,
                                  boost_rounds):
    
    
    tune_config = tune.TuneConfig(**master_config['tune_config'])
    scaling_config = ScalingConfig(**master_config['scaling_config'])
    checkpoint_config=train.CheckpointConfig(**master_config['checkpoint_config'])
    
    run_config = RunConfig(checkpoint_config = checkpoint_config,
                           **master_config['run_config'])
    
    params = master_config['params']
    
    trainable = LightGBMTrainer(
                    label_column=label_column,
                    params={},
                    scaling_config=None,
                    datasets={"train": train_data, 
                              'eval':test_data},
                    run_config = run_config,
                    )
    
    
    tuner = tune.Tuner(
        trainable = trainable,
        tune_config = tune_config,
        param_space= {
            "scaling_config": scaling_config,
            "params": params,
            "num_boost_round": boost_rounds,
        },
        run_config = run_config
        )
    results = tuner.fit()
    
    return results


def save_model_tester(model_path, best_score, data_args_dict):
    data, target = dataset_reader(**data_args_dict)
    train_x, test_x, train_y, test_y = train_test_split(data, target, test_size=0.1)
    
    bst = lgb.Booster(model_file=f'{model_path}\\model')
    preds = bst.predict(test_x)
    #pred_labels = np.rint(preds)
    
    loaded_score = sklearn.metrics.mean_squared_error(test_y, preds)
    
    print (f'Best eval score during experimentation: {best_score}')
    print (f'Best eval from loaded model: {loaded_score}')

    
