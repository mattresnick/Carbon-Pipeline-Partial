import numpy as np
import json
import pandas as pd
import os

import boto3
import joblib
import lightgbm as lgb
import sklearn.datasets
import sklearn.metrics
from sklearn.model_selection import train_test_split
import ray
from ray.tune.schedulers import ASHAScheduler
#from ray.train import CheckpointConfig
from ray.tune.integration.lightgbm import TuneReportCheckpointCallback
from ray.air.config import RunConfig, ScalingConfig
from ray.train.lightgbm import LightGBMTrainer
from osgeo import gdal

from ..utils import s3_read_write as s3rw

# Additional requirements: lightgbm, lightgbm-ray, fastparquet
# lightgbm_ray, tabulate

'''
Light GBM parameter tuning docs:
https://lightgbm.readthedocs.io/en/latest/Parameters-Tuning.html
Parameters docs:
https://lightgbm.readthedocs.io/en/stable/Parameters.html

Ray Train LightGBM docs:
https://docs.ray.io/en/latest/train/distributed-xgboost-lightgbm.html

Ray Tune LightGBM docs:
https://docs.ray.io/en/latest/tune/examples/lightgbm_example.html#tune-lightgbm-example

'''


CONFIG_PATH = "carbonpipeline/configs/training_config_change_detection_100m.json"



def dataset_reader(
        s3_uri,
        target_label,
        save_path,
        ):
    '''
    Parameters
    ----------
    s3_uri : str
        S3 URI of input file, or folder where input files are located if parquet.
    target_labels : list
        List of string labels in dataset for the training target values.
    save_path : str
        Path to S3 location for model file saves.

    Returns
    -------
    Pandas DataFrame of training data.
    '''
    
    # Download from S3 first, then read.
    s3_client = boto3.client('s3',region_name='us-west-2')
    bucket, key = s3rw.parse_uri(s3_uri)
    
    _, filename = os.path.split(key)
    local_filepath = f'{filename}'
    
    s3_client.download_file(bucket, key, local_filepath)
    df = pd.read_parquet(local_filepath)
    
    os.remove(local_filepath)
    
    data_labels = []
    for colname in df.columns:
        if colname != target_label:
            data_labels.append(colname)
    
    return df


def format_dataset(data, target_label, use_latlon):
    data_cols = [c for c in data.columns if c!= target_label]
    if not use_latlon:
        data_cols = [c for c in data_cols if c not in ['lat', 'lon']]
    
    lgb_dataset = lgb.Dataset(data[data_cols], 
                             label=data[target_label])
    
    return lgb_dataset

def grid_search(train_data, folds, early_stops, verbose):
    
    
    param_grid = {
        'num_leaves': [50],
        'min_child_samples': [20],
    }

    
    
    best_score = float('inf')
    best_params = None
    
    for num_leaves in param_grid['num_leaves']:
        for min_child_samples in param_grid['min_child_samples']:
            params = {
                'objective': 'regression',
                'metric': 'mse',
                'num_leaves': num_leaves,
                'learning_rate': 0.1,
                'n_estimators': 600,
                'min_child_samples': min_child_samples,
                'subsample': 0.8,
                'colsample_bytree': 0.8
            }
            cv_results = lgb.cv(
                params, 
                train_data, 
                nfold=folds, 
                early_stopping_rounds=early_stops, 
                verbose_eval=verbose
                )
            mean_score = np.mean(cv_results['l2-mean'])
            if mean_score < best_score:
                best_score = mean_score
                best_params = params
    
    return best_params


def save_model(model, tile_name, save_path):
    filename =f'{tile_name}_model.pkl'
    joblib.dump(model, filename)
    
    s3_client = boto3.client('s3', region_name='us-west-2')
    s3_client.upload_file(
        filename, 
        'ctrees-carbon-product',
        os.path.join(save_path, filename)
        )
    os.remove(filename)


def train_tile(tile_name, data_args_dict, use_latlon=False):
    # --------------- #
    tune_run_name='cd_tune_run'
    data_df = dataset_reader(**data_args_dict)
    
    data, t_data= train_test_split(data_df, test_size=0.1, random_state=42)
    
    # --------------- #
    
    train_data = format_dataset(data, data_args_dict['target_label'], use_latlon)
    test_data = format_dataset(t_data, data_args_dict['target_label'], use_latlon)
    
    best_params = grid_search(
        train_data, 
        folds=5, 
        early_stops=10, 
        verbose=False
        )
    
    best_model = lgb.train(
        best_params, 
        train_data, 
        num_boost_round=100, 
        valid_sets=[test_data]
        )
    
    save_model(best_model, tile_name, data_args_dict['save_path'])
    

def tile_inference(vrt_uri_path, model_uri_path, tile_name):
    # Load data from vrts corresponding to input tile for given years
    
    # Format data into flat format
    
    # Load model
    
    # Predict with loaded model
    # y_pred = model.predict(data[col_names])
    
    # Reshape predictions back into tile shape
    
    # Multiply by activity layer (invert values if needed) to filter out correct activity
    
    # Write tile data out to raster in S3
    
    pass


'''
def save_model_tester(model_path, best_score, data_args_dict):
    data, target = dataset_reader(**data_args_dict)
    train_x, test_x, train_y, test_y = train_test_split(data, target, test_size=0.1)
    
    bst = lgb.Booster(model_file=f'{model_path}\\model')
    preds = bst.predict(test_x)
    #pred_labels = np.rint(preds)
    
    loaded_score = sklearn.metrics.mean_squared_error(test_y, preds)
    
    print (f'Best eval score during experimentation: {best_score}')
    print (f'Best eval from loaded model: {loaded_score}')
'''


if __name__ == "__main__":
    
    ray.init()
    gdal.UseExceptions()
    
    with open(CONFIG_PATH,'r') as f:
        cf = json.load(f)
    
    data_uri = cf['baseURI']
    
    data_args_dict = {
        's3_uri':data_uri,
        'target_label':cf['targetName'],
        'save_path':'ModelCheckpoints/ChangeDetection/100m/LGB-5deg_tiles'
        }
    
    
    # Remove and add loop for complete run.
    test_filename = 'tile_1728_LONW065_LATN00.parquet'
    fpath = f'{data_uri}/{test_filename}'
    data_args_dict = {
        's3_uri':fpath,
        'target_label':cf['targetName'],
        'save_path':'ChangeDetection/100m/LGB-5deg_tiles'
        }
    
    name, _ = os.path.splitext(test_filename)
    
    train_tile(data_args_dict=data_args_dict, tile_name=name)
    #= train_one_region(data_args_dict=data_args_dict, tile_name=name)
    
    
    '''
    best = results.get_best_result()
    best_config = best.config
    best_checkpoint = best.checkpoint
    print (best_checkpoint.path)
    
    save_model_tester(best_checkpoint.path, best.metrics['eval-l2'])
    '''
    
    
    
    '''
    flist = s3rw.s3_listdir(
        s3_uri = data_uri,
        ext_filter='.parquet',
        return_format='basenames',
        )
    flist = [f'{data_uri}/{f}' for f in flist]
    
    for fpath in flist:
        fname = os.path.basename(fpath) 
        name, _ = os.path.splitext(fname)
        
        data_args_dict = {
            's3_uri':fpath,
            'target_label':cf['targetName'],
            }
        
        results = train_one_region(data_args_dict, tile_name = name)
        
        best = results.get_best_result()
        best_config = best.config
        best_checkpoint = best.checkpoint
        print (best_checkpoint.path)
        
        save_model_tester(best_checkpoint.path, best.metrics['eval-l2'])
    '''
    
    
    
    
    
    

    
