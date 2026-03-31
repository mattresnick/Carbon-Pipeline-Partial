import numpy as np
import os

import torch
from sklearn.preprocessing import MinMaxScaler

from ..utils import s3_read_write as s3rw
from ..models.CustomUNet import CustomUNet, CustomUNetDir

import xarray as xr
import xbatcher
import ray
import boto3
from rioxarray.merge import merge_arrays
import threading
import pandas as pd

@ray.remote(num_gpus=1)
class UNetModelPredictor:
    
    def __init__(
            self, 
            output_map_dir_uri,
            model_path,
            input_channels,
            patch_size,
            buffer
            ):
        
        self.output_map_dir_uri = output_map_dir_uri
        self.model_path = model_path
        self.input_channels = input_channels
        self.patch_size = patch_size
        self.buffer = buffer
        
        self.device = "cpu"
        if torch.cuda.is_available():
            self.device = "cuda:0"
        
        print (f'DEVICE: {self.device}')
        
        self.model = CustomUNetDir(self.input_channels, self.device)
        self.model.to(self.device)
        self.model.load_state_dict(torch.load(self.model_path))
        self.model.eval()
        
        # Transforms
        self.inv_sig = lambda x: np.log(x/(1-x))
        self.lon_sin = lambda l: np.sin(np.radians(l))

    def normalize_batch(self, batch_arr):
        scalers = []
        for i in range(len(batch_arr[0])):
            scaler = MinMaxScaler()
            shape = batch_arr[:,i].shape
            batch_arr[:,i] = scaler.fit_transform(batch_arr[:,i].reshape((-1,1))).reshape(shape)
            scalers.append(scaler)
        return batch_arr, scalers
    
    def format_batch(self, patchgen):
        arr_batch = []
        for patch in patchgen:
            arr_patch = []
            arr_patch.append(patch['lat'].values)
            arr_patch.append(self.lon_sin(patch['lon'].values))
            for k in patch.keys():
                if k not in ['lat', 'lon']:
                    arr_patch.append(patch[k].values)
            
            arr_patch = np.stack(arr_patch, axis=0)
            arr_batch.append(arr_patch)
        
        arr_batch = np.stack(arr_batch, axis=0)
        
        normed_batch, scalers = self.normalize_batch(arr_batch)
        n_patches, n_channels, p_size_x, p_size_y = normed_batch.shape
        
        inputs = torch.FloatTensor(normed_batch[:,:-1]).to(self.device)
        #inputs = inputs.reshape((1,8,self.patch_size,self.patch_size))
        
        labels = torch.FloatTensor(normed_batch[:,-1]).to(self.device)
        labels = labels.reshape((n_patches,1,p_size_x,p_size_y))
        
        return inputs, labels, scalers
    
    def format_latlon_str(self, lon, lat):
        lon = np.round(lon, 2)
        lat = np.round(lat, 2)
        if lon<0:
            lon_str='LONW{0:0>6}'.format(abs(lon))
        else:
            lon_str='LONE{0:0>6}'.format(abs(lon))
        
        if lat<0:
            lat_str='LATS{0:0>5}'.format(abs(lat))
        else:
            lat_str='LATN{0:0>5}'.format(abs(lat))
        
        tile_id = f'{lon_str}_{lat_str}'
        
        return tile_id
    
    def predict(self, xbatch):
        print ('predict')
        
        tile_id = self.format_latlon_str(lon=xbatch.coords['x'][0].data,
                                         lat=xbatch.coords['y'][0].data)
        filename = f'inference_{tile_id}.tif'
        
        mini_batch_gen = xbatcher.BatchGenerator(
            xbatch, 
            input_dims={'y': self.patch_size+2, 'x': self.patch_size+2},
            input_overlap={'y': self.buffer*3, 'x': self.buffer*3}
            )
        
        inputs, labels, scalers = self.format_batch(mini_batch_gen)
        
        #print (f'Input shape: {inputs.shape}')
        
        preds = self.model(inputs).cpu().detach().numpy()
        preds = self.inv_sig(preds)[:,:,self.buffer:-self.buffer,self.buffer:-self.buffer]
        #print (f'Output shape: {preds.shape}')
        
        results = []
        for ind, patch in enumerate(mini_batch_gen):
            new_coords = {'x':patch.coords['x'][self.buffer+1:-1-self.buffer],
                          'y':patch.coords['y'][self.buffer+1:-1-self.buffer]}
            ds = xr.DataArray(
                data=preds[ind],
                dims=['band', 'y', 'x'],
                coords=new_coords,
                attrs=patch.attrs)
            ds = ds.rio.write_crs('EPSG:4326')
            results.append(ds)
        
        final_raster = merge_arrays(results)
        final_raster.rio.to_raster(filename,
                                   driver='COG',
                                   tiled=True,
                                   compress='lzw',
                                   lock=threading.Lock()
                                   )
        s3_client = boto3.client('s3')
        
        bucket, key = s3rw.parse_uri(self.output_map_dir_uri)
        s3_client.upload_file(filename,
                              bucket,
                              key + filename)
        os.remove(filename)
        return filename





@ray.remote(num_cpus=1)
class CDModelPredictor:
    
    def __init__(
            self, 
            output_map_dir_uri,
            model_path,
            input_channels,
            patch_size,
            buffer
            ):
        
        self.output_map_dir_uri = output_map_dir_uri
        self.model_path = model_path
        self.input_channels = input_channels
        self.patch_size = patch_size
        self.buffer = buffer
        
        self.device = "cpu"
        if torch.cuda.is_available():
            self.device = "cuda:0"
        
        print (f'DEVICE: {self.device}')
        
        self.model = CustomUNetDir(self.input_channels, self.device)
        self.model.to(self.device)
        self.model.load_state_dict(torch.load(self.model_path))
        self.model.eval()
        
        # Transforms
        self.inv_sig = lambda x: np.log(x/(1-x))
        self.lon_sin = lambda l: np.sin(np.radians(l))

    def normalize_batch(self, batch_arr):
        scalers = []
        for i in range(len(batch_arr[0])):
            scaler = MinMaxScaler()
            shape = batch_arr[:,i].shape
            batch_arr[:,i] = scaler.fit_transform(batch_arr[:,i].reshape((-1,1))).reshape(shape)
            scalers.append(scaler)
        return batch_arr, scalers
    
    '''
    def predict_patches(self, patchgen):
        
        # Filter for activity
        
        all_preds = []
        
        for patch in patchgen:
            patch_shape = patch.shape
            
            flat_patch = patch.ravel()
            # Probably have to flatten patch and re-shape
            normed_batch, scalers = self.normalize_batch(flat_patch)
            
            normed_preds = []
            for pixel in patch:
                # Model prediction step (un-norm preds if needed and
                # double up nested appends)
                preds = self.model(normed_batch)
                all_preds.append(preds)
        
            # Un-normed preds if needed
            patch_preds = []
        
        return all_preds
    '''
    def slice_inputs(self, batchdf):
        # Return three dataframes, one with year1 data, one with year2 data, and an activity patch
        pass
    
    def create_pairs(self, batchdf):
        
        dupe_df, batchdf, activity_patch = self.slice_inputs(batchdf)
        
        dupe_df = dupe_df[self.data_names+['agb']]
        dupe_df = dupe_df.drop(['activity'], axis=1)
        
        rename_dict = {}
        for name in self.data_names:
            rename_dict[name] = f'{name}_2'
        rename_dict['agb'] = 'agb_2'
        
        dupe_df = dupe_df.rename(columns=rename_dict)
        
        # Add the new columns to self.tile_df
        batchdf = pd.concat([batchdf, dupe_df], axis=1).reindex(batchdf.index)
        
        # Create a separate agb_target column that is the difference between
        # agb and agb_2, and remove the originals
        batchdf['agb_target'] = batchdf['agb'] - batchdf['agb_2']
        batchdf = batchdf.drop(['agb', 'agb_2', 'activity'], axis=1)
        
        return batchdf, activity_patch
    
    def format_latlon_str(self, lon, lat):
        lon = np.round(lon, 2)
        lat = np.round(lat, 2)
        if lon<0:
            lon_str='LONW{0:0>6}'.format(abs(lon))
        else:
            lon_str='LONE{0:0>6}'.format(abs(lon))
        
        if lat<0:
            lat_str='LATS{0:0>5}'.format(abs(lat))
        else:
            lat_str='LATN{0:0>5}'.format(abs(lat))
        
        tile_id = f'{lon_str}_{lat_str}'
        
        return tile_id
    
    def predict(self, xbatch):
        print ('predict')
        
        
        xbatch, activity_patch = self.create_pairs(xbatch)
        
        tile_id = self.format_latlon_str(lon=xbatch.coords['x'][0].data,
                                         lat=xbatch.coords['y'][0].data)
        filename = f'inference_{tile_id}.tif'
        
        
        patch_shape = xbatch.shape
        
        flat_patch = xbatch.ravel()
        # Probably have to flatten patch and re-shape
        normed_batch, scalers = self.normalize_batch(flat_patch)
        
        normed_batch = normed_batch.reshape(patch_shape)
        
        normed_preds = []
        for pixel in normed_batch:
            pred = self.model(pixel)
            normed_preds.append(pred)
    
        normed_preds = normed_preds.reshape(patch_shape)
        
        # Filter for activity (Hadamadard product will yield only values
        # where activity is one)
        preds = normed_preds*activity_patch
        
        mini_batch_gen = xbatcher.BatchGenerator(
            xbatch, 
            input_dims={'y': self.patch_size, 'x': self.patch_size},
            )
        
        inputs, labels, scalers = self.format_batch(mini_batch_gen)
        
        #print (f'Input shape: {inputs.shape}')
        
        preds = self.model(inputs).cpu().detach().numpy()
        
        preds = ''
        preds = self.inv_sig(preds)[:,:,self.buffer:-self.buffer,self.buffer:-self.buffer]
        #print (f'Output shape: {preds.shape}')
        
        results = []
        for ind, patch in enumerate(mini_batch_gen):
            new_coords = {'x':patch.coords['x'][self.buffer+1:-1-self.buffer],
                          'y':patch.coords['y'][self.buffer+1:-1-self.buffer]}
            ds = xr.DataArray(
                data=preds[ind],
                dims=['band', 'y', 'x'],
                coords=new_coords,
                attrs=patch.attrs)
            ds = ds.rio.write_crs('EPSG:4326')
            results.append(ds)
        
        final_raster = merge_arrays(results)
        final_raster.rio.to_raster(filename,
                                   driver='COG',
                                   tiled=True,
                                   compress='lzw',
                                   lock=threading.Lock()
                                   )
        s3_client = boto3.client('s3')
        
        bucket, key = s3rw.parse_uri(self.output_map_dir_uri)
        s3_client.upload_file(filename,
                              bucket,
                              key + filename)
        os.remove(filename)
        return filename