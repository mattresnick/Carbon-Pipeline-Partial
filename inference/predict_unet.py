import numpy as np
import os

from ..utils import s3_read_write as s3rw
from . import UNetModelPredictor

import rioxarray
import xarray as xr
import xbatcher
from ray.util.actor_pool import ActorPool
import ray


def predictor(actor, batch):
    return actor.predict.remote(batch)

def predict_all(in_data, write_dir):
    arg_dict = {
        'output_map_dir_uri':write_dir,
        'model_path':MODEL_PATH,
        'input_channels':INPUT_CHANNELS,
        'patch_size':PATCH_SIZE,
        'buffer':BUFFER
        }
    
    b_actors = [UNetModelPredictor.remote(**arg_dict) for _ in range(N_ACTORS)]
    act_pool = ActorPool(b_actors)
    batch_generator = xbatcher.BatchGenerator(
        in_data,
        input_dims={'x':BATCH_SIZE, 'y':BATCH_SIZE},
        input_overlap={'y': BUFFER*4, 'x': BUFFER*4},
        preload_batch=False
        )
    
    print (f'Num batches: {len(batch_generator)}')
    result = act_pool.map_unordered(predictor, batch_generator)
    
    for r in result: print (r)

def get_data(read_dir, band_inds=None):
    
    if band_inds is None:
        band_inds = [1,2,3,4,6,7,14]
        
    form_band_inds = [f'band_{b}' for b in band_inds]
    
    gdata = rioxarray.open_rasterio(
        read_dir, 
        cache=False, 
        chunks=CHUNKS, 
        masked=True,
        band_as_variable =True
        )
    
    key_list = list(gdata.data_vars.keys())
    
    if len(key_list)<15:
        return None
    
    band_data = {}
    for k in key_list:
        if k in form_band_inds:
            band_data[k] = gdata[k]
    
    reference = gdata[key_list[0]]
    band_data['lat'] = reference.y.broadcast_like(reference)
    band_data['lon'] = reference.x.broadcast_like(reference)
    
    xrdataset = xr.Dataset(data_vars=band_data)
    
    return xrdataset

def strip_num(in_str, measure):
    add = 3
    if measure[:3]=='LAT': add=2
    ind = in_str.index(measure)+4
    
    return int(in_str[ind:ind+add])

def reverse_latlon_form(in_str):
    measures = [('LONW', -1), ('LONE', 1), ('LATS', -1), ('LATN', 1)]
    
    latlon = {}
    for measure in measures:
        if measure[0] in in_str:
            num = strip_num(in_str, measure[0]) * measure[1]
            latlon[measure[0][:3]] = num
    return latlon


def check_bounds(bounds_dict, tilename):
    tile_latlon = reverse_latlon_form(tilename)
    
    lon_check = tile_latlon['LON']>bounds_dict['lonleft']
    lon_check = lon_check and tile_latlon['LON']<bounds_dict['lonright']
    
    lat_check = tile_latlon['LAT']<bounds_dict['lattop']
    lat_check = lat_check and tile_latlon['LAT']>bounds_dict['latbottom']
    
    return lon_check and lat_check


MODEL_PATH = os.path.join(os.path.dirname(__file__), 'dirtrain_latlon.model')
INPUT_CHANNELS = 8
PATCH_SIZE=256
BATCH_SIZE=int(5566/4)
BUFFER=16
N_ACTORS=1
CHUNKS={'y': BATCH_SIZE, 'x': BATCH_SIZE}

if __name__=='__main__':
    
    write_dir = ''
    read_basedir = ''
    
    tile_list, _ = s3rw.s3_listdir(
                        s3_uri=read_basedir,
                        ext_filter='.vrt',
                        return_format='basenames'
                        )
    SA_bounds = {
        'lattop':10,
        'lonleft':-85,
        'latbottom':-50,
        'lonright':-35
        }
    
    ray.init()
    
    for tile in tile_list:
        
        if check_bounds(SA_bounds, tile):
            read_path = s3rw.uri_vsis_swap(read_basedir, force='vsis') + tile
            
            all_data = get_data(read_path)
    
            if all_data is not None:
                predict_all(all_data, write_dir)
            else:
                _, fname = os.path.split(read_path)
                print (f'Missing some layers in {fname}')



