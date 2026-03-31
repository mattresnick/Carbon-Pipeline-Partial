import os
import glob
import pandas as pd
import numpy as np
from time import perf_counter as time
from time import sleep
import json

from osgeo import gdal, gdal_array
import ray
import rasterio
import rioxarray
import boto3
import lightgbm as lgb
import joblib
import xarray as xr
import rioxarray as rxr
import threading

from ..utils import s3_read_write as s3rw
from ..utils.utils import gen_bbox_and_ID
from ..utils.job_handling import FileHandlerDynamo

W, H = 0, 0
gdal.SetConfigOption('CPL_VSIL_USE_TEMP_FILE_FOR_RANDOM_WRITE', 'YES')

def form_array_gdal(read_path, fname_cypher, getcoords=False):
    global W, H
    
    ds = gdal.Open(read_path)
    
    if ds is None:
        return False
    
    fl = ds.GetFileList()[1:]
    
    # Read layers band by band into a dictionary of arrays.
    all_data = {}
    for i, fname in enumerate(fl):
        band = ds.GetRasterBand(i+1)
        arr = band.ReadAsArray()
        
        if arr is None:
            continue
        
        arr = arr.flatten()
        
        col_name = fname_cypher[fname]
        all_data[col_name] = arr
    
    # Obtain lat/lon info and add to the dictionary.
    with rasterio.open(read_path) as r_ds:
        width, height = r_ds.width, r_ds.height
        affine = r_ds.transform
        W, H = width, height
    col, row = np.meshgrid(np.arange(width), np.arange(height))
    lon, lat = rasterio.transform.xy(affine, row, col, offset='center')
    all_data['lon'] = np.array(lon).flatten()
    all_data['lat'] = np.array(lat).flatten()
    
    all_data_df = pd.DataFrame(all_data)
    
    if getcoords:
        with rxr.open_rasterio('/vsis3/datayyang/data/global_biomass_100m/output/global_agb_100m_combined_mosaic_2020_cog.tif') as r_ds:
            coords = r_ds.coords
            attrs = r_ds.attrs
    else:
        coords, attrs = None, None
    
    
    return all_data_df, coords, attrs


def form_cypher(config_path, year):
    with open(config_path,'r') as f:
        cf = json.load(f)
        
    fname_cypher = {}
    #flist = cf['fList'] + cf['targetfList']
    
    if year==2020:
        flist = [
            '/vsis3/ctrees-carbon-product/DataExtractions/ChangeDetection/100m/vrts/extra_input_layers/activity.vrt',
            '/vsis3/ctrees-carbon-product/DataExtractions/ChangeDetection/100m/vrts/extra_input_layers/ALOS_HH.vrt',
            '/vsis3/ctrees-carbon-product/DataExtractions/ChangeDetection/100m/vrts/extra_input_layers/ALOS_HV.vrt',
            '/vsis3/ctrees-carbon-product/DataExtractions/ChangeDetection/100m/vrts/extra_input_layers/DEM.vrt',
            '/vsis3/ctrees-carbon-product/DataExtractions/ChangeDetection/100m/vrts/extra_input_layers/HLS_nir.vrt',
            '/vsis3/ctrees-carbon-product/DataExtractions/ChangeDetection/100m/vrts/extra_input_layers/HLS_red.vrt',
            '/vsis3/ctrees-carbon-product/DataExtractions/ChangeDetection/100m/vrts/extra_input_layers/HLS_swir1.vrt',
            '/vsis3/ctrees-carbon-product/DataExtractions/ChangeDetection/100m/vrts/extra_input_layers/HLS_swir2.vrt',
            '/vsis3/ctrees-carbon-product/DataExtractions/ChangeDetection/100m/vrts/extra_input_layers/HLS_vi.vrt',
            '/vsis3/datayyang/data/global_biomass_100m/output/global_agb_100m_combined_mosaic_2020_cog.tif'
            ]
    elif year==2021:
        flist = [
            '/vsis3/ctrees-carbon-product/DataExtractions/ChangeDetection/100m/2021/vrts/extra_input_layers/activity.vrt',
            '/vsis3/ctrees-carbon-product/DataExtractions/ChangeDetection/100m/2021/vrts/extra_input_layers/ALOS_HH.vrt',
            '/vsis3/ctrees-carbon-product/DataExtractions/ChangeDetection/100m/2021/vrts/extra_input_layers/ALOS_HV.vrt',
            '/vsis3/ctrees-carbon-product/DataExtractions/ChangeDetection/100m/2021/vrts/extra_input_layers/DEM.vrt',
            '/vsis3/ctrees-carbon-product/DataExtractions/ChangeDetection/100m/2021/vrts/extra_input_layers/HLS_nir.vrt',
            '/vsis3/ctrees-carbon-product/DataExtractions/ChangeDetection/100m/2021/vrts/extra_input_layers/HLS_red.vrt',
            '/vsis3/ctrees-carbon-product/DataExtractions/ChangeDetection/100m/2021/vrts/extra_input_layers/HLS_swir1.vrt',
            '/vsis3/ctrees-carbon-product/DataExtractions/ChangeDetection/100m/2021/vrts/extra_input_layers/HLS_swir2.vrt',
            '/vsis3/ctrees-carbon-product/DataExtractions/ChangeDetection/100m/2021/vrts/extra_input_layers/HLS_vi.vrt',
            '/vsis3/datayyang/data/global_biomass_100m/output/global_agb_100m_combined_mosaic_2020_cog.tif'
            ]
    
    col_list = [
        'activity',
        'ALOS_HH',
        'ALOS_HV',
        'DEM',
        'HLS_nir',
        'HLS_red',
        'HLS_swir1',
        'HLS_swir2',
        'HLS_vi',
        'agb'
        ]
    
    for i, name in enumerate(col_list):
        fname_cypher[flist[i]] = name
    
    return fname_cypher


config_path_20 = "carbonpipeline/configs/extraction_config_change_detection_100m.json"
config_path_21 = "carbonpipeline/configs/extraction_config_change_detection_100m_2021.json"

fname_cypher_20 = form_cypher(config_path_20, 2020)
fname_cypher_21 = form_cypher(config_path_21, 2021)


year1_tile_path = 's3://ctrees-carbon-product/DataExtractions/ChangeDetection/100m/vrts/global_pixel_extraction/global_pixel_extraction_LONW065_LATN00.vrt'
year2_tile_path = 's3://ctrees-carbon-product/DataExtractions/ChangeDetection/100m/2021/vrts/global_pixel_extraction/global_pixel_extraction_LONW065_LATN00.vrt'

print ('DB01')
year1_df, coords, attrs = form_array_gdal(s3rw.uri_vsis_swap(year1_tile_path), fname_cypher_20, getcoords=False)
print ('DB02')
year2_df, _, _ = form_array_gdal(s3rw.uri_vsis_swap(year2_tile_path), fname_cypher_21, getcoords=False)
print ('DB03')


latlon_df = year1_df[['lat','lon']]
activity_df = year1_df['activity']
agb_base_df = year1_df['agb']

year1_df = year1_df.drop(['lat','lon','activity','agb'], axis=1)
year2_df = year2_df.drop(['lat','lon','activity','agb'], axis=1)

rename_dict = {}
for name in year2_df.columns:
    rename_dict[name] = f'{name}_2'

year2_df = year2_df.rename(columns=rename_dict)


# Combine the years' data
tile_df = pd.concat([year1_df, year2_df], axis=1)

print ('DB04')
# Read in model
s3_client = boto3.client('s3',region_name='us-west-2')
model_fname = 'tile_1728_LONW065_LATN00_model.pkl'
s3_client.download_file('ctrees-carbon-product', f'ModelCheckpoints/ChangeDetection/100m/LGB-5deg_tiles/{model_fname}', model_fname)
#model = lgb.Booster(model_file=model_fname)
model = joblib.load(model_fname)
os.remove(model_fname)

# Perform inference on tile_df data
#lgb_dataset = lgb.Dataset(tile_df)
preds = model.predict(tile_df)

print ('DB05')

inference_df = pd.DataFrame({'agb':preds})
inference_df = pd.concat([inference_df, latlon_df, activity_df], axis=1)


# Filter for change, set other values to zero after inference
#inference_df = inference_df[(inference_df['activity']==1)]
inference_df['agb'].mask(inference_df['activity'] != 1, 0, inplace=True)

print ('DB06')

def write_raster_from_array_disk(
        arr, 
        tile_name,
        latlon_df=None,
        coords=None,
        attrs=None,
        ):
    
    #temp_dir = f'{os.getcwd()}/tmp/{tile_name}_pred.tmp'
    temp_dir = f'{tile_name}_pred.tmp'
    cog_dir = temp_dir.replace('.tmp','.tif')
    s3_bucket, s3_key = 'ctrees-carbon-product',f'InferenceMaps/ChangeDetection/test/{tile_name}_pred.tif'
    
    s3_client = boto3.client('s3', region_name='us-west-2')
    '''
    ds = xr.DataArray(
        data=arr,
        dims=['agb'],
        coords=coords,
        attrs=attrs)
    '''
    lon_arr = latlon_df['lon'].to_numpy()
    lat_arr = latlon_df['lat'].to_numpy()
    
    arr = arr[:int(len(arr)//100)]
    lon_arr = lon_arr[:int(len(lon_arr)//100)]
    lat_arr = lat_arr[:int(len(lat_arr)//100)]
    
    new_coords = dict(
        lon=(['y', 'x'], lon_arr.reshape((1,-1))),
        lat=(['y', 'x'], lat_arr.reshape((1,-1))),
        )
    
    new_arr = arr.ravel().reshape((1,-1))
    
    ds = xr.DataArray(
        data=new_arr,
        dims=['y', 'x'],
        coords=new_coords
        )
    
    #ds = ds.transpose('y','x')
    ds = ds.rio.write_crs('EPSG:4326')
    
    cog_dir = f'/vsis3/ctrees-carbon-product/InferenceMaps/ChangeDetection/test/{tile_name}_pred_attrs.tif'
    
    ds.rio.to_raster(cog_dir,
                     driver='COG',
                     tiled=True,
                     compress='lzw',
                     lock=threading.Lock()
                     )


def write_raster_from_array(
        arr,
        tile_name,
        ):
    s3_bucket, s3_key = 'ctrees-carbon-product','InferenceMaps/ChangeDetection/test/'
    if s3_bucket[-1]!='/': s3_bucket = f'{s3_bucket}/'
    if s3_key[-1]!='/': s3_key = f'{s3_key}/'
    save_key = f'{s3_key}{tile_name}_pred.tiff'
    temp_key = save_key.replace('_pred','_pred_tmp')
    
    write_info = f'writing prediction tile {tile_name}'
    
    s3rw.write_cog_from_array(bucket=s3_bucket,
                              key=[save_key, temp_key],
                              write_info=write_info,
                              arr=arr)


# Reconstitute tile shape from latlon, with tile comprising only inference values
def tile_from_df(
        df, 
        ):
    # Reconstruct tile from dataframe and write out to raster file.
    lat = df['lat'].to_numpy()
    lon = df['lon'].to_numpy()
    preds = df['agb'].to_numpy() + agb_base_df.to_numpy()
    
    # Lexicographic ordering first by lat, then by lon.
    ordered_inds = np.lexsort((lon, lat))
    ordered_preds = np.array([preds[i] for i in ordered_inds])
    
    ordered_preds = ordered_preds.reshape((W,H))
    
    return ordered_preds


prediction_arr = tile_from_df(inference_df)

print ('DB07')

print (f'Arr: {prediction_arr.shape}')
#write_raster_from_array_disk(prediction_arr, 'test_tile', coords=coords, attrs=attrs)
write_raster_from_array_disk(prediction_arr, 'test_tile', latlon_df=latlon_df)
print ('DB08')









