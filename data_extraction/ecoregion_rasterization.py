import os
from time import sleep

import ee
from osgeo import gdal, gdalconst
import boto3

from ..utils.utils import gen_bbox_and_ID
from ..utils import s3_read_write as s3rw


def rasterize_ecoregions_disk(
        input_filepath,
        output_path,
        res,
        out_res_name,
        attribute,
        bounds=[-180, -90, 180, 90],
        out_type=gdalconst.GDT_Int16,
        no_data=0,
        creation_options=None
        ):
    """
    Rasterize tiles of ecoregion codes from .gpkg file.

    Parameters
    ----------
    input_filepath : str, required
        S3 URI path of ecoregion gpkg in S3.
    output_path : str, required
        S3 URI path of the resultant raster.
    res : float or int
        Desired output resolution in degree.
    out_res_name : str, required
        Desired output resolution name, including unit.
    attribute : str, required
        Attribute to rasterize from input file.
    bounds : list, optional
        Degree boundaries of resultant raster.
    out_type : gdal dtype, optional
        Data type of resultant raster.
    no_data : int, numpy object, gdal object, etc., optional
        Value to use in the raster when there is no data.
    creation_options : list, optional
        Custom creation options, if desired.

    Returns
    -------
    out_path : str
        Name of output path and filename.
    """
    
    
    input_filepath = s3rw.uri_vsis_swap(input_filepath, force='vsis')
    output_path = s3rw.uri_vsis_swap(output_path, force='vsis')
    
    if creation_options is None:
        creation_options = ['BIGTIFF=YES',
                            'COMPRESS=DEFLATE',
                            'ZLEVEL=9',
                            'PREDICTOR=2']
    
    fname = f'us_ecoRegion_{attribute}_{out_res_name}_tmp.tif'
    tmp_path = f'{os.getcwd()}/ecoRegion/{fname}'
     
    options = gdal.RasterizeOptions(xRes=res, 
                                    yRes=res, 
                                    attribute=attribute,
                                    outputBounds=bounds,
                                    outputType=out_type,
                                    noData=no_data,
                                    creationOptions=creation_options,
                                    )
    
    result = gdal.Rasterize(destNameOrDestDS=tmp_path, 
                            srcDS=input_filepath, 
                            options=options)
    
    out_path_temp = tmp_path.replace('_tmp.tif', '.tif')

    gdal.Translate(out_path_temp, tmp_path, format='COG')

    out_path_full = out_path_temp.replace(os.getcwd(), f'{output_path}/{out_res_name}')
    out_path_full = s3rw.uri_vsis_swap(out_path_full, force='uri') 

    s3_client = boto3.client('s3')
    bucket, key = s3rw.parse_uri(out_path_full)
    s3rw.write_attempt(info='', 
                       func=s3_client.upload_file,
                       Filename=out_path_temp, 
                       Bucket=bucket, 
                       Key=key)
    
    os.remove(tmp_path) 
    os.remove(out_path_temp)

    return out_path_full, result


@s3rw.gdal_s3_write_wrapper
def rasterize_ecoregions(
        temp_name,
        input_filepath,
        res,
        out_res_name,
        attribute,
        bounds=[-180, -90, 180, 90],
        out_type=gdalconst.GDT_Int16,
        no_data=0,
        creation_options=None
        ):
    """
    Rasterize tiles of ecoregion codes from .gpkg file.

    Parameters
    ----------
    input_filepath : str, required
        S3 URI path of ecoregion gpkg in S3.
    res : float or int
        Desired output resolution in degree.
    out_res_name : str, required
        Desired output resolution name, including unit.
    attribute : str, required
        Attribute to rasterize from input file.
    bounds : list, optional
        Degree boundaries of resultant raster.
    out_type : gdal dtype, optional
        Data type of resultant raster.
    no_data : int, numpy object, gdal object, etc., optional
        Value to use in the raster when there is no data.
    creation_options : list, optional
        Custom creation options, if desired.

    Returns
    -------
    out_path : str
        Name of output path and filename.
    """ 
    input_filepath = s3rw.uri_vsis_swap(input_filepath, force='vsis')
    
    output_path = temp_name[0]
    tmp_path = temp_name[1]
    
    if creation_options is None:
        creation_options = ['BIGTIFF=YES',
                            'COMPRESS=DEFLATE',
                            'ZLEVEL=9',
                            'PREDICTOR=2']
        
    
    options = gdal.RasterizeOptions(xRes=res, 
                                    yRes=res, 
                                    attribute=attribute,
                                    outputBounds=bounds,
                                    outputType=out_type,
                                    noData=no_data,
                                    creationOptions=creation_options,
                                    )
    print ('Begin rasterize.')
    gdal.Rasterize(destNameOrDestDS=tmp_path, 
                    srcDS=input_filepath, 
                    options=options)
    print ('Rasterize complete, begin translate.')
    gdal.Translate(
        destName=output_path, 
        srcDS=tmp_path,
        format='COG'
        )



if __name__=='__main__':
    
    bucket='ctrees-input-data'
    key=['ecoRegion/100m/global_ecoRegion_OBJECTID_100m.tiff', 
         'ecoregion_test_temp.tiff']
    write_info='ecoregion global rasterization at 0.00089 res'
    input_filepath = '/vsis3/ctrees-input-data/shapefiles/Ecoregions2017.gpkg'
    res=0.000898315284119543
    out_res_name='100m'
    attribute='OBJECTID'

    input_filepath = s3rw.uri_vsis_swap(input_filepath)
    
    rasterize_ecoregions(
        bucket=bucket,
        key=key,
        write_info=write_info,
        int_tiering=True,
        input_filepath=input_filepath,
        res=res,
        out_res_name=out_res_name,
        attribute=attribute,
        )
    
