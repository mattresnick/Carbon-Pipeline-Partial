import numpy as np

from osgeo import gdal
import ee

def gen_bbox_and_ID(
        tile_size, 
        out_res=None, 
        total_bbox=[-180,-90,180,90],
        year=None,
        ret_lon_lat=False,
        ):
    """
    Generate bounding box and filename IDs for tiles. The ID format is:
    "YEAR_RES_LON_LAT", though year and resolution are optional. 

    Parameters
    ----------
    tile_size : int, required
        Tile size in degrees.
    out_res : str, optional
        Output resultion name (e.g. '100m'). The default is None.
    total_bbox : list, optional
        Boundaries to pull tiles from, in lon and lat min/max. 
        The default is [-90,-180,90,180].
    year : str, optional
        Year, if relevant. The default is None.
    ret_lon_lat : bool, optional
        Whether to return lon/lat. Largely for custom ID creation.

    Returns
    -------
    bbox_list : list
        List of all bounding boxes for all tiles.
    bounds_list : list
        List of all bounding boxes for all tiles in python lists of integers
        in order: min lon, min lat, max lon, max lat.
    ID_list : list
        List of all filename IDs for all tiles.
    """
    lon_min,lat_min,lon_max,lat_max = total_bbox
    
    div_check = tile_size//(lon_max - lon_min)==0 
    div_check = div_check and tile_size//(lat_max-lat_min)==0
    msg = 'The tile size must divide into the total boundaries.'
    assert div_check, msg
    
    bbox_list, bounds_list, id_list = [], [], []
    for lon in range(lon_min, lon_max, tile_size):
        for lat in range(lat_min, lat_max, tile_size):
            bbox = [lon, lat, lon+tile_size, lat+tile_size]
            bounds_list.append(bbox)
            
            # Not currently used.
            #geometry_bbox = ee.Geometry.Rectangle(bbox)
            geometry_bbox = []
            bbox_list.append(geometry_bbox)
            
            if lon<0:
                lon_str='LONW{0:0>3}'.format(abs(lon))
            else:
                lon_str='LONE{0:0>3}'.format(abs(lon))
            
            if lat<0:
                lat_str='LATS{0:0>2}'.format(abs(lat))
            else:
                lat_str='LATN{0:0>2}'.format(abs(lat))
            
            tile_id = f'{lon_str}_{lat_str}'
            if out_res is not None:
                tile_id = f'{out_res}_{tile_id}'
            if year is not None:
                tile_id = f'{year}_{tile_id}'
            
            id_list.append(tile_id)
            
    return bbox_list, bounds_list, id_list




def reverse_latlon_form(in_str):
    """
    Returns a dictionary with numerical latitude and longitude in reverse formatting
    from cardinal direction (N/S/E/W).
    
    Parameters
    ----------
    in_str : str
        DESCRIPTION.

    Returns
    -------
    dict
        Format of: {'LON': (+/-)NUM, 'LAT': (+/-)NUM}
    """
    def strip_num(in_str, measure):
        add = 3
        if measure[:3]=='LAT': add=2
        ind = in_str.index(measure)+4
        
        return int(in_str[ind:ind+add])
    
    measures = [('LONW', -1), ('LONE', 1), ('LATS', -1), ('LATN', 1)]
    
    latlon = {}
    for measure in measures:
        if measure[0] in in_str:
            num = strip_num(in_str, measure[0]) * measure[1]
            latlon[measure[0][:3]] = num
    return latlon

def get_vrt_dtypes(read_path, return_type='np'):
    """
    Returns a list of data types 

    Parameters
    ----------
    read_path : str
        vsis3 location of VRT in S3.
    return_type : str
        How the dtypes should be represented, one of 'str', 'py', 'np'.

    Returns
    -------
    dtype_arr : list
        List of data types.
    """
    ds = gdal.Open(read_path)
    r_count = ds.RasterCount
    
    dtype_arr = []
    for i in range(r_count):
        r_dtype_int = ds.GetRasterBand(i+1).DataType
        actual_dtype = gdal_dtype_converter(r_dtype_int, return_type)
        dtype_arr.append(actual_dtype)
    
    return dtype_arr


def gdal_dtype_converter(gdal_dtype_int, return_type='np'):
    str_list = ['Unknown', 'Byte', 'UInt16', 'Int16', 'UInt32', 'Int32', 'Float32', 'Float64']
    py_list = [None, bytes, None, int, None, None, float, None]
    np_list = [None, np.byte, np.uintc, np.intc, np.uint, np.int_, np.single, np.double]
    
    if return_type=='str':
        return str_list[gdal_dtype_int]
    elif return_type=='py':
        return py_list[gdal_dtype_int]
    elif return_type=='np':
        return np_list[gdal_dtype_int]
    else:
        return None