import io
import json
import pandas as pd
from time import sleep
from io import StringIO
import os

import s3fs
import pyarrow
import pyarrow.parquet as pq
import fastparquet as fp
from osgeo import gdal, gdal_array
import boto3


def s3_listdir(
        s3_uri,
        ext_filter=None,
        return_format='paths',
        all_parts_opt='list',
        ):
    """
    Returns a list of all files within a given location in S3.
    
    Parameters
    ----------
    s3_uri : str, required
        S3 URI of location of files. Can be /vsis3/.
    ext_filter : str, optional
        Extention/suffix to filter for. Will return all files and sub-directories 
        in S3 URI location if None.
    return_format : str, optional
        The formatting of keys when returned. One of 'paths', 'basenames', 
        'rawnames' (no suffix), or 'allparts' (separate path, file name, and 
        suffix). 
    all_parts_opt : str, optional
        If 'allparts' is the selected return format, this determines how the
        parts are returned: 'list', 'dict', or 'sep'. If set to 'sep', three 
        separate component lists are returned.

    Returns
    -------
    key_list : list
        List of all keys or file names in the given location in S3.
    bucket_name : str
        Bucket name parsed from URI.
    
    or, with allparts and sep arguments:
    
    path_list : list
        List of all paths in the given location in S3.
    name_list : list
        List of all bare file names.
    ext_list : list
        List of all file suffixes/extensions.
    bucket_name : str
        Bucket name parsed from URI.
    """
    
    
    if s3_uri is not None:
        s3_uri = uri_vsis_swap(s3_uri, force='uri')
        bucket_name, key = parse_uri(s3_uri)
    
    s3_resource = boto3.resource('s3',region_name='us-west-2')
    bucket = s3_resource.Bucket(bucket_name)
    obj_list = bucket.objects.filter(Prefix=key)
    
    # Filter for suffix, if given.
    if ext_filter is not None:
        if ext_filter[0]!='.': ext_filter=f'.{ext_filter}'
        new_obj_list = []
        for obj in obj_list:
            if obj.key.endswith(ext_filter):
                new_obj_list.append(obj)
        obj_list = new_obj_list
    
    
    # Convert keys to given format:
    
    # Return a list of just filename.ext formatted keys.
    if return_format=='basenames':
        key_list = [os.path.basename(obj.key) for obj in obj_list]
    
    # Return a list of just the exact filenames, without suffix.
    elif return_format=='rawnames':
        key_list = []
        for obj in obj_list:
            fname = os.path.basename(obj.key) 
            name, _ = os.path.splitext(fname)
            key_list.append(name)
    
    # Return the components of the keys.
    elif return_format=='allparts':
        if all_parts_opt in ['list','dict']:
            key_list = []
            for obj in obj_list:
                path, name, ext = split_key(obj.key)
                
                # Return a list of lists of the components.
                if all_parts_opt == 'list':
                    key_list.append([path, name, ext])
                
                # Return a list of dictionaries of the components. 
                else:
                    key_list.append({'path':path,
                                     'name':name,
                                     'suffix':ext})
        
        # Return separate lists of each component.
        else:
            path_list, name_list, ext_list = [], [], []
            for obj in obj_list:
                path, name, ext = split_key(obj.key)
                path_list.append(path)
                name_list.append(name)
                ext_list.append(ext)
            return path_list, name_list, ext_list, bucket_name
    
    # Return a list of the entire keys, in format directory/filename.ext.
    else:
        key_list = [obj.key for obj in obj_list]
    
    return key_list, bucket_name


def write_parquet_s3(
        data_dict, 
        s3_uri,
        write_info,
        partition_cols=None,
        source_path='N/A',
        owner='carbon_pipeline',
        ):
    
    """
    Writes a given dict or pandas DataFrame to S3 in a parquet file.
    
    Parameters
    ----------
    data_dict : dict or pandas DataFrame, required
        Input data to write.
    s3_uri : str, required
        S3 URI of file to be written.
    write_info : str, required
        Short description/name of what is being written (for failed write 
        attempt output).
    source_path : str, optional
        S3 URI or local path of input data (for writing to metadata). Ignore
        if not applicable.
    owner : str, optional
        Project/personal owner of data (for writing metadata).
        
    Returns
    -------
    None
    """
    metadata = {"owner":owner, 
                "provider_name":"CTrees", 
                "provider_source":source_path, 
                "start_date":"2000/01/01", 
                "end_date":"2022/01/01"}
    
    bucket, key = parse_uri(s3_uri)
    s3_client = boto3.client('s3',region_name='us-west-2')
    
    if isinstance(data_dict, dict):
        df = pd.DataFrame.from_dict(data_dict)
    else:
        df = data_dict
    
    if partition_cols is None:
        body = io.BytesIO()
        df.to_parquet(
            path=body,
            compression="gzip",
            engine="pyarrow",
        )
        
        kwargs_dict = {'Bucket':bucket,
                       'Key':key,
                       'Body':body.getvalue(),
                       'ContentEncoding':'gzip',
                       'ContentType':"application/x-parquet",
                       'Metadata':{'Metadata':json.dumps(metadata)},}
        
        
        write_attempt(write_info, s3_client.put_object, **kwargs_dict)
    
    else:
        kwargs_dict = {'table':pyarrow.Table.from_pandas(df),
                       'root_path':s3_uri,
                       'filesystem':s3fs.S3FileSystem(),
                       'partition_cols':partition_cols,}
        
        
        write_attempt(write_info, pq.write_to_dataset, **kwargs_dict)
    

def parquet_dataset_from_s3(s3_uri):
    """
    Reads in a parquet dataset from S3 into a pandas DataFrame.
    
    Parameters
    ----------
    s3_uri : str, required
        S3 URI of folder where input parquet files are located.
    
    Returns
    -------
    df : pandas DataFrame object
    """
    
    s3_prefix = 's3://'
    assert s3_uri[:5].lower()==s3_prefix
    
    s3 = s3fs.S3FileSystem()
    fs = s3fs.core.S3FileSystem()
    
    if s3_uri[-1]!='/': s3_uri=f'{s3_uri}/'
    s3_path = s3_uri.replace(s3_prefix, '') + '*.parquet'
    
    all_paths_from_s3 = fs.glob(path=s3_path)
    
    fp_obj = fp.ParquetFile(all_paths_from_s3,open_with=s3.open)
    
    df = fp_obj.to_pandas()
    return df


def csv_dataset_from_s3(s3_uri):
    """
    Reads in a CSV dataset from S3 into a pandas DataFrame.
    
    Parameters
    ----------
    s3_uri : str, required
        S3 URI of input CSV.
    
    Returns
    -------
    df : pandas DataFrame object
    """
    client = boto3.client('s3',region_name='us-west-2')
    
    bucket_name, object_key = parse_uri(s3_uri)
    
    csv_obj = client.get_object(Bucket=bucket_name, Key=object_key)
    body = csv_obj['Body']
    csv_string = body.read().decode('utf-8')

    df = pd.read_csv(StringIO(csv_string))
    return df


def csv_to_pq_writer(
        s3_uri, 
        write_folder_uri,
        naming_convention,
        n_sections,
        ):
    """
    Writes a given CSV dataset into a parquet dataset in S3.
    
    Parameters
    ----------
    s3_uri : str, required
        S3 URI of input CSV.
    write_folder_uri : str, required
        S3 URI of the folder where the parquet file(s) will be written to.
    write_folder_uri : str or list, required
        Either a flat string naming convention, to which "_<index>.parquet" will
        be appended, or a list of exact names for each section.
    n_section : int, required
        The number of sections the input data should be divided into.
    
    Returns
    -------
    None
    """
    if isinstance(naming_convention, list):
        assert len(naming_convention)==n_sections
    
    df = csv_dataset_from_s3(s3_uri)
    
    if n_sections==1:
        write_parquet_s3(
            data_dict=df, 
            s3_uri=f'{write_folder_uri}/{naming_convention}.parquet',
            write_info='csv to pq write',
            )
        return
    
    n_rows = len(df)
    ind, i = 0, 0
    while ind<n_sections:
        if ind<n_rows%n_sections:
            section_size = (n_rows//n_sections)+1
        else:
            section_size = (n_rows//n_sections)
        
        stop = i+section_size
        
        if isinstance(naming_convention, list):
            uri = f'{write_folder_uri}/{naming_convention[ind]}'
        else:
            width = len(str(n_sections))
            int_str = "{:0>{}}".format(ind, width)
            uri = f'{write_folder_uri}/{naming_convention}_{int_str}.parquet'
        
        write_parquet_s3(
            data_dict=df.iloc[i:stop], 
            s3_uri=uri,
            write_info='csv to pq section write {ind}',
            )
        
        ind=ind+1
        i = stop


def gdal_s3_write_wrapper(func):
    
    def writer(
            bucket,
            key,
            write_info,
            int_tiering=False,
            *args,
            **kwargs,
            ):
        """
        GDAL function wrapper which will write to S3 without writing a file 
        (or files) to disk by instead using a temporary memory file(s). This
        should also allow one to avoid having to clean up the temporary file(s)
        off of the disk.
        
        To use, first create a function that performs GDAL functionality that
        would otherwise write a resultant file to disk. The function can have
        any parameters, but one parameter must be called "temp_name", and this
        should be provided where a write destination is needed.
        
        Finally, decorate your function with @gdal_s3_write_wrapper and pass
        any arguments required by your function plus bucket, key (of the 
        desired destination in S3), and write info (do not pass a value for 
        temp_name).
                                                    
        Example usage below.
        
        Parameters
        ----------
        bucket : str
            S3 bucket destination.
        key : str or list
            S3 key for destination of file to be written. This can also be a
            list of keys if your function requires multiple file writes. 
            However, only one file can be written in S3, and that key should
            be the first in the list. The remaining keys do not need to follow
            S3 key formatting and can simply be file names.
        write_info : str
            A short message that describes the S3 write (for write 
            issue debugging).
        int_tiering : bool
            Whether to use intelligent-tiering in S3 or not.
        *args : positional arguments for your GDAL function
        **kwargs : keyword arguments for your GDAL function

        Returns
        -------
        None
        """
        
        if isinstance(key, str):
            name = os.path.basename(key)
            temp_name = f'/vsimem/{name}'
            prime_key, prime_temp_name = key, temp_name
        else:
            temp_name = []
            for k in key:
                name = os.path.basename(k)
                temp_name.append(f'/vsimem/{name}')
            prime_key, prime_temp_name = key[0], temp_name[0]
        
        func(temp_name=temp_name, *args, **kwargs)
        
        memfile = gdal.VSIFOpenL(prime_temp_name, 'rb')
        
        # Seek to end of memfile and obtain size in bytes.
        gdal.VSIFSeekL(memfile, 0, 2)
        size = gdal.VSIFTellL(memfile)
        
        # Seek to beginning and read byte data
        gdal.VSIFSeekL(memfile, 0, 0)
        data = gdal.VSIFReadL(1, size, memfile)
        
        gdal.VSIFCloseL(memfile)
        
        # Write to S3 and unlink memfile.
        s3_client = boto3.client('s3',region_name='us-west-2')
        
        if int_tiering:
            storage_class = 'INTELLIGENT_TIERING'
        else:
            storage_class = 'STANDARD'
        
        write_attempt(info=write_info, 
                      func=s3_client.put_object,
                      Bucket=bucket, 
                      Key=prime_key, 
                      Body=data, 
                      ContentLength=size,
                      StorageClass=storage_class,
                      )
        
        if isinstance(key, list):
            for tname in temp_name:
                gdal.Unlink(tname)
        else:
            gdal.Unlink(temp_name)
        
    return writer


@gdal_s3_write_wrapper
def write_cog_from_array_translate(
        arr, 
        temp_name
        ):
    
    cog_filename = temp_name[0]
    temp_filename = temp_name[1]
    
    gdal_array.SaveArray(src_array=arr, 
                         filename=temp_filename, 
                         format='GTiff')
    gdal.Translate(destName=cog_filename, 
                   srcDS=temp_filename, 
                   format='COG')


@gdal_s3_write_wrapper
def write_cog_from_array(
        arr, 
        temp_name
        ):
    gdal_array.SaveArray(src_array=arr, 
                         filename=temp_name, 
                         format='COG')


'''
Examples for gdal_s3_write_wrapper.
-----------------------------------

Single key:
-----------
bucket='from-gcs-default'
key='test.tiff'
write_info='memfile write test'
arr=np.random.rand(64,64)

write_cog_from_array(bucket=bucket,
                     key=key,
                     write_info=write_info,
                     arr=arr)


Multi-key:
----------
key=['cog_test2.tiff','test_temp.tif']

write_cog_from_array_translate(bucket=bucket,
                               key=key,
                               write_info=write_info,
                               arr=arr)

-----------------------------------


Also of note:
#gdal.SetConfigOption('CPL_VSIL_USE_TEMP_FILE_FOR_RANDOM_WRITE', 'YES')
Allows gdal.Translate to write to S3 using /vsis3/ paths.
'''


def check_prefix(path):
    acc_pref = ['s3://', '/vsis3/']
    
    pref_flag = False
    for pref in acc_pref:
        pref_flag = pref_flag or path[:len(pref)]==pref
        
    assert pref_flag, 'Not an S3 URI.'


def parse_uri(s3_uri):
    """
    Parse S3 URI of format s3://bucket/directory into bucket and key components.
    """
    s3_uri = uri_vsis_swap(s3_uri, force='uri')
    
    s3_uri = s3_uri[5:]
    bucket_div = s3_uri.index('/')
    bucket_name = s3_uri[:bucket_div]
    s3_key = s3_uri[bucket_div+1:]
    
    return bucket_name, s3_key


def compose_uri(bucket, key):
    """
    Compose S3 URI of format s3://bucket/directory from bucket and key components.
    """
    if bucket[-1]!='/': bucket=f'{bucket}/'
    if key[0]=='/': key=key[1:]
    return f's3://{bucket}{key}'


def uri_vsis_swap(in_str, force=None):
    """
    Swap a URI for a vsis path or swap a vsis path for a URI.
    
    Parameters
    ----------
    in_str : str
        Input path to have prefix altered.
    force : str or None
        Determines if a certain prefix should be enforced, None if there should
        be a simple swap of prefix. Must be one of 'uri', 'vsis', or None.
    
    Returns
    -------
    str 
        Path with modified prefix.
    """
    uri_pref = 's3://'
    vsis_pref = '/vsis3/'
    
    assert in_str[:5]==uri_pref or in_str[:7]==vsis_pref, f'not uri or vsis: {in_str}'
    
    msg = "force must be 'uri', 'vsis', or None"
    assert force=='uri' or force=='vsis' or force is None, msg
    
    # Naive prefix swap.
    if force is None:
        if in_str[:5]==uri_pref:
            in_str = in_str[5:]
            return f'{vsis_pref}{in_str}'
        else:
            in_str = in_str[7:]
            return f'{uri_pref}{in_str}'
    
    # Enforce vsis prefix.
    elif force=='vsis':
        if in_str[:5]==uri_pref:
            in_str = in_str[5:]
            return f'{vsis_pref}{in_str}'
        else:
            return in_str
    
    # Enforce uri prefix.
    elif force=='uri':
        if in_str[:7]==vsis_pref:
            in_str = in_str[7:]
            return f'{uri_pref}{in_str}'
        else:
            return in_str


def write_attempt(
        info, 
        func, 
        **kwargs,
        ):
    """
    Simple write attempt wrapper for general write issues.
    Hard-coded to only attempt three writes with one second between.
    """
    retries = 3
    while retries>0:
        try:
            func(**kwargs)
            retries = -1
            
        except Exception as e:
            print (f'Transfer to S3 for <{info}> failed with error: {e}.')
            print (f'Retries remaining: {retries-1}.')
            retries-=1
            if retries>0:
                sleep(1)
    return retries


def split_key(fullpath):
    """
    Split a path into component path, name, suffix.
    """
    path, fname = os.path.split(fullpath)
    name, ext = os.path.splitext(fname)
    return path, name, ext


