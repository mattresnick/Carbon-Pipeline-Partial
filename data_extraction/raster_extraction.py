import os
import glob
import pandas as pd
import numpy as np
from time import perf_counter as time
from time import sleep
import json

from osgeo import gdal
import ray
import rasterio
import rioxarray
import boto3

from ..utils import s3_read_write as s3rw
from ..utils.utils import gen_bbox_and_ID
from ..utils.job_handling import FileHandlerDynamo


@s3rw.gdal_s3_write_wrapper
def write_vrt_to_s3(
        temp_name,
        flist, 
        vrt_res,
        num_bands=None,
        separate=True,
        bbox=None,
        srs='EPSG:4326',
        res_mode='highest',
        ):
    
    bl_option = None
    if num_bands is not None:
        bl_option = list(range(1,num_bands+1))

    vrt_options = gdal.BuildVRTOptions(
        xRes=vrt_res, 
        yRes=vrt_res, 
        separate=separate,
        outputBounds=bbox,
        bandList=bl_option,
        outputSRS=srs,
        #resolution=res_mode,
        )
    gdal.BuildVRT(temp_name, 
                  flist, 
                  options=vrt_options)


class RasterExtraction:
    """
    Class for building a VRT of input layers and extracting values for training
    into a parquet dataset from tiles defined from pixels.
    
    Parameters
    ----------
    vrt_uri : str, required
        URI location of VRT in S3 (even if the VRT does not exist yet).
    pq_uri : str, required
        URI location of folder of where parquet files will be written to in S3.
    run_name : str, required
        Extraction run name.
    flist : list, required
        List of string file names that form the input layers, where the order
        matches col_names.
    col_names : list, required
        List of string column names for resulting dataset, in the order the
        corresponding layers appear in the VRT.
    target_names : list, required
        List of string column names that represent training targets.
    outname_format : str, optional
        Base formatting for the parquet filenames.
    target_bounds : list, optional
        List of dicts containing target label, lower bound, and upper bound 
        (either bound can be None). If provided, these bounds will be used
        to filter pixels that are extracted. 
        Ex: [{'target':'gedi_Rh98', 'lbound':None, 'ubound':80}, ...]
    verbose : bool, optional
        Whether or not the extraction process should speak in the console.
    """
    
    def __init__(
            self,
            vrt_uri,
            pq_uri,
            run_name,
            flist,
            col_names,
            target_names,
            outname_format,
            target_bounds=None,
            verbose=False,
            ):
        self.vrt_uri = vrt_uri
        self.pq_uri = pq_uri
        self.run_name = run_name
        self.flist = flist
        self.col_names = col_names
        self.target_names = target_names
        self.outname_format = outname_format
        self.target_bounds = target_bounds
        self.verbose = verbose
        
        self.create_paths()
        self.set_data_names()
        self.set_fname_cypher()
        
    def set_data_names(self):
        self.data_names = [n for n in self.col_names if n not in self.target_names]
    
    def set_fname_cypher(self):
        self.fname_cypher = {}
        for i, name in enumerate(self.col_names):
            self.fname_cypher[self.flist[i]] = name
    
    def create_paths(self):
        if os.path.splitext(self.vrt_uri)[1]!='.vrt':
            if self.vrt_uri[-1]!='/': self.vrt_uri=f'{self.vrt_uri}/'
        
        self.vrt_bucket, self.vrt_key = s3rw.parse_uri(self.vrt_uri)
        self.pq_bucket, self.pq_key = s3rw.parse_uri(self.pq_uri)
        self.vrt_read_path = f'/vsis3/{self.vrt_bucket}/{self.vrt_key}'
        self.pq_write_path = os.path.split(self.pq_uri)[0]
    
    def build_layer_vrt(
            self,
            vrt_res,
            ):
        """
        Creates a VRT from a file list.
        
        Parameters
        ----------
        vrt_res : float or int
            Resultion of resulting VRT.

        Returns
        -------
        None
        """
        write_vrt_to_s3(bucket=self.vrt_bucket,
                        key=self.vrt_key,
                        write_info=f'writing {self.vrt_key}',
                        flist=self.flist, 
                        vrt_res=vrt_res,
                        num_bands=len(self.col_names),
                        )
    
    # Only drop rows where all target values are missing or any input data is missing.
    def custom_dropna(self):
        self.tile_df = self.tile_df.dropna(
            subset=self.data_names, 
            how='any', 
            axis=0
            )
        self.tile_df = self.tile_df.dropna(
            subset=self.target_names, 
            how='all', 
            axis=0
            )
        
    # Filter targets for given bounds.
    def apply_value_filters(self):
        self.tile_df = self.tile_df[(self.tile_df!=-9999.0)]
        self.tile_df = self.tile_df.loc[~(self.tile_df==0).all(axis=1)]
        self.tile_df = self.tile_df[(self.tile_df['ecoregionCode']!=0)]
        
        log1 = self.tile_df['gedi_count']>=3
        log2 = self.tile_df['lat']>50
        log3 = self.tile_df['lat']<-50
        self.tile_df = self.tile_df[(log1) | (log2) | (log3)]
        
        self.custom_dropna()
        
        if self.target_bounds is not None:
            for bdict in self.target_bounds:
                u_b_enforce = lambda x: bdict['ubound'] if x>bdict['ubound'] else x
                
                # Remove samples with target below lower bound.
                if bdict['lbound'] is not None:
                    self.tile_df = self.tile_df[(self.tile_df[bdict['target']]>bdict['lbound'])]
                
                # Force samples with target above upper bound to bound value.
                if bdict['ubound'] is not None:
                    self.tile_df[bdict['target']] = self.tile_df[bdict['target']].apply(u_b_enforce) 
        
        
        
    def filter_and_save_tile(
            self,
            count,
            save_path,
            write_info,
            src_path,
            ):
        """
        Create DataFrame from tile array, apply upper and lower bound filters
        on targets (if any provided), and then, if there are values remaining,
        write to a parquet file in S3.

        Parameters
        ----------
        count : int
            Index of current tile. This is only for verbose output and filenames,
            so ordering is unimportant but uniqueness is important.
        save_path : str
            S3 URI path of file to save to.
        write_info : str
            Brief description of write (for logging/debugging).
        src_path : str
            Path of tile in S3 (for metadata).

        Returns
        -------
        write_code : int
            Integer representing the result of the write attempt.
            2=success, 3=empty tile, 4=len mismatch tile.
        """
        write_code=0
        
        if isinstance(self.tmp_arr, np.ndarray):
            ax0, ax1, ax2 = self.tmp_arr.shape
            if ax0==len(self.col_names)+2:
                self.tile_df = pd.DataFrame(self.tmp_arr.reshape(ax0, ax1*ax2).T, 
                                  columns=self.col_names+['lon','lat'])
        elif isinstance(self.tmp_arr, dict):
            self.tile_df = pd.DataFrame(self.tmp_arr)
            ax1, ax0 = self.tile_df.shape
        else:
            col_list = [f'band_{i}' for i in range(1, len(self.col_names)+2+1)]
            self.tile_df =  self.tmp_arr[col_list]
            self.tile_df.columns = self.col_names+['lon','lat']
            ax1, ax0 = self.tile_df.shape
        
        del self.tmp_arr
        
        
        if ax0==len(self.col_names)+2:
            self.apply_value_filters()
            '''
            for int_col in self.int_col_names:
                self.tile_df[int_col] = self.tile_df[int_col].astype(int)
            '''
            if self.tile_df.shape[0]>0:
                if self.verbose: print ('write')
                s3rw.write_parquet_s3(
                    data_dict=self.tile_df, 
                    s3_uri=save_path,
                    write_info=write_info,
                    partition_cols=['ecoregionCode'],
                    source_path=src_path,
                    )
                write_code=2
                
            # Empty tile, write info to Dynamo table.
            else:
                self.add_emptytile_to_db(os.path.basename(src_path))
                write_code=3
        else:
            if self.verbose: print (f'Col len mismatch: {ax0}')
            self.add_emptytile_to_db(os.path.basename(src_path))
            write_code=4
        
        
        
        return write_code
    
    def add_emptytile_to_db(self, fname):
        pass
    
    def extract_from_tile(
            self,
            ind_list
            ):
        """
        Extract pixel values from tile and write them as individual samples to
        a parquet file.

        Parameters
        ----------
        ind_list : list
            List containing integers: x pixel, y pixel, tile count to indicate
            where to pull the tile from and to keep track of where this tile
            is in the overall extraction.

        Returns
        -------
        None
        """
        i, j, total_count = ind_list
        if self.verbose: 
            pos_str = f'({i*self.stride}, {j*self.stride})'
            tot_str = f'({self.rows}, {self.cols})'
            print(f'Reading array #{total_count} at {pos_str} of {tot_str}')
        
        self.tmp_arr = self.ds.ReadAsArray(xoff=j*self.stride, 
                                           yoff=i*self.stride, 
                                           xsize=self.stride,
                                           ysize=self.stride)
        
        write_count=self.formatting_str.format(total_count)
        save_path=f'{self.pq_write_path}/{self.outname_format}_{write_count}.parquet'
        write_info=f'writing extracted pixels to parquet (tile {total_count})'
        src_path=self.vrt_uri
        
        self.filter_and_save_tile(
                count=total_count,
                save_path=save_path,
                write_info=write_info,
                src_path=src_path
                )
    
    def extract_pixel_values(
            self,
            stride,
            num_workers=None,
            use_ray=False,
            ):
        """
        Tile extraction driver. This will generate the tile info needed for
        extract_from_tile to actually do the pixel value extraction. Also
        chunks the tiles for Ray parallelization, if desired.
        
        Parameters
        ----------
        stride : int
            Pixel stride size.
        num_workers : int, optional
            The number of workers available, or the number of chunks the 
            extraction should be split into. Must not be None if using Ray.
        use_ray : bool, optional
            Whether to use Ray or to instead extract from tiles sequentially. 
            The default is False.
            
        Returns
        -------
        None
        """
        self.stride = stride
        self.ds = gdal.Open(self.vrt_read_path)
        
        self.chunk_info()
        
        ind_list = []
        for i in range(self.n_chunks_x):
            for j in range(self.n_chunks_y):
                ind_list.append([i, j, i*self.n_chunks_x+j])
                
        if use_ray:
            assert num_workers is not None
            
            chunked_ind_list = np.array_split(ind_list, num_workers)
            
            @ray.remote
            def extract_from_tile_ray(ind_chunk):
                for inds in ind_chunk:
                    self.extract_from_tile(inds)
            
            res = [extract_from_tile_ray.remote(ind_chunk) for ind_chunk in chunked_ind_list]
            ray.get(res)
        
        else:
            for inds in ind_list:
                self.extract_from_tile(inds)
        
        del self.ds
    
    # Define vars needed for tiling.
    def chunk_info(self):
        
        # Force tiles equal to chunk size.
        if self.stride==-1:
            samplefile = gdal.Open(self.ds.GetFileList()[-1])
            block_size = samplefile.GetRasterBand(1).GetBlockSize()
            self.stride = block_size[0]
        
        self.rows, self.cols = self.ds.RasterYSize, self.ds.RasterXSize
        
        self.n_chunks_x = int(np.floor(self.rows/self.stride))
        self.n_chunks_y = int(np.floor(self.cols/self.stride))
        
        n_chunk_len = str(len(str(self.n_chunks_x*self.n_chunks_y)))
        self.formatting_str = '{0:0>'+n_chunk_len+'}'
        

class RasterExtractionMultiVRT(RasterExtraction):
    """
    Class for building VRTs for tiles of input layers and extracting values 
    for training into a parquet dataset.
    
    Parameters
    ----------
    vrt_uri : str, required
        URI location of folder of VRTs in S3 (even if the VRTs do not exist yet).
    pq_uri : str, required
        URI location of folder of where parquet files will be written to in S3.
    run_name : str, required
        Extraction run name.
    flist : list, required
        List of string file names that form the input layers, where the order
        matches col_names.
    col_names : list, required
        List of string column names for resulting dataset, in the order the
        corresponding layers appear in the VRTs.
    target_names : list, required
        List of string column names that represent training targets.
    outname_format : str, optional
        Base formatting for the parquet filenames.
    target_bounds : list, optional
        List of dicts containing target label, lower bound, and upper bound 
        (either bound can be None). If provided, these bounds will be used
        to filter pixels that are extracted. 
        Ex: [{'target':'gediRh98', 'lbound':None, 'ubound':80}, ...]
    verbose : bool, optional
        Whether or not the extraction process should speak in the console.
    """
    
    def strip_path(self, fullpath):
        path, fname = os.path.split(fullpath)
        name, ext = os.path.splitext(fname)
        return path, name, ext
    
    def build_layer_vrt(
            self,
            vrt_res,
            tile_size,
            overwrite=False,
            ):
        """
        Creates VRTs from a file list and tile size, where each VRT represents
        one tile of input layers.
        
        Parameters
        ----------
        vrt_res : float or int
            Resultion of resulting VRT.
        tile_size : float or int
            Size of the (square) tiles in degrees. Must be divide evenly into 
            both the total lon and total lat of the surrounding boundaries.
        overwrite : bool
            Whether to overwrite existing vrts with exact name matches.
        Returns
        -------
        None
        """
        _, bbox_list, id_list = gen_bbox_and_ID(tile_size=tile_size)
        if not overwrite:
            existing_paths = s3rw.s3_listdir(
                s3_uri=self.vrt_uri,
                ext_filter='.vrt',
                return_format='paths',
                )
        
        N_total = len(id_list)
        for i, (bbox, id_) in enumerate(zip(bbox_list, id_list)):
            if self.verbose: print (f'Writing VRT for {id_} ({i+1}/{N_total}).')
            
            write_key = f'{self.vrt_key}{self.run_name}_{id_}.vrt'
            #write_key = s3rw.uri_vsis_swap(write_key, force='vsis')
            
            if not overwrite:
                if write_key in existing_paths:
                    continue
            
            write_vrt_to_s3(bucket=self.vrt_bucket,
                            key=write_key,
                            write_info=f'writing {write_key}',
                            flist=self.flist, 
                            vrt_res=vrt_res,
                            num_bands=len(self.col_names),
                            separate=True,
                            bbox=bbox
                            )
    
    def form_array_rasterio(self, read_path):
        band_datasets = rioxarray.open_rasterio(
            read_path, 
            chunks=True, 
            lock=False, 
            band_as_variable=True
            ) 
        
        import xarray
        
        arr = []
        for i in range(1, len(self.col_names)+1):
            na = xarray.DataArray(band_datasets[f'band_{i}'])
            print (band_datasets.to_dataframe())
            arr.append(na.to_numpy())
        arr = np.array(arr)
        
        self.tmp_arr = arr
    
    def form_array_gdal(self, read_path):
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
            
            col_name = self.fname_cypher[fname]
            all_data[col_name] = arr
        
        # Obtain lat/lon info and add to the dictionary.
        with rasterio.open(read_path) as r_ds:
            width, height = r_ds.width, r_ds.height
            affine = r_ds.transform
        col, row = np.meshgrid(np.arange(width), np.arange(height))
        lon, lat = rasterio.transform.xy(affine, row, col, offset='center')
        all_data['lon'] = np.array(lon).flatten()
        all_data['lat'] = np.array(lat).flatten()
        
        self.tmp_arr = all_data
        
        return True
    
    def extract_from_tile(
            self,
            tile_uri,
            tile_name,
            count,
            ):
        """
        Extract pixel values from tile and write them as individual samples to
        a parquet file.

        Parameters
        ----------
        tile_uri : str
            S3 URI of VRT corresponding to a tile to extract from.
        tile_name : str
            Raw name of tile being processed.
        count : int
            Index of where this tile is in the overall extraction.

        Returns
        -------
        None
        """
        self.tile_name = tile_name
        verb_str = f'tile #{count} ({tile_name})'
        if self.verbose: print(f'Extracting from {verb_str}')
        
        latlon_ind = tile_name.index('LON')
        latlon_str = tile_name[latlon_ind:latlon_ind+len('LONX000_LATX00')]
        
        read_path = s3rw.uri_vsis_swap(tile_uri)
        
        vrt_exists = self.form_array_gdal(read_path)
        
        if not vrt_exists:
            # File doesn't exist i.e. write code corresponding to empty tile.
            return 3
        
        write_count=self.formatting_str.format(count)
        save_path=f'{self.pq_write_path}/{self.outname_format}_{write_count}_{latlon_str}.parquet'
        write_info=f'writing extracted pixels to parquet for {verb_str}'
        
        write_code = self.filter_and_save_tile(
                        count=count,
                        save_path=save_path,
                        write_info=write_info,
                        src_path=tile_uri
                        )
        
        return write_code
    
    def extract_pixel_values(
            self,
            ddb_name,
            ddb_emptytiles_name,
            num_workers,
            ):
        """
        Tile extraction driver. This will generate the tile info needed for
        extract_from_tile to actually do the pixel value extraction.
        
        The parallelization will give each Ray worker a new tile to process
        as soon as it has completed the previous tile, and progress (in-progress
        and completed tiles) are tracked in a DynamoDB table.
        
        Parameters
        ----------
        ddb_name : str, required
            Name for the DynamoDB progress database.
        ddb_emptytiles_name : str, required
            Name for the DynamoDB empty tiles tracker database.
        num_workers : int, required
            Number of workers for Ray to use to process tiles.

        Returns
        -------
        None
        """
        self.ddb_name = ddb_name
        self.ddb_emptytiles_name = ddb_emptytiles_name
        
        ddb_empty = self.create_db(self.ddb_name)
        self.create_db(self.ddb_emptytiles_name)
        
        vrt_keys, bucket_name = s3rw.s3_listdir(
            s3_uri=self.vrt_uri,
            ext_filter='.vrt',
            return_format='paths'
            )
        
        n_tiles = len(vrt_keys)
        self.formatting_str = '{0:0>'+str(len(str(n_tiles)))+'}'
        if self.verbose: print (f'Total # of tiles:{n_tiles}')
        
        handler_actor = FileHandlerDynamo(
                ddb_name=self.ddb_name,
                source_uri=self.vrt_uri,
                source_ext='.vrt',
                verbose=True,
                )
        
        if not ddb_empty:
            handler_actor.purge_active()
        
        @ray.remote
        def process_messages():
            
            while True:
                tile_fname, ind = handler_actor.get_next_file()
                
                # No more tiles to process.
                if tile_fname is None:
                    all_complete = handler_actor.db_processing_check()
                    print ('Waiting for all tiles to finish.')
                    # All tiles are fully processed.
                    if all_complete:
                        break
                    
                    # More tiles are being processed, so wait to check again.
                    else:
                        sleep(5)
                        continue
                else:
                    print (tile_fname)
                
                if not self.empty_tile_check(tile_fname):
                    key = f'{self.vrt_uri}{tile_fname}'
                    name = self.strip_path(key)[1]
                    write_code = self.extract_from_tile(
                                    tile_uri=key,
                                    tile_name=name,
                                    count=ind
                                    )
                else:
                    write_code=3
                    
                handler_actor.update_progdb(tile_fname, 
                                            code=write_code)
        
        workers = [process_messages.remote() for _ in range(num_workers)]
        ray.get(workers)
    
    def extract_pixel_values_direct(
            self,
            num_workers=None,
            use_ray=False,
            ):
        """
        Tile extraction driver which gets tasks directly from the VRT location
        in S3. This version is parallelizable just as extract_pixel_values is,
        however each worker will process roughly the same number of tiles, 
        regardless of whether or not the workloads are actually equal.
        
        Parameters
        ----------
        num_workers : int, optional
            The number of workers available, or the number of chunks the 
            extraction should be split into. Must not be None if using Ray.
        use_ray : bool, optional
            Whether to use Ray or to instead extract from tiles sequentially. 
            The default is False.

        Returns
        -------
        None
        """
        vrt_keys, bucket_name = s3rw.s3_listdir(
            s3_uri=self.vrt_uri,
            ext_filter='.vrt',
            return_format='paths'
            )
        fnames = [self.strip_path(key)[1] for key in vrt_keys]
        
        n_tiles = len(vrt_keys)
        
        self.formatting_str = '{0:0>'+str(len(str(n_tiles)))+'}'
        if self.verbose: print (f'Total # of tiles:{n_tiles}')
        
        payload_list = []
        for ind, (key, name) in enumerate(zip(vrt_keys, fnames)):
            kwarg_dict = {'tile_uri':key,
                          'tile_name':name,
                          'count':ind}
            payload_list.append(kwarg_dict)
        
        if use_ray:
            assert num_workers is not None
            
            chunked_payload_list = np.array_split(payload_list, num_workers)
            
            @ray.remote
            def extract_from_tile_ray(payload_chunk):
                for pdict in payload_chunk:
                    self.extract_from_tile(**pdict)
            
            res = [extract_from_tile_ray.remote(payload_chunk) for payload_chunk in chunked_payload_list]
            ray.get(res)
        
        else:
            for pdict in payload_list:
                self.extract_from_tile(**pdict)
    
    
    def add_emptytile_to_db(self, fname):
        db_client = boto3.client('dynamodb',region_name='us-west-2')
        db_client.put_item(
            TableName=self.ddb_emptytiles_name,
            Item={
                'file':{'S':fname}
                }
            )
    
    def empty_tile_check(self, tile_fname):
        """
        Check fixed DynamoDB table for this file name. If it is found, then
        the file has previously been determined to be empty, and therefore we
        can skip the extraction attempt on it.
        """
        
        if not self.db_exists(self.ddb_emptytiles_name):
            self.create_db(self.ddb_emptytiles_name)
        
        db_client = boto3.client('dynamodb',region_name='us-west-2')
        
        try:
            response = db_client.get_item(
                TableName=self.ddb_emptytiles_name,
                Key={
                'file': {'S': tile_fname},
                }
                )
        except db_client.exceptions.ResourceNotFoundException:
            return False
        
        return 'Item' in response
    
    def db_exists(self, table_name):
        db_client = boto3.client('dynamodb',region_name='us-west-2')
        
        try:
            db_client.describe_table(TableName=table_name)
            return True
        except db_client.exceptions.ResourceNotFoundException:
            if self.verbose: print ('Table not found.')
            return False
    
    def create_db(self, table_name):
        
        try:
            db_client = boto3.client('dynamodb',region_name='us-west-2')
            db_client.create_table(
                AttributeDefinitions=[
                    {
                        'AttributeName': 'file',
                        'AttributeType': 'S'
                    },
                ],
                TableName=table_name,
                KeySchema=[
                    {
                        'AttributeName': 'file',
                        'KeyType': 'HASH'
                    },
                ],
                Tags=[
                    {
                        'Key': 'project_name',
                        'Value': 'global_carbon'
                        },
                    ],
                BillingMode='PAY_PER_REQUEST',
                )
            
            waiter = db_client.get_waiter('table_exists')
            waiter.wait(
                TableName=table_name,
                WaiterConfig={
                    'Delay': 10,
                    'MaxAttempts': 25
                }
            )
            return True
        except db_client.exceptions.ResourceInUseException:
            if self.verbose: print ('Table already exists.')
            
            db_resource = boto3.resource('dynamodb',region_name='us-west-2')
            table = db_resource.Table(table_name)
            
            return table.item_count == 0
        
    
    

class RasterExtractionCD(RasterExtractionMultiVRT):
    """
    Raster extraction for Change Detection models. The key difference being
    that there is an extra layer for filtering (activity) and that when
    we do point extraction we must build samples from pairs of pixels.
    
    Parameters
    ----------
    sample_pct : float
        Value in [0, 1] representing the number of samples to take from each
        tile as a percent of the total per tile.
    """
    
    def __init__(self, sample_pct=1, *args, **kwargs):
        super(RasterExtractionCD, self).__init__(*args, **kwargs)
        self.sample_pct = sample_pct
    
    def create_pairs(self):
        # Duplicate self.tile_df
        dupe_df = self.tile_df.copy()
        
        # Randomize order of duplicate
        # Rename all columns to append a "2"
        dupe_df = dupe_df.sample(frac=1).reset_index(drop=True)
        
        dupe_df = dupe_df[self.data_names+['agb']]
        dupe_df = dupe_df.drop(['activity'], axis=1)
        
        rename_dict = {}
        for name in self.data_names:
            rename_dict[name] = f'{name}_2'
        rename_dict['agb'] = 'agb_2'
        
        dupe_df = dupe_df.rename(columns=rename_dict)
        
        
        
        # Add the new columns to self.tile_df
        self.tile_df = pd.concat([self.tile_df, dupe_df], axis=1).reindex(self.tile_df.index)
        
        # Make half of the samples have delta AGB = 0.
        dfupdate=self.tile_df.sample(frac=0.5)
        for oldname, newname in list(rename_dict.items()):
            dfupdate[newname]=dfupdate[oldname]
        self.tile_df.update(dfupdate)
        update_list = dfupdate.index.tolist()
        
        # Create a separate agb_target column that is the difference between
        # agb and agb_2, and remove the originals
        self.tile_df['agb_target'] = (self.tile_df['agb_2'] - self.tile_df['agb'])/10 #scale factor of 10
        self.tile_df = self.tile_df.drop(['agb', 'agb_2', 'activity'], axis=1)
        
        # Select samples randomly up to sample_pct of the total number of samples.
        self.tile_df = self.tile_df.sample(frac=self.sample_pct)
        
    
    
    # Only drop rows where all target values are missing or any input data is missing.
    def custom_dropna(self):
        self.tile_df = self.tile_df.dropna()
        '''
        self.tile_df = self.tile_df.dropna(
            subset=self.data_names, 
            how='any', 
            axis=0
            )
        self.tile_df = self.tile_df.dropna(
            subset=self.target_names, 
            how='all', 
            axis=0
            )
        '''
        
        
    # Filter targets for given bounds.
    def apply_value_filters(self):
        self.tile_df = self.tile_df[(self.tile_df!=-9999.0)]
        self.tile_df = self.tile_df.loc[~(self.tile_df==0).all(axis=1)]
        
        # Activity filter: is the label 'activity' correct, and is the value 0 correct?
        self.tile_df = self.tile_df[(self.tile_df['activity']==0)]
        
        self.custom_dropna()
        
        
    def filter_and_save_tile(
            self,
            count,
            save_path,
            write_info,
            src_path,
            ):
        """
        Create DataFrame from tile array, apply upper and lower bound filters
        on targets (if any provided), and then, if there are values remaining,
        write to a parquet file in S3.

        Parameters
        ----------
        count : int
            Index of current tile. This is only for verbose output and filenames,
            so ordering is unimportant but uniqueness is important.
        save_path : str
            S3 URI path of file to save to.
        write_info : str
            Brief description of write (for logging/debugging).
        src_path : str
            Path of tile in S3 (for metadata).

        Returns
        -------
        write_code : int
            Integer representing the result of the write attempt.
            2=success, 3=empty tile, 4=len mismatch tile.
        """
        write_code=0
        
        if isinstance(self.tmp_arr, np.ndarray):
            ax0, ax1, ax2 = self.tmp_arr.shape
            if ax0==len(self.col_names)+2:
                self.tile_df = pd.DataFrame(self.tmp_arr.reshape(ax0, ax1*ax2).T, 
                                  columns=self.col_names+['lon','lat'])
        elif isinstance(self.tmp_arr, dict):
            self.tile_df = pd.DataFrame(self.tmp_arr)
            ax1, ax0 = self.tile_df.shape
        else:
            col_list = [f'band_{i}' for i in range(1, len(self.col_names)+2+1)]
            self.tile_df =  self.tmp_arr[col_list]
            self.tile_df.columns = self.col_names+['lon','lat']
            ax1, ax0 = self.tile_df.shape
        
        
        # print (f'TMP column names: {list(self.tmp_arr.keys())}')
        
        del self.tmp_arr
        
        # print (f'Column names: {self.tile_df.columns}')
        # print (f'Given column num: {len(self.col_names)}')
        # print (f'Given column names: {self.col_names}')
        
        if ax0==len(self.col_names)+2:
            self.apply_value_filters()
            if self.tile_df.shape[0]>0:
                
                self.create_pairs()
                
                if self.verbose: print ('write')
                s3rw.write_parquet_s3(
                    data_dict=self.tile_df, 
                    s3_uri=save_path,
                    write_info=write_info,
                    source_path=src_path,
                    )
                write_code=2
                
            # Empty tile, write info to Dynamo table.
            else:
                self.add_emptytile_to_db(os.path.basename(src_path))
                write_code=3
        else:
            if self.verbose: print (f'Col len mismatch: {ax0}')
            self.add_emptytile_to_db(os.path.basename(src_path))
            write_code=4
        
        return write_code
    


