import os
import json
import sys

from osgeo import gdal
import ray

from .raster_extraction import RasterExtractionMultiVRT, RasterExtractionCD, write_vrt_to_s3
from ..utils import s3_read_write as s3rw

ray.init()
gdal.UseExceptions()

CONFIG_PATH = None
CDTEST = None
BOUNDS = None

def make_layer(
        fpath, 
        newpath, 
        vrtfname, 
        flist, 
        res,
        include_expr=None,
        exclude_expr=None,
        single_file=None,
        vrt_creation_mode=True,
        ):
    """
    If an input location in the spec file is a folder containing inputs you
    wish to consolidate into one layer, use this function to do so.
    
    Parameters
    ----------
    fpath : str, required
        S3 location (vsis3) of folder to be wrapped into a VRT.
    newpath : str, required
        Location (vsis or URI) for VRT to be written to.
    vrtfname : str, required
        Name of new VRT.
    flist : list, required
        Original list of all input layers.
    res : float
        Resolution read from spec file.
    include_expr : list, optional
        List of strings that would be in the file names of files to include.
    exclude_expr : list, optional
        List of strings that would be in the file names of files to exclude,
        once the included strings are filtered.
    
    Returns
    -------
    flist : list
        Amended flist with location of the new VRT instead of the original folder.
    """
    new_fpath = f'{newpath}{vrtfname}.vrt'
    layer_ind = flist.index(fpath)
    flist[layer_ind] = s3rw.uri_vsis_swap(new_fpath, force='vsis')
    
    if not vrt_creation_mode:
        return flist
    
    print (f'Creating {new_fpath} from {fpath}.')
    
    # First, check that we haven't already produced the new VRT.
    try:
        newloc_files, _ = s3rw.s3_listdir(
            newpath, 
            ext_filter='.vrt', 
            return_format='basenames'
            )
        if f'{vrtfname}.vrt' in newloc_files:
            print (f'{vrtfname}.vrt exists, skipping it.')
            return flist
    except Exception as e:
        # New location doesn't exist yet.
        pass
    
    # Surface level (folder of files).
    if include_expr is None and exclude_expr is None and single_file is None:
        input_flist, _ = s3rw.s3_listdir(fpath, return_format='basenames')
        input_flist = [f'{fpath}{f}' for f in input_flist]
    # Recursive (folder of folders of files).
    elif include_expr is None and exclude_expr is None and single_file is not None:
        input_flist = [single_file]
    else:
        raw_input_flist, input_bucket = s3rw.s3_listdir(
            fpath, 
            ext_filter='.tif',
            return_format='paths')
        
        # Include and exclude expressions.
        input_flist = []
        for input_path in raw_input_flist:
            add_path = True
            for i_expr in include_expr:
                add_path = (i_expr in input_path) and add_path
                    
            for e_expr in exclude_expr:
                add_path = (e_expr not in input_path) and add_path
                        
            if add_path:
                input_flist.append(os.path.join(f'/vsis3/{input_bucket}',input_path))
    
    bucket, write_key = s3rw.parse_uri(new_fpath)
    
    write_vrt_to_s3(bucket=bucket,
                    key=write_key,
                    write_info=f'writing {write_key}',
                    flist=input_flist, 
                    vrt_res=res,
                    separate=False
                    )
    return flist



def tree_height_extraction(cf):
    flist = cf['fList']
    target_flist = cf['targetfList']
    target_names = cf['targetNames']
    
    vrt_uri=f'{cf["baseURI"]}/{cf["extractionPurpose"]}/{cf["vrtResName"]}/vrts/{cf["specName"]}/'
    
    if cf['targetMerge']=='True':
        target_vrt_uri=vrt_uri[:-1] + '_targets/'
        target_vrt_list = [f'{target_vrt_uri}{t}.vrt' for t in target_names]
        
        for tvrt in target_vrt_list:
            flist.append(s3rw.uri_vsis_swap(tvrt))
        
        if cf['genTargetVRTs']=='True':
            for i in range(0, len(target_flist), 2):
                tvrt = target_vrt_list[int(i/2)]
                bucket, write_key = s3rw.parse_uri(tvrt)
                
                target_pair_flist = target_flist[i:i+1]
                
                write_vrt_to_s3(bucket=bucket,
                                key=write_key,
                                write_info=f'writing {write_key}',
                                flist=target_pair_flist, 
                                vrt_res=cf['vrtRes'],
                                separate=False
                                )
    else:
        flist.extend(target_flist)
    
    
    flist.append(cf['ecoRegionsFile'])
    
    extractor = RasterExtractionMultiVRT(
        vrt_uri=vrt_uri,
        pq_uri=vrt_uri.replace('vrts','pqs'),
        run_name=cf['specName'],
        flist=flist,
        col_names=cf['colNames'],
        target_names=target_names,
        outname_format='tile',
        target_bounds=BOUNDS,
        verbose=True,
        )
    
    if cf['genDataVRTs']=='True':
        extractor.build_layer_vrt(vrt_res=cf['vrtRes'],
                                  tile_size=cf['tileSize'],
                                  overwrite=False,
                                  )
    
    if cf['extractValues']=='True':
        extractor.extract_pixel_values(
                ddb_name=cf['progDBName'],
                ddb_emptytiles_name=cf['emptyTilesDBName'],
                num_workers=cf['numWorkers'],
                )

def change_detection_extraction(cf):
    flist = cf['fList']
    target_flist = cf['targetfList']
    target_names = cf['targetNames']
    
    vrt_base = f'{cf["baseURI"]}/{cf["extractionPurpose"]}/{cf["vrtResName"]}/{cf["targetYear"]}/vrts'
    vrt_uri=f'{vrt_base}/{cf["specName"]}/'
    vrt_extras = f'{vrt_base}/extra_input_layers/'
    
    if CDTEST:
        # This value needs to be passed to the extractor since 
        # there isn't a raster for agb yet.
        
        # For now, I'm just going to repeat one of the input layers.
        #target_flist = [cf['fList'][0]]
        flist.extend(target_flist)
        pass
    else:
        flist.extend(target_flist)
    
    # Check for any paths that don't lead to files. If they instead lead to a 
    # folder, create a VRT from its contents and replace the folder path with 
    # the new VRT path in the flist.
    for fpath in flist:
        name_ind = flist.index(fpath)
        vrtfname = cf['colNames'][name_ind]
        f_ext = os.path.splitext(fpath)[1]
        
        make_new_layer, single_file = True, None
        
        if fpath[-1]=='/' and vrtfname[:3]=='HLS':
            include_term = f'_{vrtfname[4:]}_'
            include_expr=[include_term]
            exclude_expr=['_std_']
        elif fpath[-1]=='/' and vrtfname[:4]=='ALOS':
            include_term = f'_{vrtfname[5:]}_'
            include_expr=[include_term]
            exclude_expr=[]
        elif fpath[-1]=='/' and vrtfname[:3]=='DEM':
            include_term = '_DEM_'
            include_expr=[include_term]
            exclude_expr=[]
        elif fpath[-1]=='/':
            include_expr=None
            exclude_expr=None
        elif f_ext=='.tif' or f_ext=='.tiff':
            single_file = fpath
            include_expr=None
            exclude_expr=None
        else:
            make_new_layer = False
        
        if make_new_layer:
            flist = make_layer(
                        fpath=fpath, 
                        newpath=vrt_extras, 
                        vrtfname=vrtfname, 
                        flist=flist, 
                        res=cf['vrtRes'],
                        include_expr=include_expr,
                        exclude_expr=exclude_expr,
                        single_file=single_file,
                        vrt_creation_mode=cf['genDataVRTs']=='True',
                        )
    
    # Create extractor object.
    extractor = RasterExtractionCD(
        vrt_uri=vrt_uri,
        pq_uri=vrt_uri.replace('vrts','pqs'),
        run_name=cf['specName'],
        flist=flist,
        col_names=cf['colNames'],
        target_names=target_names,
        outname_format='tile',
        target_bounds=BOUNDS,
        verbose=True,
        )
    
    if cf['genDataVRTs']=='True':
        extractor.build_layer_vrt(vrt_res=cf['vrtRes'],
                                  tile_size=cf['tileSize'],
                                  overwrite=False,
                                  )
    
    if cf['extractValues']=='True':
        extractor.extract_pixel_values(
                ddb_name=cf['progDBName'],
                ddb_emptytiles_name=cf['emptyTilesDBName'],
                num_workers=cf['numWorkers'],
                )

def main():
    global CONFIG_PATH, CDTEST, BOUNDS
        
    assert len(sys.argv)==4, 'script missing arguments'
    CONFIG_PATH = sys.argv[1]
    CDTEST = sys.argv[2]
    BOUNDS = sys.argv[3]

if __name__=='__main__':
    main()

    with open(CONFIG_PATH,'r') as f:
        cf = json.load(f)
    
    # Must update config to fit new variable reference paradigm!
    if cf['extractionPurpose'] == 'CanopyHeight':
        tree_height_extraction(cf)
        
    elif cf['extractionPurpose'] == 'ChangeDetection':
        change_detection_extraction(cf)
    
    
    
