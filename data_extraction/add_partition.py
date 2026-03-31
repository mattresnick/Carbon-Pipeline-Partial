import pandas as pd
import numpy as np
import ray

from ..utils import s3_read_write as s3rw

lst, bn = s3rw.s3_listdir('s3://ctrees-carbon-product/DataExtractions/CanopyHeight/100m/pqs/global_pixel_extraction/')
file_list = [f's3://{bn}/{f}' for f in lst]

N_total = len(lst)
ind_list = [str(i+1) for i in range(N_total)]
num_workers = 24

def process_file(ind, file_path):
    
    print (f'Processing {ind}/{N_total}.')
    
    df = pd.read_parquet(file_path)
    
    write_info=f'adding partition to {file_path}'
    s3rw.write_parquet_s3(
        data_dict=df, 
        s3_uri=file_path,
        write_info=write_info,
        partition_cols=['ecoregionCode'],
        source_path=file_path,
        )

@ray.remote
def run_chunk(chunk):
    for vals in chunk:
        process_file(vals[0],vals[1])


chunk_list = np.array_split(list(zip(ind_list, file_list)), num_workers)

res = [run_chunk.remote(c) for c in chunk_list]
ray.get(res)
