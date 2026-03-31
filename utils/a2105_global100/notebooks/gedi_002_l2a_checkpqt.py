# import modules
import os
import sys
import time

import dask.dataframe as dd
import numpy as np
import pandas as pd
import rioxarray
import urllib3
from joblib import Parallel, delayed
import glob

sys.path.append('/home/ubuntu/a2105_global100')
from a2105_global100.gedi_functions import field_lidar_overlap
from a2105_global100.ml_functions import reorganize_block_data

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def check_validity(file):
    try:
        _ = pd.read_parquet(file)
    except Exception as e:
        print(e.__class__)
        print("------------------- h5 file corrupted -------------------")
        os.remove(file)

if __name__ == "__main__":
    start = time.time()
    # os.chdir("/gedi1")
    os.chdir("/data2")
    gedi_path = [
        "gedi_l2a_default/Default_GEDI02_A_*.pqt"
    ]

    files = glob.glob(gedi_path[0])

    # Parallel(n_jobs=-1)(
    Parallel(n_jobs=-1, prefer="threads")(
            delayed(check_validity)(
            file
        ) for file in files)

    print(time.time() - start)
