import glob
import os
import subprocess
import sys
import time

import urllib3
from joblib import Parallel, delayed

sys.path.append('/work/codes/a2105_global100')

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def build_overview(in_file):
    cmmd = f"gdaladdo -ro --config COMPRESS_OVERVIEW DEFLATE {in_file} 2 4 8 16 32"
    print(cmmd)
    subprocess.check_output(cmmd, shell=True)


if __name__ == "__main__":
    start = time.time()
    os.chdir("/work")

    in_files = glob.glob("output/global_004_glas_xgbbc/global_004_*.tif")
    Parallel(n_jobs=-1)(
        delayed(build_overview)(
            in_file
        ) for in_file in in_files)


