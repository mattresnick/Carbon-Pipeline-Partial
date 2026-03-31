
import os
import pickle
import sys
import time

import dask.dataframe as dd
import matplotlib.pyplot as plt
import missingno as msno
import numpy as np
import pandas as pd
import urllib3
from joblib import Parallel, delayed
from sklearn.preprocessing import (
    StandardScaler,
)
from sklearn.ensemble import (
    RandomForestRegressor,
)
from sklearn.model_selection import cross_val_score

sys.path.append('/home/ubuntu/a2105_global100')
from a2105_global100.gedi_functions import gedi_l2a_v2_extract

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


start = time.time()
os.chdir("/data3")
# os.chdir("E:\global_100m")

bbox = [-180, -90, 180, 90]
path_in = '/data3/gedi_l2a_v2/*.h5'
out_prefix = 'gedi_l2a_default/Default_'
gedi_l2a_v2_extract(path_in, bbox, out_prefix)

print(time.time() - start)
