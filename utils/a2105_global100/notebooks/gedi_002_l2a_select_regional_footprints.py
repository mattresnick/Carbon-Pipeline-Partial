# import modules
import os
import sys
import time

import numpy as np
import pandas as pd
import requests as r
import urllib3
from joblib import Parallel, delayed
from tqdm import tqdm

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def read_multi_pqt_power(in_file, minx, miny, maxx, maxy):
    try:
        df2b = pd.read_parquet(in_file)
        df2b = df2b[(df2b['lon'] >= minx) & (df2b['lon'] < maxx) &
                    (df2b['lat'] >= miny) & (df2b['lat'] < maxy)]
                    # & (df2b.modis_vcf >= 0) & (df2b.beam >= 5)]
        return df2b
    except Exception as e:
        return pd.DataFrame([])


if __name__ == "__main__":

    start = time.time()
    os.chdir("/work/yy/gedi_footprints/region_lat-24_lon-56")
    gedi_path = [
        "s3://access-jpl-xu-sagemaker-01/gedi_data/gedi_l2a_filtered"
    ]
    chunk_size = 300

    miny = -24.7878424554088426
    maxy = -24.5078375813487881
    minx = -56.4289322133655133
    maxx = -56.1424594692597978
    print(f"{miny}; {maxy}; {minx}; {maxx}")

    bbox = f'{minx},{miny},{maxx},{maxy}'
    cmr = "https://cmr.earthdata.nasa.gov/search/granules.json?pretty=true&provider=LPDAAC_ECS&page_size=2000&concept_id="
    concept_ids = {'GEDI01_B.002': 'C1908344278-LPDAAC_ECS',
                   'GEDI02_A.002': 'C1908348134-LPDAAC_ECS',
                   'GEDI02_B.002': 'C1908350066-LPDAAC_ECS'}
    page = 1
    bbox = bbox.replace(' ', '')
    cmr_json = r.get(f"{cmr}{concept_ids['GEDI02_A.002']}&bounding_box={bbox}&pageNum={page}").json()
    if 'feed' in cmr_json:
        cmr_response = cmr_json['feed']['entry']
        while len(cmr_response) % 2000 == 0:
            page += 1
            cmr_json = r.get(f"{cmr}{concept_ids['GEDI02_A.002']}&bounding_box={bbox}&pageNum={page}").json()
            if 'feed' in cmr_json:
                cmr_response += cmr_json['feed']['entry']
            else:
                break
    else:
        cmr_response = []

    if len(cmr_response) > 0:
        h5_lst = [f"{gedi_path[0]}/Filtered_{os.path.splitext(i_file['producer_granule_id'])[0]}.pqt" for i_file in cmr_response]
        n_rand = np.arange(len(h5_lst))
        df2_lst = Parallel(n_jobs=10, prefer='threads')(
            delayed(read_multi_pqt_power)(
                h5_lst[i_rand], minx, miny, maxx, maxy
            ) for i_rand in tqdm(n_rand, desc="Read pqt")
        )
        df2 = pd.concat(df2_lst, axis=0, ignore_index=True)
        # df2.to_parquet(f"gedi_002_l2av2_df.pqt")
        df2.to_csv(f"gedi_002_l2av2_df.csv")

    print(time.time() - start)
