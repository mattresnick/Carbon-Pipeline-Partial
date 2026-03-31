import os
import subprocess
import sys
import time

import requests as r
import urllib3
from joblib import Parallel, delayed

sys.path.append('/data4/a2105_global100')
from a2105_global100.gedi_functions import gedi_l2a_v2_extract

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def get_gedi_data(i_file, link_file, gedi_default_path, gedi_tmp_path):
    if os.path.isfile(i_file):
        pass
    else:
        if link_file[-2:] == 'h5':
            cmmd = f"python /data4/a2105_global100/external/DAACDataDownload.py " \
                   f"-dir {gedi_tmp_path} -f {link_file}"
            subprocess.check_output(cmmd, shell=True)
            print(f'done: {link_file}')
            bbox = [-180, -90, 180, 90]
            out_prefix = f'{gedi_default_path}/Default_'
            gedi_l2a_v2_extract(f"{gedi_tmp_path}/{os.path.basename(link_file)}", bbox, out_prefix)
            basename = os.path.basename(link_file)
            base_main, _ = os.path.splitext(basename)
            out_pqt = f"{out_prefix}{base_main}.pqt"
            assert i_file == out_pqt, 'something wrong...'
            if os.path.isfile(i_file):
                # cmmd = f"aws s3 cp {i_file} s3://access-jpl-xu-sagemaker-01/"
                os.remove(f"{gedi_tmp_path}/{os.path.basename(link_file)}")


start = time.time()
os.chdir("/data3")

gedi_default_path = "gedi_l2a_default"
gedi_tmp_path = "tmp"

minx = -180
miny = -90
maxx = 180
maxy = 90
bbox = f'{minx},{miny},{maxx},{maxy}'
cmr = "https://cmr.earthdata.nasa.gov/search/granules.json?pretty=true&provider=LPDAAC_ECS&page_size=2000&concept_id="
concept_ids = {'GEDI01_B.002': 'C1908344278-LPDAAC_ECS',
               'GEDI02_A.002': 'C1908348134-LPDAAC_ECS',
               'GEDI02_B.002': 'C1908350066-LPDAAC_ECS'}
page = 1
bbox = bbox.replace(' ', '')
cmr_response = r.get(f"{cmr}{concept_ids['GEDI02_A.002']}&bounding_box={bbox}&pageNum={page}").json()['feed']['entry']
while len(cmr_response) % 2000 == 0:
    page += 1
    cmr_response += r.get(
        f"{cmr}{concept_ids['GEDI02_A.002']}&bounding_box={bbox}&pageNum={page}").json()['feed']['entry']

link_lst = [f"{i_file['links'][0]['href']}" for i_file in cmr_response]
h5_lst = [f"{gedi_default_path}/Default_{os.path.splitext(i_file['producer_granule_id'])[0]}.pqt" for i_file in
          cmr_response]

Parallel(n_jobs=10)(
    delayed(get_gedi_data)(
        h5_lst[i], link_lst[i], gedi_default_path, gedi_tmp_path
    ) for i in range(len(h5_lst))
)

print(time.time() - start)
