# import modules
import glob
import os
import random
import subprocess
import sys
import time

import dask
import numpy as np
import pandas as pd
import requests as r
import rioxarray
import urllib3
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.append('/data4/a2105_global100')
from a2105_global100.gedi_functions import field_lidar_overlap
from a2105_global100.ml_functions import reorganize_block_data

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def footprint_to_pixel(block_id, chunksize, path_tif, df2_path, dist, out_name):
    arr_patch, y1, x1, crs = reorganize_block_data(
        block_id,
        chunksize,
        path_tif,
        bands=[0, ],
        patchsize=(1, 1),
        strides=(1, 1),
    )
    arr_table = arr_patch.numpy().reshape(-1, arr_patch.shape[-1])
    print(arr_table.shape)
    start = time.time()
    miny = np.min(arr_table[:, -2]) - dist
    maxy = np.max(arr_table[:, -2]) + dist
    minx = np.min(arr_table[:, -1]) - dist
    maxx = np.max(arr_table[:, -1]) + dist

    files = glob.glob(df2_path)
    n_rand = np.arange(len(files))
    # np.random.shuffle(n_rand)
    df2_lst = Parallel(n_jobs=1, prefer='threads')(
        delayed(read_multi_pqt)(
            files[i_rand], minx, miny, maxx, maxy
            # ) for i_rand in n_rand
        ) for i_rand in tqdm(n_rand, desc="Read pqt")
    )
    # df2_lst = []
    # for file in files:
    #     df2b = pd.read_parquet(file)
    #     df2b = df2b[(df2b['lon'] >= minx) & (df2b['lon'] < maxx)]
    #     df2b = df2b[(df2b['lat'] >= miny) & (df2b['lat'] < maxy)]
    #     df2_lst.append(df2b)
    df2 = pd.concat(df2_lst, axis=0, ignore_index=True)

    print(time.time() - start)
    print(df2.shape)
    df3 = field_lidar_overlap(df2, arr_table[:, -2:], yx_col1=['lat', 'lon'],
                              max_distance=dist, p=2, thres=2,
                              metrics=['mean', 'max'], keep_shape2=False)
    df3.to_parquet(f"{out_name}_{block_id[0]}_{block_id[1]}.pqt")


def footprint_to_grids_power(block_id, chunksize, path_tif, df2_path, dist, out_name):
    """
    Check granules from daac
    :param block_id:
    :param chunksize:
    :param path_tif:
    :param df2_path:
    :param dist:
    :param out_name:
    :return:
    """
    if os.path.isfile(f"{out_name}_{block_id[0]}_{block_id[1]}.pqt"):
        pass
    else:
        arr_patch, y1, x1, crs = reorganize_block_data(
            block_id,
            chunksize,
            path_tif,
            bands=[0, ],
            patchsize=(1, 1),
            strides=(1, 1),
        )
        arr_table = arr_patch.numpy().reshape(-1, arr_patch.shape[-1])
        # print(arr_table.shape)
        # start = time.time()
        miny = np.min(arr_table[:, -2]) - dist
        maxy = np.max(arr_table[:, -2]) + dist
        minx = np.min(arr_table[:, -1]) - dist
        maxx = np.max(arr_table[:, -1]) + dist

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
            # h5_lst = [f"{df2_path}/Default_{os.path.splitext(i_file['producer_granule_id'])[0]}.pqt" for i_file in cmr_response]
            h5_lst = [f"{df2_path}/Filtered_{os.path.splitext(i_file['producer_granule_id'])[0]}.pqt" for i_file in cmr_response]
            n_rand = np.arange(len(h5_lst))
            # np.random.shuffle(n_rand)
            df2_lst = Parallel(n_jobs=2, prefer='threads')(
                delayed(read_multi_pqt_power)(
                    h5_lst[i_rand], minx, miny, maxx, maxy
                ) for i_rand in n_rand
                # ) for i_rand in tqdm(n_rand, desc="Read pqt")
            )
            # df2_lst = []
            # for file in files:
            #     df2b = pd.read_parquet(file)
            #     df2b = df2b[(df2b['lon'] >= minx) & (df2b['lon'] < maxx)]
            #     df2b = df2b[(df2b['lat'] >= miny) & (df2b['lat'] < maxy)]
            #     df2_lst.append(df2b)
            df2 = pd.concat(df2_lst, axis=0, ignore_index=True)

            # print(time.time() - start)
            # print(df2.shape)
            if df2.shape[0] > 0:
                df3 = field_lidar_overlap(df2, arr_table[:, -2:], yx_col1=['lat', 'lon'],
                                          max_distance=dist, p=np.inf, thres=1,
                                          metrics=['mean', 'max'], keep_shape2=False)
                if df3.shape[0] > 0:
                    df3.to_parquet(f"{out_name}_{block_id[0]}_{block_id[1]}.pqt")


def footprint_to_grids_coverage(block_id, chunksize, path_tif, df2_path, dist, out_name):
    """
    Check granules from daac
    :param block_id:
    :param chunksize:
    :param path_tif:
    :param df2_path:
    :param dist:
    :param out_name:
    :return:
    """
    if os.path.isfile(f"{out_name}_{block_id[0]}_{block_id[1]}.pqt"):
        pass
    else:
        arr_patch, y1, x1, crs = reorganize_block_data(
            block_id,
            chunksize,
            path_tif,
            bands=[0, ],
            patchsize=(1, 1),
            strides=(1, 1),
        )
        arr_table = arr_patch.numpy().reshape(-1, arr_patch.shape[-1])
        # print(arr_table.shape)
        # start = time.time()
        miny = np.min(arr_table[:, -2]) - dist
        maxy = np.max(arr_table[:, -2]) + dist
        minx = np.min(arr_table[:, -1]) - dist
        maxx = np.max(arr_table[:, -1]) + dist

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
            # h5_lst = [f"{df2_path}/Default_{os.path.splitext(i_file['producer_granule_id'])[0]}.pqt" for i_file in cmr_response]
            h5_lst = [f"{df2_path}/Filtered_{os.path.splitext(i_file['producer_granule_id'])[0]}.pqt" for i_file in cmr_response]
            n_rand = np.arange(len(h5_lst))
            # np.random.shuffle(n_rand)
            df2_lst = Parallel(n_jobs=2, prefer='threads')(
                delayed(read_multi_pqt_coverage)(
                    h5_lst[i_rand], minx, miny, maxx, maxy
                ) for i_rand in n_rand
                # ) for i_rand in tqdm(n_rand, desc="Read pqt")
            )
            # df2_lst = []
            # for file in files:
            #     df2b = pd.read_parquet(file)
            #     df2b = df2b[(df2b['lon'] >= minx) & (df2b['lon'] < maxx)]
            #     df2b = df2b[(df2b['lat'] >= miny) & (df2b['lat'] < maxy)]
            #     df2_lst.append(df2b)
            df2 = pd.concat(df2_lst, axis=0, ignore_index=True)

            # print(time.time() - start)
            # print(df2.shape)
            if df2.shape[0] > 0:
                df3 = field_lidar_overlap(df2, arr_table[:, -2:], yx_col1=['lat', 'lon'],
                                          max_distance=dist, p=2, thres=3,
                                          metrics=['mean', 'max'], keep_shape2=False)
                if df3.shape[0] > 0:
                    df3.to_parquet(f"{out_name}_{block_id[0]}_{block_id[1]}.pqt")


def read_multi_pqt(in_file, minx, miny, maxx, maxy):
    df2b = pd.read_parquet(in_file)
    # df2b = df2b[(df2b.index >= minx) & (df2b.index < maxx)]
    df2b = df2b[(df2b['lon'] >= minx) & (df2b['lon'] < maxx)]
    df2b = df2b[(df2b['lat'] >= miny) & (df2b['lat'] < maxy)]
    df2b = df2b[df2b.modis_vcf >= 0]
    # df2b = df2b.reset_index()
    return df2b


def read_multi_pqt_power(in_file, minx, miny, maxx, maxy):
    try:
        df2b = pd.read_parquet(in_file)
        df2b = df2b[(df2b['lon'] >= minx) & (df2b['lon'] < maxx) &
                    (df2b['lat'] >= miny) & (df2b['lat'] < maxy) &
                    (df2b.modis_vcf >= 0) &
                    (df2b.beam >= 5)]
        return df2b
    except Exception as e:
        return pd.DataFrame([])


def read_multi_pqt_coverage(in_file, minx, miny, maxx, maxy):
    try:
        df2b = pd.read_parquet(in_file)
        df2b = df2b[(df2b['lon'] >= minx) & (df2b['lon'] < maxx) &
                    (df2b['lat'] >= miny) & (df2b['lat'] < maxy) &
                    (df2b.modis_vcf >= 0) &
                    (df2b.beam < 5)]
        return df2b
    except Exception as e:
        return pd.DataFrame([])


def read_default_pqt(in_file, minx, miny, maxx, maxy):
    try:
        # print(in_file)
        df2b = pd.read_parquet(in_file)
        # df2b = df2b[['lat', 'lon', 'rh2', 'rh5', 'rh10', 'rh25', 'rh50', 'rh75', 'rh90', 'rh95', 'rh98',
        #              'elev_lowest', 'elev_tandem', 'elev_srtm', 'elev_bias', 'num_modes', 'sensitivity', 'solar_elev',
        #              'beam', 'channel', 'delta_time', 'shot_number',
        #              'degrade_flag', 'surface_flag', 'landsat_vcf', 'modis_vcf', 'pft_class', 'region_class',
        #              'urban_fraction', 'water_persistence', 'energy_total', 'energy_lowest_mean', 'energy_lowest_std',
        #              'rh98_mean', 'rh98_std', 'selected_algo']]
        # df2b = df2b[(df2b.index >= minx) & (df2b.index < maxx)]
        df2b = df2b[(df2b['lon'] >= minx) & (df2b['lon'] < maxx)]
        df2b = df2b[(df2b['lat'] >= miny) & (df2b['lat'] < maxy)]
        # df2b = df2b[df2b.modis_vcf >= 0]
        # df2b = df2b.reset_index()
        return df2b
    except Exception as e:
        return pd.DataFrame([])
        # print(e.__class__)
        # print("------------------- h5 file corrupted -------------------")
        # print(in_file)


def footprint_to_dfoverlap(df1, df2_path, dist, out_name):
    """
    match lidar footprints (df2) to given locations in df1
    :param df1: locations in lat (col: -2), lon (col: -1)
    :param df2_path: path to dataframe(s) of lidar metrics
    :param dist: radius to search around locations in df1
    :param out_name: output file name prefix
    :return:
    """
    start = time.time()
    miny = np.min(df1.latitude) - dist
    maxy = np.max(df1.latitude) + dist
    minx = np.min(df1.longitude) - dist
    maxx = np.max(df1.longitude) + dist
    print(f"{miny}; {maxy}; {minx}; {maxx}")

    files = glob.glob(df2_path)
    df2_lst = Parallel(n_jobs=-1)(
        delayed(read_multi_pqt)(
            i_file, minx, miny, maxx, maxy
        ) for i_file in tqdm(files)
    )

    # df2_lst = []
    # for file in files:
    #     print(file)
    #     df2b = pd.read_parquet(file)
    #     # df2b = df2b.loc[minx:maxx, :]
    #     df2b = df2b[(df2b.index >= minx) & (df2b.index < maxx)]
    #     df2b = df2b[(df2b['lat'] >= miny) & (df2b['lat'] < maxy)]
    #     df2_lst.append(df2b)

    df2 = pd.concat(df2_lst, axis=0, ignore_index=True)
    print(time.time() - start)
    df3 = field_lidar_overlap(df2, df1[['latitude', 'longitude', 'MCH']].values, yx_col1=['lat', 'lon'],
                              max_distance=dist, p=2, thres=2,
                              metrics=['mean', 'max'], keep_shape2=False)
    print(df3.shape)
    df3.to_parquet(f"{out_name}_df3.pqt")


def footprint_to_dfoverlap_power(df1, df2_path, dist, out_name):
    """
    match lidar footprints (df2) to given locations in df1
    :param df1: locations in lat (col: -2), lon (col: -1)
    :param df2_path: path to dataframe(s) of lidar metrics
    :param dist: radius to search around locations in df1
    :param out_name: output file name prefix
    :return:
    """
    start = time.time()
    miny = np.min(df1.latitude) - dist
    maxy = np.max(df1.latitude) + dist
    minx = np.min(df1.longitude) - dist
    maxx = np.max(df1.longitude) + dist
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
        # h5_lst = [f"{df2_path}/Default_{os.path.splitext(i_file['producer_granule_id'])[0]}.pqt" for i_file in cmr_response]
        h5_lst = [f"{df2_path}/Filtered_{os.path.splitext(i_file['producer_granule_id'])[0]}.pqt" for i_file in cmr_response]
        n_rand = np.arange(len(h5_lst))
        df2_lst = Parallel(n_jobs=2, prefer='threads')(
            delayed(read_multi_pqt_power)(
                h5_lst[i_rand], minx, miny, maxx, maxy
            ) for i_rand in n_rand
            # ) for i_rand in tqdm(n_rand, desc="Read pqt")
        )
        df2 = pd.concat(df2_lst, axis=0, ignore_index=True)

        if df2.shape[0] > 0:
            df3 = field_lidar_overlap(df2, df1[['latitude', 'longitude', 'MCH']].values, yx_col1=['lat', 'lon'],
                                      max_distance=dist, p=2, thres=3,
                                      metrics=['mean', 'max'], keep_shape2=False)
            if df3.shape[0] > 0:
                df3.to_parquet(f"{out_name}_df3.pqt")


def footprint_to_dfoverlap_coverage(df1, df2_path, dist, out_name):
    """
    match lidar footprints (df2) to given locations in df1
    :param df1: locations in lat (col: -2), lon (col: -1)
    :param df2_path: path to dataframe(s) of lidar metrics
    :param dist: radius to search around locations in df1
    :param out_name: output file name prefix
    :return:
    """
    start = time.time()
    miny = np.min(df1.latitude) - dist
    maxy = np.max(df1.latitude) + dist
    minx = np.min(df1.longitude) - dist
    maxx = np.max(df1.longitude) + dist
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
        # h5_lst = [f"{df2_path}/Default_{os.path.splitext(i_file['producer_granule_id'])[0]}.pqt" for i_file in cmr_response]
        h5_lst = [f"{df2_path}/Filtered_{os.path.splitext(i_file['producer_granule_id'])[0]}.pqt" for i_file in cmr_response]
        n_rand = np.arange(len(h5_lst))
        df2_lst = Parallel(n_jobs=2, prefer='threads')(
            delayed(read_multi_pqt_coverage)(
                h5_lst[i_rand], minx, miny, maxx, maxy
            ) for i_rand in n_rand
            # ) for i_rand in tqdm(n_rand, desc="Read pqt")
        )
        df2 = pd.concat(df2_lst, axis=0, ignore_index=True)

        if df2.shape[0] > 0:
            df3 = field_lidar_overlap(df2, df1[['latitude', 'longitude', 'MCH']].values, yx_col1=['lat', 'lon'],
                                      max_distance=dist, p=2, thres=3,
                                      metrics=['mean', 'max'], keep_shape2=False)
            if df3.shape[0] > 0:
                df3.to_parquet(f"{out_name}_df3.pqt")


if __name__ == "__main__":

    start = time.time()
    dask.config.set({'temporary_directory': '/data5/tmp'})
    os.chdir("/data7/global_100m")
    gedi_path = [
        "/data5/gedi_l2a_filtered"
    ]
    chunk_size = 300

    ref_file = [
        # "mask/mask_250m_all.tif",
        # "mask/mask_global_250m_2015.tif",
        "x_layers/mask/cgls_mask_100m.tif",
    ]

    # res_lst = ['100m', '250m', '500m', '1km']
    # dist_lst = [0.0006352, 0.001588, 0.003176, 0.006352]
    res_lst = ['100m']
    dist_lst = [0.0004492, ]
    # res_lst = ['250m']
    # dist_lst = [0.001588, ]
    for k in range(0, 1):
        dist_lst_k = dist_lst[k]

        # # df1 = pd.read_csv("als_data/mch_250m_training_v0.csv")
        # df1 = pd.read_csv("als_data/mch_250m_training_v0v1.csv")
        # df1a = df1[['latitude', 'longitude', 'MCH']]
        # # out_prefix = f"output/gedi_grids/gedi_002_l2av2_{res_lst[k]}_als_overlapv0"
        # # footprint_to_dfoverlap(df1a, gedi_path[k], dist_lst_k, out_prefix)
        # out_prefix = f"output/gedi_grids/gedi_002_l2av2_{res_lst[k]}_als_overlapv0v1_power"
        # footprint_to_dfoverlap_power(df1a, gedi_path[k], dist_lst_k, out_prefix)
        # out_prefix = f"output/gedi_grids/gedi_002_l2av2_{res_lst[k]}_als_overlapv0v1_coverage"
        # footprint_to_dfoverlap_coverage(df1a, gedi_path[k], dist_lst_k, out_prefix)

        da_mask = rioxarray.open_rasterio(ref_file[k], lock=False)
        # ij_lst = [(i, j) for i in range(np.ceil(da_mask.shape[1] / chunk_size).astype(int))
        #           for j in range(np.ceil(da_mask.shape[2] / chunk_size).astype(int))]
        # random.shuffle(ij_lst)
        ij_lst = [(262, 801)]

        out_prefix = f"output/gedi_grids/global_power_100m/gedi_002_l2av2_{res_lst[k]}_global"
        # Parallel(n_jobs=-1, prefer='threads')(
        Parallel(n_jobs=36)(
            delayed(footprint_to_grids_power)(
                ij, chunk_size, ref_file[k], gedi_path[k], dist_lst_k, out_prefix
            ) for ij in tqdm(ij_lst, desc='Main'))

        # out_prefix = f"output/gedi_grids/global_coverage/gedi_002_l2av2_{res_lst[k]}_global"
        # # Parallel(n_jobs=-1, prefer='threads')(
        # Parallel(n_jobs=-1)(
        #     delayed(footprint_to_grids_coverage)(
        #         ij, chunk_size, ref_file[k], gedi_path[k], dist_lst_k, out_prefix
        #     ) for ij in tqdm(ij_lst, desc='Main'))

    # client.close()

    print(time.time() - start)

    cmmd = f"aws configure set default.s3.max_concurrent_requests 66"
    os.system(cmmd, )
    cmmd = f"aws s3 sync /data7/global_100m/output/gedi_grids/global_power_100m/ s3://access-jpl-xu-sagemaker-01/gedi_data/output/gedi_grids/global_power_100m/"
    os.system(cmmd, )
    # cmmd = f"aws s3 sync /data5/output/gedi_grids/global_coverage/ s3://access-jpl-xu-sagemaker-01/gedi_data/output/gedi_grids/global_coverage/"
    # os.system(cmmd, )

    print(time.time() - start)
