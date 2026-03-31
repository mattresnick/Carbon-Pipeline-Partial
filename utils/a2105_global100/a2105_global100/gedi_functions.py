# import modules
import os
import subprocess
import glob
import h5py
import tqdm
import rioxarray
import requests
import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed
import urllib3
from sklearn.neighbors import NearestNeighbors

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def extract_single_l2a(in_name, bbox, out_prefix):
    basename = os.path.basename(in_name)
    base_main, _ = os.path.splitext(basename)
    out_pqt = f"{out_prefix}{base_main}.pqt"
    if os.path.exists(out_pqt):
        print(f"{base_main} processed.")
    else:
        with h5py.File(in_name, 'r') as f:
            h_lst = []
            gtx = ['BEAM0000', 'BEAM0001', 'BEAM0010', 'BEAM0011',
                   'BEAM0101', 'BEAM0110', 'BEAM1000', 'BEAM1011']
            for i in range(len(gtx)):
                # print(i)
                try:
                    gti = gtx[i]
                    lati = f[f'/{gti}/lat_lowestmode'][()][:, None]
                    loni = f[f'/{gti}/lon_lowestmode'][()][:, None]
                    qualityflag = f[f'/{gti}/quality_flag'][()]
                    id_bound = (qualityflag == 1) & \
                               (lati.ravel() >= bbox[1]) & \
                               (lati.ravel() < bbox[3]) & \
                               (loni.ravel() >= bbox[0]) & \
                               (loni.ravel() < bbox[2])
                    if np.sum(id_bound) > 0:
                        lati = f[f'/{gti}/lat_lowestmode'][()][id_bound, None]
                        loni = f[f'/{gti}/lon_lowestmode'][()][id_bound, None]
                        hmetric1 = f[f'/{gti}/rh'][()][id_bound, :]
                        hmetric2 = f[f'/{gti}/elev_lowestmode'][()][id_bound, None]
                        num_detectedmodes = f[f'/{gti}/num_detectedmodes'][()][id_bound, None]
                        sensitivity = f[f'/{gti}/sensitivity'][()][id_bound, None]
                        tandem_z = f[f'/{gti}/digital_elevation_model'][()][id_bound, None]
                        srtm_z = f[f'/{gti}/digital_elevation_model_srtm'][()][id_bound, None]
                        elevation_bias_flag = f[f'/{gti}/elevation_bias_flag'][()][id_bound, None]
                        beam = f[f'/{gti}/beam'][()][id_bound, None]
                        channel = f[f'/{gti}/channel'][()][id_bound, None]
                        delta_time = f[f'/{gti}/delta_time'][()][id_bound, None]
                        shot_number = f[f'/{gti}/shot_number'][()][id_bound, None]
                        solar_elevation = f[f'/{gti}/solar_elevation'][()][id_bound, None]
                        degrade_flag = f[f'/{gti}/degrade_flag'][()][id_bound, None]
                        surface_flag = f[f'/{gti}/surface_flag'][()][id_bound, None]
                        vcf1 = f[f'/{gti}/land_cover_data/landsat_treecover'][()][id_bound, None]
                        vcf2 = f[f'/{gti}/land_cover_data/modis_treecover'][()][id_bound, None]
                        vcf3 = f[f'/{gti}/land_cover_data/modis_nonvegetated'][()][id_bound, None]
                        lc1 = f[f'/{gti}/land_cover_data/pft_class'][()][id_bound, None]
                        lc2 = f[f'/{gti}/land_cover_data/region_class'][()][id_bound, None]
                        lc3 = f[f'/{gti}/land_cover_data/urban_proportion'][()][id_bound, None]
                        lc4 = f[f'/{gti}/land_cover_data/landsat_water_persistence'][()][id_bound, None]
                        energy_total = f[f'/{gti}/energy_total'][()][id_bound, None]
                        energy_lowest1 = f[f'/{gti}/geolocation/energy_lowestmode_a1'][()][id_bound, None]
                        energy_lowest2 = f[f'/{gti}/geolocation/energy_lowestmode_a2'][()][id_bound, None]
                        energy_lowest3 = f[f'/{gti}/geolocation/energy_lowestmode_a3'][()][id_bound, None]
                        energy_lowest4 = f[f'/{gti}/geolocation/energy_lowestmode_a4'][()][id_bound, None]
                        energy_lowest5 = f[f'/{gti}/geolocation/energy_lowestmode_a5'][()][id_bound, None]
                        energy_lowest6 = f[f'/{gti}/geolocation/energy_lowestmode_a6'][()][id_bound, None]
                        energy_lowest_lst = np.concatenate([energy_lowest1,
                                                        energy_lowest2,
                                                        energy_lowest3,
                                                        energy_lowest4,
                                                        energy_lowest5,
                                                        energy_lowest6,
                                                        ], axis=1)
                        energy_lowest_mean = np.nanmean(energy_lowest_lst, axis=1)[:, None]
                        energy_lowest_std = np.nanstd(energy_lowest_lst, axis=1)[:, None]
                        rh_a1 = f[f'/{gti}/geolocation/rh_a1'][()][id_bound, -3:-2]
                        rh_a2 = f[f'/{gti}/geolocation/rh_a2'][()][id_bound, -3:-2]
                        rh_a3 = f[f'/{gti}/geolocation/rh_a3'][()][id_bound, -3:-2]
                        rh_a4 = f[f'/{gti}/geolocation/rh_a4'][()][id_bound, -3:-2]
                        rh_a5 = f[f'/{gti}/geolocation/rh_a5'][()][id_bound, -3:-2]
                        rh_a6 = f[f'/{gti}/geolocation/rh_a6'][()][id_bound, -3:-2]
                        rh_lst = np.concatenate([rh_a1,
                                                 rh_a2,
                                                 rh_a3,
                                                 rh_a4,
                                                 rh_a5,
                                                 rh_a6,
                                                 ], axis=1)
                        rh_mean = np.nanmean(rh_lst, axis=1)[:, None]
                        rh_std = np.nanstd(rh_lst, axis=1)[:, None]
                        selected_algo = f[f'/{gti}/selected_algorithm'][()][id_bound, None]
                        h_all = np.concatenate([lati, loni, hmetric1, hmetric2, num_detectedmodes,
                                                sensitivity, tandem_z, srtm_z,
                                                elevation_bias_flag, beam, channel, delta_time,
                                                shot_number, solar_elevation, degrade_flag, surface_flag,
                                                vcf1, vcf2, vcf3, lc1, lc2, lc3, lc4, energy_total,
                                                energy_lowest_mean, energy_lowest_std, rh_mean, rh_std,
                                                selected_algo
                                                ], axis=1)
                        h_lst.append(h_all)
                except Exception as e:
                    print(e.__class__)
                    print(in_name)
                    print(f"------------------- {gtx[i]} not found -------------------")
            if len(h_lst) > 0:
                h_arr = np.concatenate(h_lst, axis=0)
            else:
                h_arr = []
            df0 = pd.DataFrame(h_arr, columns=['lat', 'lon'] + [f'rh{i}' for i in range(0, 101, 1)] +
                                              ['elev_lowest', 'num_modes', 'sensitivity', 'elev_tandem',
                                               'elev_srtm', 'elev_bias', 'beam', 'channel',
                                               'delta_time', 'shot_number', 'solar_elev', 'degrade_flag',
                                               'surface_flag', 'landsat_vcf', 'modis_vcf', 'modis_nvf',
                                               'pft_class', 'region_class', 'urban_fraction', 'water_persistence',
                                               'energy_total', 'energy_lowest_mean', 'energy_lowest_std',
                                               'rh98_mean', 'rh98_std', 'selected_algo'])
            df0.to_parquet(out_pqt, index=False)


def gedi_l2a_v2_extract(path_in, bbox, out_prefix):
    """
    Extract useful GEDI records out of the original L2A data
    :param path_in: path storing original gedi h5 files
    :param bbox: bounding box in lat/lon (ll_lon, ll_lat, ur_lon, ur_lat)
    :param out_prefix: output name
    :return:
    """
    files = glob.glob(path_in)
    Parallel(n_jobs=-1)(
        delayed(extract_single_l2a)(
            in_name, bbox, out_prefix
        ) for in_name in files
    )


def field_lidar_overlap(df1, yx, yx_col1=['y','x'],
                        max_distance=10., p=2, thres=5,
                        metrics=['mean', 'max'], keep_shape2=False):
    """
    retrieve overlapped shots
    :param df1: lidar data with various height metrics
    :param yx: field/raster data location lat/lon/ys (n, 2 + n_y)
    :return:
    """
    # if (yx.shape[0]>0):
    if (df1.shape[0]>0) and (yx.shape[0]>0):
        tree = NearestNeighbors(radius=max_distance, p=p)
        tree.fit(df1[yx_col1].values)
        idx = tree.radius_neighbors(yx[:, :2], return_distance=False)

        n = len(metrics)
        dim2 = yx.shape
        dim1 = df1.columns.shape[0]

        col_lst = []
        for i_fun in range(n):
            new_cols = [f"{s}_{metrics[i_fun]}" for s in df1.columns.to_list()]
            col_lst = col_lst + new_cols

        if keep_shape2:
            xyc_arr = np.zeros([dim2[0], dim2[1]+ dim1*n + 1])
        else:
            xyc_arr = np.zeros([0, dim2[1]+ dim1*n + 1])

        for i_pix in range(idx.shape[0]):
            n_count_i = idx[i_pix].shape[0]
            if n_count_i >= thres:
                arr0 = yx[i_pix, :]
                arr1_lst = []
                for i_fun in range(n):
                    a1 = getattr(np, metrics[i_fun])(df1.iloc[idx[i_pix], :].values, axis=0)
                    arr1_lst.append(a1)
                arr1 = np.concatenate(arr1_lst)
                arr2 = np.array([n_count_i])
                arr_all = np.concatenate([arr0, arr1, arr2])
                if keep_shape2:
                    xyc_arr[i_pix, :] = arr_all
                else:
                    xyc_arr = np.append(xyc_arr, arr_all[None, :], axis=0)

        xy_col = ['y', 'x'] + [f"target_{i}" for i in range(dim2[1]-2)] + col_lst + ["shot_count"]
        df3 = pd.DataFrame(xyc_arr, columns=xy_col)
        return df3
    else:
        return pd.DataFrame([])


def field_lidar_overlap_xy(df1, yx, yx_col1=['y','x'],
                        max_distance=10., p=2, thres=5,
                        metrics=['mean', 'max'], keep_shape2=False):
    """
    retrieve overlapped shots
    :param df1: lidar data with various height metrics
    :param yx: field/raster data location lat/lon/ys (n, 2 + n_y)
    :return:
    """
    # if (yx.shape[0]>0):
    if (df1.shape[0]>0) and (yx.shape[0]>0):
        n = len(metrics)
        dim2 = yx.shape
        dim1 = df1.columns.shape[0]

        col_lst = []
        for i_fun in range(n):
            new_cols = [f"{s}_{metrics[i_fun]}" for s in df1.columns.to_list()]
            col_lst = col_lst + new_cols

        if keep_shape2:
            xyc_arr = np.zeros([dim2[0], dim2[1]+ dim1*n + 1])
        else:
            xyc_arr = np.zeros([0, dim2[1]+ dim1*n + 1])

        for i_pix in range(yx.shape[0]):
            df2b = df1[(df1[yx_col1[0]] >= yx[i_pix,0] - max_distance) &
                       (df1[yx_col1[0]] < yx[i_pix,0] + max_distance) &
                       (df1[yx_col1[1]] >= yx[i_pix, 1] - max_distance) &
                       (df1[yx_col1[1]] < yx[i_pix, 1] + max_distance)
                       ]
            n_count_i = df2b.shape[0]
            if n_count_i >= thres:
                arr0 = yx[i_pix, :]
                arr1_lst = []
                for i_fun in range(n):
                    a1 = getattr(np, metrics[i_fun])(df2b.values, axis=0)
                    arr1_lst.append(a1)
                arr1 = np.concatenate(arr1_lst)
                arr2 = np.array([n_count_i])
                arr_all = np.concatenate([arr0, arr1, arr2])
                if keep_shape2:
                    xyc_arr[i_pix, :] = arr_all
                else:
                    xyc_arr = np.append(xyc_arr, arr_all[None, :], axis=0)

        xy_col = ['y', 'x'] + [f"target_{i}" for i in range(dim2[1]-2)] + col_lst + ["shot_count"]
        df3 = pd.DataFrame(xyc_arr, columns=xy_col)
        return df3
    else:
        return None


def build_vrt_mosaic(in_file, out_file):
    in_fname = 'merge_list.txt'
    with open(in_fname, 'w') as f:
        f.writelines("%s\n" % i for i in in_file)
    command = f'gdalbuildvrt -overwrite -input_file_list {in_fname} {out_file}' #\
              # f' -r average'
    print(command)
    output = os.system(command)
    print(output)


def get_random_loc(lat1, lon1, z1_file, n1=80000, irand=7):
    r1 = np.random.RandomState(irand)
    y0 = r1.uniform(lat1[0], lat1[1], n1)
    r2 = np.random.RandomState(666)
    x0 = r2.uniform(lon1[0], lon1[1], n1)
    lc0 = rioxarray.open_rasterio(z1_file, chunks=(1, 5000, 5000))[0, :, :]
    # lc0 = rioxarray.open_rasterio(z1_file, )[0, :, :]
    ind = lc0.sel(y=xr.DataArray(y0, dims='z'),
                  x=xr.DataArray(x0, dims='z'),
                  method='nearest').values
    y1 = y0[(ind > 0)]
    x1 = x0[(ind > 0)]
    z1 = ind[(ind > 0)]
    print(z1.shape)
    df_all = pd.DataFrame(np.stack([y1, x1, z1], axis=-1),
                          columns=['y1', 'x1', 'z1'])
    return df_all


def tf_to_csv(j, element, outname, responses=['z0', 'z1']):
    arr = np.concatenate([element[2],
                          element[0].reshape(element[2].shape[0], -1),
                          element[1].reshape(element[2].shape[0], -1)],
                          axis=1)
    col_names = responses + \
                [f'X{iloop}' for iloop in range(arr.shape[1] - len(responses))]
    df1_out = pd.DataFrame(arr, columns=col_names)
    df1_out.to_csv(f"{outname}_i{j}.csv")


def block_process(dim_y, dim_x, file_lst, array_fun, out_name='tmp', nodata=-9999):
    os.makedirs(out_name, exist_ok=True)
    out_file = f"{out_name}/tile_{dim_y[0]}_{dim_x[0]}.tif"
    if os.path.isfile(out_file):
        print(out_file)
        return out_file
    else:
        da_lst = []
        for in_file in file_lst:
            da0 = rioxarray.open_rasterio(in_file, lock=False)
            da1 = da0[:, dim_y[0]:dim_y[1], dim_x[0]:dim_x[1]]
            da_lst.append(da1)
        da_out = array_fun(da_lst)
        # print(da_out)
        da2 = xr.DataArray(data=da_out, coords=(da_out.band, da_out.y, da_out.x), dims=('band', 'y', 'x'))
        da2 = da2.rio.set_crs(da_lst[0].rio.crs)
        da2 = da2.rio.set_nodata(nodata)
        da2.rio.to_raster(out_file, compress='DEFLATE', predictor=2)
        return out_file


def block_process_agg(dim_y, dim_x, file_lst, array_fun, out_name='tmp'):
    os.makedirs(out_name, exist_ok=True)
    out_file = f"{out_name}/tile_{dim_y[0]}_{dim_x[0]}.pqt"
    if os.path.isfile(out_file):
        print(out_file)
        return out_file
    else:
        da_lst = []
        for in_file in file_lst:
            da0 = rioxarray.open_rasterio(in_file, lock=False)
            da1 = da0[:, dim_y[0]:dim_y[1], dim_x[0]:dim_x[1]]
            da_lst.append(da1)
        df = array_fun(da_lst)
        df.to_parquet(out_file)
        return out_file


def save_geotiff_0(da1, out_name="20022017", crs='EPSG:4326', dtype='Float32'):
    if type(crs) != str:
        crs = crs.to_string()
    if out_name[-4:]=='.tif':
        out_name = out_name[:-4]
    out_file1 = f"{out_name}.nc"
    ds1 = xr.Dataset({"da": da1})
    ds1.to_netcdf(out_file1)
    out_file2 = out_file1.replace(".nc", ".tif")
    gdal_cmmd = (
        f"gdal_translate -of GTiff -ot {dtype} -co COMPRESS=DEFLATE -co PREDICTOR=2 "
        f'-a_srs {crs} '
        f'NETCDF:"{out_file1}":da "{out_file2}"'
    )
    # subprocess.check_output(gdal_cmmd, shell=True)
    os.system(gdal_cmmd)
    os.remove(out_file1)


