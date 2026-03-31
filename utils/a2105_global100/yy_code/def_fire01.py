import os
import glob
import sys
import time
import subprocess
from osgeo import gdal
import learn2map.raster_tools as rt

# data_path = '/Volumes/MyBookThunderboltDuo/gfc/outtropic'
# os.chdir(data_path)
#
#
#
# for i in range (1):
#       year = 2014 + i
#       yr = 14 + i
#       infile = glob.glob(f'gfc_2001_21lossyear_gain-*{yr}.tif')
#       for file in infile[74:75]:
#             file1= file.replace('gfc_2001_21lossyear_gain-', f'GABAM{year}_')
#             file2=file1.replace(f'_{yr}.tif','_20.tif')
#             output_x = file.replace('gfc','gfc_rv')
#             expression0 = '(1-B)*A'
#             gdal_expression = (
#                   'gdal_calc.py --creation-option COMPRESS=DEFLATE --creation-option ZLEVEL=9 --creation-option PREDICTOR=2 '
#                   ' --creation-option BIGTIFF=YES --overwrite  --type=Byte -A "{}" -B "{}" --outfile="{}" --calc="{}"'
#             ).format(file,file2,output_x, expression0)
#             print(gdal_expression)
#             subprocess.check_output(gdal_expression, shell=True)
#             time.sleep(1.5)
# data_pathata_path = '/Volumes/Sassan_Data/tropic_ativies/degradation'
# os.chdir(data_path)
#
# infile='globe_fc_2019.tif'
# ref_f = 'reference_1km.tif'
# outfile='globe_fc_2019_rs.tif'
#
# rt.raster_clip(ref_f, infile, outfile, resampling_method='nearest', srcnodata='nan', dstnodata='nan')

# fname=glob.glob('out/global*filled.tif')
# for file in fname:
#       outfile1= file.replace('global','rs_global')
#       rt.raster_clip(ref_f, file, outfile1, resampling_method='average', srcnodata='nan', dstnodata='nan')
#       output_x = file.replace('global', 'ctrees')
#       expression0 = 'A*(A>=0)*(B>0)'
#       gdal_expression = (
#             'gdal_calc.py --creation-option COMPRESS=DEFLATE --creation-option ZLEVEL=9 --creation-option PREDICTOR=2 '
#             ' --creation-option BIGTIFF=YES --overwrite  --type=Float32 -A "{}" -B "{}" --outfile="{}" --calc="{}"'
#       ).format(file,outfile,output_x, expression0)
#       print(gdal_expression)
#       subprocess.check_output(gdal_expression, shell=True)
#       time.sleep(1.5)
#
# data_path = '/Volumes/MyBookThunderboltDuo/global_1km_2014_2021'
# os.chdir(data_path)
#
# infile='globe_fc_2019.tif'
# ref_f = 'reference_1km.tif'
# outfile='globe_fc_2019_rs.tif'
#
# rt.raster_clip(ref_f, infile, outfile, resampling_method='nearest', srcnodata='nan', dstnodata='nan')

# for i in range(7):
#       year=2015+i
#       file=f'degratation_oldf_1km_p_{year}.tif'
#       file1=f'degratation_inyear_1km_p_{year}.tif'
#       output=f'ctress_degradation_1km_p_{year}.tif'
#       expression='A+B'
#       gdal_expression = (
#             'gdal_calc.py --creation-option COMPRESS=DEFLATE --creation-option ZLEVEL=9 --creation-option PREDICTOR=2 '
#             ' --creation-option BIGTIFF=YES --overwrite  --type=Float32 -A "{}" -B "{}" --outfile="{}" --calc="{}"'
#       ).format(file,file1,output, expression)
#       print(gdal_expression)
#       subprocess.check_output(gdal_expression, shell=True)
#       time.sleep(1.5)
# data_path = '/Volumes/Sassan_Data/cgls/new'
# os.chdir(data_path)
# ref_f = '/Volumes/MyBookThunderboltDuo/global_1km_2014_2021/reference_1km.tif'
# in_file1 = glob.glob('new_agb_100m*')
# out_file1 = 'agb_1km_2020.vrt'
# print(in_file1)
# in_file_string = ' '.join('"{}"'.format(i) for i in in_file1)
# gdal_expression = 'gdalbuildvrt "{}" {}'.format(out_file1, in_file_string)
# print(gdal_expression)
# subprocess.check_output(gdal_expression, shell=True)
# print(in_file1)
# # in_file1='/Volumes/MyBookThunderboltDuo/global_1km_2014_2021/deforestation/JRC_TMF/global_008_06dc_agb_mean_prediction_2020_mosaic_veg_gfccorr.tif'
# outfile='/Volumes/MyBookThunderboltDuo/global_1km_2014_2021/class_p/global_1km_agb_new.tif'
# rt.raster_clip(ref_f,out_file1, outfile, resampling_method='average', srcnodata='0', dstnodata='0')


# in_file1 = glob.glob('/Volumes/Sassan_Data/cgls/agb/mangrove_100m_agb*.tif')
# out_file1 = 'mangrove_agb_100m_2019.vrt'
# print(in_file1)
# in_file_string = ' '.join('"{}"'.format(i) for i in in_file1)
# gdal_expression = 'gdalbuildvrt "{}" {}'.format(out_file1, in_file_string)
# print(gdal_expression)
# subprocess.check_output(gdal_expression, shell=True)
# print(in_file1)
# outfile='/Volumes/MyBookThunderboltDuo/global_1km_2014_2021/class_p/global_mangrove_1km_agb.tif'
# rt.raster_clip(ref_f,out_file1, outfile, resampling_method='average', srcnodata='0', dstnodata='0')
#
#
#
# in_file1 = glob.glob('novegetation_*.tif')
# out_file1 = 'novegetation_agb_100m_2019.vrt'
# print(in_file1)
# in_file_string = ' '.join('"{}"'.format(i) for i in in_file1)
# gdal_expression = 'gdalbuildvrt "{}" {}'.format(out_file1, in_file_string)
# print(gdal_expression)
# subprocess.check_output(gdal_expression, shell=True)
# print(in_file1)
#
#
# outfile='/Volumes/MyBookThunderboltDuo/global_1km_2014_2021/class_p/global_novegetation_1km_agb.tif'
# rt.raster_clip(ref_f,out_file1, outfile, resampling_method='average', srcnodata='0', dstnodata='0')
#
# in_file1 = glob.glob('cropland_*.tif')
# out_file1 = 'cropland_agb_100m_2019.vrt'
# print(in_file1)
# in_file_string = ' '.join('"{}"'.format(i) for i in in_file1)
# gdal_expression = 'gdalbuildvrt "{}" {}'.format(out_file1, in_file_string)
# print(gdal_expression)
# subprocess.check_output(gdal_expression, shell=True)
# print(in_file1)
#
#
# outfile='/Volumes/MyBookThunderboltDuo/global_1km_2014_2021/class_p/global_cropland_1km_agb.tif'
# rt.raster_clip(ref_f,out_file1, outfile, resampling_method='average', srcnodata='0', dstnodata='0')
#
#
# in_file2 = glob.glob('wetland_*.tif')
# out_file2 = 'wetland_agb_100m_2019.vrt'
# print(in_file2)
# in_file_string = ' '.join('"{}"'.format(i) for i in in_file2)
# gdal_expression = 'gdalbuildvrt "{}" {}'.format(out_file2, in_file_string)
# print(gdal_expression)
# subprocess.check_output(gdal_expression, shell=True)
# print(in_file2)
#
# outfile2='/Volumes/MyBookThunderboltDuo/global_1km_2014_2021/class_p/global_wetland_1km_agb.tif'
# rt.raster_clip(ref_f,out_file2, outfile2, resampling_method='average', srcnodata='0', dstnodata='0')
#
# in_file3 = glob.glob('grassland_*.tif')
# out_file3 = 'grassland_100m_2019_agb.vrt'
# print(in_file3)
# in_file_string = ' '.join('"{}"'.format(i) for i in in_file3)
# gdal_expression = 'gdalbuildvrt "{}" {}'.format(out_file3, in_file_string)
# print(gdal_expression)
# subprocess.check_output(gdal_expression, shell=True)
# print(in_file3)
#
# outfile3='/Volumes/MyBookThunderboltDuo/global_1km_2014_2021/class_p/global_grassland_1km_agb.tif'
# rt.raster_clip(ref_f,out_file3, outfile3, resampling_method='average', srcnodata='0', dstnodata='0')
#
# in_file4 = glob.glob('shrub_*.tif')
# out_file4 = 'shrub_100m_2019_agb.vrt'
# print(in_file4)
# in_file_string = ' '.join('"{}"'.format(i) for i in in_file4)
# gdal_expression = 'gdalbuildvrt "{}" {}'.format(out_file4, in_file_string)
# print(gdal_expression)
# subprocess.check_output(gdal_expression, shell=True)
# print(in_file4)
#
# outfile4='/Volumes/MyBookThunderboltDuo/global_1km_2014_2021/class_p/global_shrub_1km_agb.tif'
# rt.raster_clip(ref_f,out_file4, outfile4, resampling_method='average', srcnodata='0', dstnodata='0')
#
# in_file5 = glob.glob('fores_*.tif')
# out_file5 = 'forest_100m_2019_agb.vrt'
# print(in_file5)
# in_file_string = ' '.join('"{}"'.format(i) for i in in_file5)
# gdal_expression = 'gdalbuildvrt "{}" {}'.format(out_file5, in_file_string)
# print(gdal_expression)
# subprocess.check_output(gdal_expression, shell=True)
# print(in_file5)
#
# outfile5='/Volumes/MyBookThunderboltDuo/global_1km_2014_2021/class_p/global_forest_1km_agb.tif'
# rt.raster_clip(ref_f,out_file5, outfile5, resampling_method='average', srcnodata='0', dstnodata='0')

data_path = 'I:\\fire\emission_p'
os.chdir(data_path)
ref_f = 'C:\\Users\\xuliang\\Downloads\\reference_1km.tif'


for i in range(1):

    year=2019+i
    in_file0 = glob.glob(f'grass_shrub_fire{year}*')
    out_file0 = f'grass_shrub_fire{year}.vrt'
    print(in_file0)
    # in_file_string = ' '.join('"{}"'.format(i) for i in in_file0)
    # gdal_expression = 'gdalbuildvrt "{}" {}'.format(out_file0, in_file_string)
    # print(gdal_expression)
    # subprocess.check_output(gdal_expression, shell=True)
    in_fname = 'merge_list.txt'
    with open(in_fname, 'w') as f:
        f.writelines("%s\n" % i for i in in_file0)
    command = f'gdalbuildvrt -overwrite -input_file_list {in_fname} {out_file0}'
    subprocess.check_output(command, shell=True)

    outfile0 = f'grass_shrub_fire{year}_1km_p.tif'
    rt.raster_clip(ref_f, out_file0, outfile0, resampling_method='average', srcnodata='nan', dstnodata='nan')


    in_file1 = glob.glob(f'forest_fire{year}*')
    out_file1 = f'forest_fire{year}.vrt'
    print(in_file1)
    # in_file_string1 = ' '.join('"{}"'.format(i) for i in in_file1)
    # gdal_expression = 'gdalbuildvrt "{}" {}'.format(out_file1, in_file_string1)
    # print(gdal_expression)
    # subprocess.check_output(gdal_expression, shell=True)
    in_fname = 'merge_list.txt'
    with open(in_fname, 'w') as f:
        f.writelines("%s\n" % i for i in in_file1)
    command = f'gdalbuildvrt -overwrite -input_file_list {in_fname} {out_file1}'
    subprocess.check_output(command, shell=True)

    outfile1 = f'forest_fire{year}_1km_p.tif'
    rt.raster_clip(ref_f, out_file1, outfile1, resampling_method='average', srcnodata='nan', dstnodata='nan')


    in_file2 = glob.glob(f'wetland_fire{year}*')
    out_file2 = f'wetland_fire{year}.vrt'
    print(in_file2)
    # in_file_string2 = ' '.join('"{}"'.format(i) for i in in_file2)
    # gdal_expression = 'gdalbuildvrt "{}" {}'.format(out_file2, in_file_string2)
    # print(gdal_expression)
    # subprocess.check_output(gdal_expression, shell=True)
    in_fname = 'merge_list.txt'
    with open(in_fname, 'w') as f:
        f.writelines("%s\n" % i for i in in_file2)
    command = f'gdalbuildvrt -overwrite -input_file_list {in_fname} {out_file2}'
    subprocess.check_output(command, shell=True)

    outfile2 = f'wetland_fire{year}_1km_p.tif'
    rt.raster_clip(ref_f, out_file2, outfile2, resampling_method='average', srcnodata='nan', dstnodata='nan')