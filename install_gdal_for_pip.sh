#!/usr/bin/env bash

sudo add-apt-repository -y ppa:ubuntugis/ppa && sudo apt-get update
sudo apt-get update
sudo apt-get install -y gdal-bin
sudo apt-get install -y libgdal-dev
sudo apt-get install -y libgdal-dev
export CPLUS_INCLUDE_PATH=/usr/include/gdal
export C_INCLUDE_PATH=/usr/include/gdal
yes | pip install GDAL
yes | pip install earthengine-api