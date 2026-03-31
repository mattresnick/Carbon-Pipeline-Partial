# Carbon Product

The contents of this repo are a partial state of a full pipeline which processes imagery input, in the form of raster data, into a global carbon map, also in the form of raster tiles (diagram of the pipeline's current state and planned components below). The simplest explanation of the pipeline's sequential processing is as follows:

1) **Preprocessing** (cloud cover imputation, data type coersion for use in models, normalization, etc.)

2) **Tree Heigh Prediction** (training and inference for model(s) that predict tree height, with sparsely available LiDAR data as "ground truth" ... per-ecoregion decision trees, and later a CNN-based UNet which saturated loss only on pixels with observations)

3) **Above Ground Biomass Prediction** (using tree height prediction map and original raster imagery as input, training and prediction for AGB in kg/ha, with very sparse ground sample data as "ground truth" labels for a given year)

4) **Carbon Stock Prediction** (using AGB prediction map, raster imagery, and forest disturbance maps as input and ground sample AGB data for all relevant years as labels, training and prediction for global carbon stock maps per-year for a 5-year range before and after the static AGB map year)

5) **Post-Processing** (accounting for yearly forest activity like fires and logging, as well as fixed Earth-science calculations for emissions accounting)

![diagram](docs/pipeline_diagram.png "Pipeline Diagram")


Folder "utils" contains the utility scripts for S3 reading and writing as well as bounding box generation for tiling.

Folder "configs" is primarily for Ray configuration. IAM roles and exact EC2 images are referenced, but are no longer accessible to this repo. 
