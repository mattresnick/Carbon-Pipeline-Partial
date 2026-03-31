# a2105_global100

## Global mapping @ 100m

###  Data preparation

1. global_001_glas_vrt.ipynb
    * Combine all X layers in the virtual raster

2. global_002_glas_preptrain.ipynb
    * 2015 layers (Landsat/SRTM/ALOS)
    * GLAS 100m footprints
    * X + lat/lon
    * Training spreadsheet with 
        - Y: 'RH10', 'RH30', 'RH50', 'RH70', 'RH90', 'RH100'
        - X: L8-b1, L8-b2, L8-b3, L8-b4, ALOS-HH, ALOS-HV, SRTM, Y, X
    
### ML Training

global_003_glas_train.ipynb

1. Load training data
    * X: 9 features (Landsat-4bands/ALOS-2bands/SRTM/lat/lon)
    * Y: 6 features (RH10, 30, 50, 70, 90, 100)
    * Check missing records
    * Preprocess X: standard scaling, simple imputation, PCA transformation
    * Preprocess Y: standard scaling

2. Train data using xgboost
    * subset of data for hyperparameter tuning
    * test set for validation
    * multi-output regression tests for XGB-BC
    * create scatter plot and residual plot for the test set

### ML Prediction

global_004_glas_prediction.ipynb

1. Load ML model trained in the previous step
2. Separate the map to small chunks
3. Run predictions for chunks
4. Merge chunks as a complete map
5. Build overview for the final map
