import pickle
import numpy as np
import pandas as pd

import ray
from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from AGBVars import headers, x_bands
from lgb_functions import data_train_lgbbc

'''
Change to parquet reader
'''
def load_data(dataset_df_savepath):
    
    # Apparently with pip install s3fs:
    df = pd.read_csv(dataset_df_savepath)
    
    df.columns = headers
    df = df[df.X30 > 0]
    df[["RH50", "RH75", "RH90", "RH95", "RH98"]] = (
        df[["RH50", "RH75", "RH90", "RH95", "RH98"]].values * 10
    )
    
    X = df.loc[:, x_bands].values
    y = df.loc[:, ["AGB"]].values
    out_name = "agb_output/gedi1km_newrhagb_001_wwf30"
    
    return X, y, out_name



def preprocessing(X, y, out_name):
    id_sub = np.random.RandomState(33).choice(range(len(X)), 
                                              size=int(1.23e6), 
                                              replace=False)
    X_sub = X[id_sub]
    
    estimators = [
        ("scale", StandardScaler()),
        ("impute", SimpleImputer()),
        ("pca", MiniBatchSparsePCA(n_jobs=-1)),
    ]
    pipe0 = Pipeline(estimators)
    pipe0.fit(X_sub)
    pickle.dump(
        [
            pipe0,
        ],
        open(f"{out_name}_x_preprocessing_mdl.pkl", "wb"),
    )
    x_prep_lst = pickle.load(open(f"{out_name}_x_preprocessing_mdl.pkl", "rb"))
    X_new = x_prep_lst[0].transform(X)
    
    scale_y = StandardScaler()
    scale_y.fit(y)
    pickle.dump(scale_y, open(f"{out_name}_y_preprocessing_mdl.pkl", "wb"))
    scale_y = pickle.load(open(f"{out_name}_y_preprocessing_mdl.pkl", "rb"))
    y_new = scale_y.transform(y)
    
    return X_new, y_new, scale_y


def train(out_name, df, scale_y, X_new, y_new, divisions=1):
    '''
    lgb model code needs to be modified to read/write pkl files to S3
    Change X30 ref to name of ecoregion code column
    '''
    out_prefix = f"{out_name}_lgbmodel"
    X_lc = df["X30"].values.astype(int)
    cat_lst = np.unique(X_lc)
    
    
    def train_model(k):
        X1 = X_new[X_lc == k]
        if X1.shape[0] > 20:
            y1 = y_new[X_lc == k]
            
            res = data_train_lgbbc(X1, 
                                   y1, 
                                   outname=f"{out_prefix}_cat{k}", 
                                   scale_y=scale_y)
            return res
    
    @ray.remote
    def multi_k(lst):
        results = []
        for k in lst:
            res = train_model(k)
            if res is not None:
                results.append(res)
        return results
    
    # Split ecoregion IDs into (division) groups for parallel training.
    cat_lst_split = np.array_split(np.array(cat_lst), divisions)
    
    # Send groups for training.
    results = [multi_k.remote(lst) for lst in cat_lst_split]
    results = ray.get(results)
    
    # Flatten results, as they will be grouped by parallelism division.
    results = [res for res_set in results for res in res_set]
    
    # format results into dictionaries.
    var_list = ['model_lst','y0_lst','yhat_lst','X_train_lst','y_train_lst','X_test_lst']
    var_dict = {k:[] for k in var_list}
    
    for res in results:
        for ind, k in enumerate(var_dict.keys()):
            var_dict[k].append(res[ind])
    
    return var_dict
        






