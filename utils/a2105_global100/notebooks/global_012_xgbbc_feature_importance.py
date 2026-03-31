import os
import pickle
import sys
import time

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import tensorflow as tf
import urllib3

sys.path.append('/work/codes/a2105_global100')

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
AUTOTUNE = tf.data.experimental.AUTOTUNE

if __name__ == "__main__":
    start = time.time()
    os.chdir("/work/yy")
    # out_name = "output/amazon_50np_RH_glas_xgbbc_model"
    out_name = "output/globe_RH_withxy_glas_xgbbc_model"
    mdl_name = f"{out_name}_training.pkl"
    meta_mdl, best_models, bc_models = pickle.load(
        open(mdl_name, "rb")
    )

    model = best_models[0].steps[-1][1].estimators_[-1]
    print(model.feature_importances_)
    print(model.feature_importances_.shape)

    if model.feature_importances_ is not None:
        varnames = [f"X{i}" for i in range(model.feature_importances_.shape[0])]
        clist = [varnames, list(range(model.feature_importances_.shape[0]))]
        tuples = list(zip(*clist))
        print(tuples)
        col_names = pd.MultiIndex.from_tuples(tuples, names=["name", "id"])
        # col_names = [f'{X.columns[i]}_{i}' for i in range(len(X.columns))]
        feat_importances = pd.Series(
            model.feature_importances_, index=col_names
        )
        finl = feat_importances.nlargest(model.feature_importances_.shape[0])
        print(finl.index.get_level_values(0))
        sns.set(font_scale=1, rc={"figure.figsize": (6, 10)})
        sns.barplot(x=finl, y=finl.index.get_level_values(0))
        plt.xlabel("Feature Importance Score")
        plt.title("Important Features")
        plt.tight_layout()
        plt.savefig(f"{out_name}_importance.png", dpi=300)
