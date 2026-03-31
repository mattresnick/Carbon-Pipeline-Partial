import numpy as np
import pandas as pd

from a2105_global100.ml_functions import (
    StackRegressor,
    density_scatter_plot,
    residual2_box_plot,
    residual_box_plot,
)

from sklearn.model_selection import train_test_split



# Change to get vars from training.py
y0_lst, yhat_lst, X_train_lst, y_train_lst, X_test_lst = []
scale_y = ''
out_prefix = ''

y_test = np.concatenate(y0_lst, axis=0)
y_pred = np.concatenate(yhat_lst, axis=0)

X_train = np.concatenate(X_train_lst, axis=0)
y_train = np.concatenate(y_train_lst, axis=0)
X_test = np.concatenate(X_test_lst, axis=0)

_, X_cv, _, y_cv = train_test_split(X_train, y_train, test_size=8000, random_state=77)
mdl = StackRegressor(X_cv, y_cv)
model_pipe, params_grid = mdl.setup_lgb_model(
    param_grid={
        "learn__estimator__n_estimators": [600],
        "learn__estimator__num_leaves": [50],
        "learn__estimator__learning_rate": [0.01],
    }
)
mdl.grid_opts(model_pipe, params_grid, k=3, n_jobs=-1)
mdl.meta_model_biascorr(X=X_train, y=y_train, k=3)
model_y_pred = mdl.meta_model_predict_biascorr(X_test, y_test)
model_y_pred = scale_y.inverse_transform(model_y_pred)

id_sub = np.random.RandomState(123).choice(range(len(y_test)), size=8000, replace=False)
model_y_pred = model_y_pred[id_sub]
y_pred = y_pred[id_sub]
y_test = y_test[id_sub]
for i in range(y_test.shape[1]):
    y0 = y_test[:, i]
    if isinstance(y0, pd.core.series.Series):
        y0 = y0.values
    density_scatter_plot(
        y0[~np.isnan(y0)],
        model_y_pred[~np.isnan(y0), i],
        file_name=f"{out_prefix}_old_scatter_i{i}.png",
    )
    residual_box_plot(
        y0[~np.isnan(y0)],
        model_y_pred[~np.isnan(y0), i],
        outname=f"{out_prefix}_old_resid_i{i}.png",
        floating=False,
    )
    residual2_box_plot(
        y0[~np.isnan(y0)],
        model_y_pred[~np.isnan(y0), i],
        outname=f"{out_prefix}_old_resid2_i{i}.png",
        floating=False,
    )

for i in range(y_test.shape[1]):
    y0 = y_test[:, i]
    if isinstance(y0, pd.core.series.Series):
        y0 = y0.values
    density_scatter_plot(
        y0[~np.isnan(y0)],
        y_pred[~np.isnan(y0), i],
        file_name=f"{out_prefix}_all_scatter_i{i}.png",
    )
    residual_box_plot(
        y0[~np.isnan(y0)],
        y_pred[~np.isnan(y0), i],
        outname=f"{out_prefix}_all_resid_i{i}.png",
        floating=False,
    )
    residual2_box_plot(
        y0[~np.isnan(y0)],
        y_pred[~np.isnan(y0), i],
        outname=f"{out_prefix}_all_resid2_i{i}.png",
        floating=False,
    )