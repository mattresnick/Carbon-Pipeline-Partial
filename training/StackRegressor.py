import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
)
from sklearn.feature_selection import RFECV
from sklearn.feature_selection import SelectFromModel, SelectPercentile, mutual_info_regression
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.linear_model import (
    LassoCV,
    RidgeCV,
    ElasticNetCV,
)
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import (
    GridSearchCV,
    cross_val_score,
    cross_val_predict,
)
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    PolynomialFeatures,
    StandardScaler,
    RobustScaler,
    PowerTransformer,
    QuantileTransformer,
)
from sklearn.svm import SVR
from xgboost import XGBRegressor

RANDNUM = 425
sns.set()
AUTOTUNE = tf.data.experimental.AUTOTUNE

class StackRegressor:
    """
    Build machine learning object that can find the best parameters for final run.

    """

    def __init__(self, X, y, score="neg_mean_squared_error"):
        self.X = X
        self.y = y
        self.best_params = []
        self.best_models = []
        self.bc_models = []
        self.score = score
        self.meta_mdl = RidgeCV(scoring=self.score)

    def save_models(self, outname="saved_models.pkl"):
        pickle.dump(
            [self.meta_mdl, self.best_models, self.bc_models], open(outname, "wb")
        )

    def load_models(self, outname="saved_models.pkl"):
        self.meta_mdl, self.best_models, self.bc_models = pickle.load(
            open(outname, "rb")
        )

    def meta_model(self, X=None, y=None, weights=None, k=3):
        """
        Meta model for stacking Regressors
        :return:
        """
        if X is None:
            X = self.X
        if y is None:
            y = self.y
        if weights is None:
            weights = np.ones_like(y)

        models = []
        y_pred_list = []
        for mdl in self.best_models:
            # mdl.fit(X, y, learn__sample_weight=weights)
            mdl.fit(X, y)
            models.append(mdl)
            y_pred = cross_val_predict(mdl, X, y, cv=k,
                                       # n_jobs=-1
                                       )
            if len(y_pred.shape) < 1:
                msg = "Model output is not in the correct array shape (n, p)..."
                raise ValueError(msg)
            y_pred_list.append(y_pred)
        y_pred_stacked = np.stack(y_pred_list, axis=-1).reshape(y.shape[0], -1)
        self.best_models = models

        cv_score = cross_val_score(
            self.meta_mdl, y_pred_stacked, y, scoring=self.score, cv=k,
            # n_jobs=-1
        )
        print("cross-validated score: {}".format(cv_score))
        print("mean cv score: {}".format(cv_score.mean()))

        # self.meta_mdl.fit(y_pred_stacked, y, sample_weight=weights)
        self.meta_mdl.fit(y_pred_stacked, y)
        print(y_pred_stacked.shape)
        if y_pred_stacked.shape[1] > 1:
            plt.figure(figsize=(12, 8))
            cm = np.corrcoef(y_pred_stacked, rowvar=False)
            sns.heatmap(cm, center=0, annot=True, square=True, fmt=".2f")
            plt.show()
        return self.meta_mdl

    def meta_model_biascorr(self, X=None, y=None, k=3, showplot=False):
        """
        Meta model for stacking Regressors (with BC)
        :return:
        """
        if X is None:
            X = self.X
        if y is None:
            y = self.y

        models = []
        bc_models = []
        y_pred_list = []
        for mdl in self.best_models:
            mdl.fit(X, y)
            models.append(mdl)
            y_hat = cross_val_predict(mdl, X, y, cv=k,
                                      # n_jobs=-1
                                      )
            if len(y_hat.shape) < 1:
                msg = "Model output is not in the correct array shape ..."
                raise ValueError(msg)
            eps = y - y_hat
            yb = y_hat - eps
            mdl2 = clone(mdl)
            mdl2.fit(X, yb)
            bc_models.append(mdl2)
            y_pred = y_hat + (y_hat - cross_val_predict(mdl2, X, yb, cv=k,
                                                        # n_jobs=-1
                                                        ))
            print(mean_squared_error(y_pred.reshape(-1, 1), y.reshape(-1, 1)))
            y_pred_list.append(y_pred)

        y_pred_stacked = np.stack(y_pred_list, axis=-1).reshape(y.shape[0], -1)
        self.best_models = models
        self.bc_models = bc_models

        cv_score = cross_val_score(
            self.meta_mdl, y_pred_stacked, y,
            scoring=self.score, cv=k,
            # n_jobs=-1
        )
        print("cross-validated score: {}".format(cv_score))
        print("mean cv score: {}".format(cv_score.mean()))

        self.meta_mdl.fit(y_pred_stacked, y)
        if (y_pred_stacked.shape[1] > 1) & showplot:
            plt.figure(figsize=(12, 8))
            cm = np.corrcoef(y_pred_stacked, rowvar=False)
            sns.heatmap(cm, center=0, annot=True, square=True, fmt=".2f")
            plt.show()
        return self.meta_mdl, self.best_models, self.bc_models

    def meta_model_predict(self, X_test, y_test=None, models=None, meta_model=None):
        """
        model predictions
        :param X_test: test set of X
        :param y_test: test set of y
        :param models: model list of trained pipelines
        :param meta_model: trained meta model for final output
        :return: final prediction y
        """
        if models is None:
            models = self.best_models
        if meta_model is None:
            meta_model = self.meta_mdl

        y_pred_list = []
        for mdl in models:
            y_pred = mdl.predict(X_test)
            if len(y_pred.shape) < 1:
                msg = "Model output is not in the correct array shape (n, p)..."
                raise ValueError(msg)
            y_pred_list.append(y_pred)
        y_pred_stacked = np.stack(y_pred_list, axis=-1).reshape(X_test.shape[0], -1)
        y_final = meta_model.predict(y_pred_stacked)

        if y_test is not None:
            score = meta_model.score(y_pred_stacked, y_test)
            print("test score: {}".format(score))
        return y_final

    def meta_model_predict_biascorr(self, X_test, y_test=None):
        """
        model predictions (with BC)
        :param X_test: test set of X
        :param y_test: test set of y
        :return: final prediction y
        """
        y_pred_list = []
        for imdl in range(len(self.best_models)):
            y_hat1 = self.best_models[imdl].predict(X_test)
            y_hat2 = self.bc_models[imdl].predict(X_test)
            y_pred = y_hat1 * 2 - y_hat2
            if len(y_pred.shape) < 1:
                msg = "Model output is not in the correct array shape ..."
                raise ValueError(msg)
            y_pred_list.append(y_pred)
        y_pred_stacked = np.stack(y_pred_list, axis=-1).reshape(X_test.shape[0], -1)
        y_final = self.meta_mdl.predict(y_pred_stacked)

        if y_test is not None:
            score = self.meta_mdl.score(y_pred_stacked, y_test)
            print("test score 0: {}".format(score))
        return y_final

    def rf_model_feature_importance(
            self,
            X=None,
            figsize=(4, 8),
            n_feature=10,
            outname="feature_importance_plot.png",
    ):
        if X is not None:
            model = self.best_models[0].steps[-1][1]
            if model.feature_importances_ is not None:
                clist = [X.columns.values, np.arange(len(X.columns))]
                tuples = list(zip(*clist))
                col_names = pd.MultiIndex.from_tuples(tuples, names=["name", "id"])
                feat_importances = pd.Series(
                    model.feature_importances_, index=col_names
                )
                finl = feat_importances.nlargest(n_feature)
                sns.set(font_scale=1, rc={"figure.figsize": figsize})
                sns.barplot(x=finl, y=finl.index)
                plt.xlabel("Feature Importance Score")
                plt.title("Important Features")
                plt.tight_layout()
                plt.savefig(outname, dpi=300)

    def meta_model_predict_biascorr_trees(
            self, X_test, y_test, X_pred, n_estimator=200
    ):
        """
        RF estimations for each tree
        assuming the first model to be the RFBC model and no other models
        :param X_test: test set of X
        :param X_pred: set of X for prediction
        :param y_test: test set of y
        :return: final prediction y
        """
        y_cv_lst = []
        xtest_1 = Pipeline(self.best_models[0].steps[:-1]).transform(X_test)
        xtest_2 = Pipeline(self.bc_models[0].steps[:-1]).transform(X_test)
        for i in range(n_estimator):
            y_cv1 = (
                self.best_models[0]
                    .steps[-1][1]
                    .estimators_[i]
                    .predict(xtest_1.astype("float32"), check_input=False)
            )
            y_cv2 = (
                self.bc_models[0]
                    .steps[-1][1]
                    .estimators_[i]
                    .predict(xtest_2.astype("float32"), check_input=False)
            )
            y_cvbc = y_cv1 * 2 - y_cv2
            y_cv_lst.append(y_cvbc)

        y_cv_all = np.stack(y_cv_lst, axis=0)
        y_cv_lst = []
        for i in range(100):
            id = np.random.choice(np.arange(n_estimator), size=n_estimator)
            if i == 1:
                print(y_cv_all[id, :].shape)
            y_cv_selected = np.nanmean(y_cv_all[id, :], axis=0)
            y_cv_var = np.nanvar(y_cv_all[id, :], axis=0)
            y_cv_lst.append(np.sqrt((y_test - y_cv_selected) ** 2 / y_cv_var))
        taus = np.stack(y_cv_lst, axis=0)
        print(taus.shape)
        plt.hist(taus.flatten(), bins=50, range=[0, 10])
        plt.show()
        tau95 = np.percentile(taus.flatten(), 95)
        print("tau95 = {}".format(tau95))

        xpred_1 = Pipeline(self.best_models[0].steps[:-1]).transform(X_pred)
        xpred_2 = Pipeline(self.bc_models[0].steps[:-1]).transform(X_pred)
        y_pred = np.zeros((X_pred.shape[0], n_estimator), dtype=np.float64)
        for i in range(n_estimator):
            prediction1 = (
                self.best_models[0]
                    .steps[-1][1]
                    .estimators_[i]
                    .predict(xpred_1.astype("float32"), check_input=False)
            )
            prediction2 = (
                self.bc_models[0]
                    .steps[-1][1]
                    .estimators_[i]
                    .predict(xpred_2.astype("float32"), check_input=False)
            )
            y_pred[:, i] = prediction1 * 2 - prediction2
        return y_pred, tau95

    def grid_opts(self, pipe, param_grid, k=5, n_jobs=10):
        """
        grid search of hyper parameters
        :param pipe:
        :param param_grid:
        """
        print("Grid Search for pipeline of {}...".format(pipe.steps[-1][1]))
        print(n_jobs)
        rng = np.random.RandomState(42)
        grid = GridSearchCV(
            pipe, cv=k, n_jobs=n_jobs, param_grid=param_grid, verbose=1,
            # scoring=self.score
        )
        grid.fit(self.X, self.y)
        print(grid.best_params_)
        print(grid.best_score_)
        self.best_params.append(grid.best_params_)
        self.best_models.append(grid.best_estimator_)

    def setup_rf_model(self, param_grid=None):
        """
        setup rf model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                # "pca": [None],
                "learn__n_estimators": [100, 300],
                "learn__min_samples_split": [5, 30],
            }

        mdl = RandomForestRegressor(n_estimators=100, min_samples_split=5,
                                    n_jobs=-1,
                                    random_state=RANDNUM + 3)

        estimators = [
            # ("scale", StandardScaler()),
            # ("impute", KNNImputer()),
            # ("pca", PCA()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_rf_feature_model(self, param_grid=None):
        """
        setup rf model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "pca": [None],
                "learn__n_estimators": [100, 300],
                "learn__min_samples_split": [5, 30],
            }
        mdl = RandomForestRegressor(n_estimators=400, min_samples_split=2, n_jobs=-1, random_state=RANDNUM + 4)
        estimators = [
            ("scale", StandardScaler()),
            ("impute", SimpleImputer()),
            ("pca", PCA()),
            ("feature", SelectFromModel(mdl, threshold=0.01)),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_et_model(self, param_grid=None):
        """
        setup et model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "learn__n_estimators": [100, 300],
                "learn__min_samples_split": [5, 30],
            }
        mdl = ExtraTreesRegressor(
            n_estimators=100, min_samples_split=5, random_state=RANDNUM + 5
        )
        estimators = [("scale", RobustScaler()), ("pca", PCA()), ("learn", mdl)]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_xgb_model(self, param_grid=None):
        """
        setup xgboost model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                # "pca": [None],
                "learn__n_estimators": [400],
                "learn__max_depth": [9],
                # "learn__booster": ["gbtree","gblinear", "dart"],
                "learn__booster": ["gbtree"],
                "learn__colsample_bytree": [0.8, 1],
            }
        # mdl = XGBRegressor(learning_rate=0.1, n_jobs=-1, random_state=RANDNUM + 6)
        mdl = MultiOutputRegressor(
            XGBRegressor(learning_rate=0.1, n_jobs=-1), n_jobs=-1
        )
        estimators = [
            # ("scale", StandardScaler()),
            # ("impute", SimpleImputer()),
            # # ("impute", KNNImputer()),
            # # ("encoder", OrdinalEncoder()),
            # ("pca", PCA()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)

        return pipe, param_grid

    def setup_xgb_multi_model(self, param_grid=None):
        """
        setup xgboost multi-output regression model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "pca": [None],
                "learn__estimator__n_estimators": [400],
                "learn__estimator__max_depth": [9],
                # "learn__estimator__booster": ["gbtree","gblinear", "dart"],
                "learn__estimator__booster": ["dart"],
                "learn__estimator__colsample_bytree": [0.8, 1],
            }
        mdl = MultiOutputRegressor(
            XGBRegressor(learning_rate=0.1, n_jobs=-1, random_state=RANDNUM + 7),
            n_jobs=-1,
        )
        estimators = [("scale", StandardScaler()), ("pca", PCA()), ("learn", mdl)]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_lgb_model(self, param_grid=None):
        """
        setup lightgbm model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "learn__estimator__n_estimators": [100, 300],
                "learn__estimator__num_leaves": [10, 400],
                "learn__estimator__learning_rate": [0.01, 0.1],
            }
        mdl = MultiOutputRegressor(
            LGBMRegressor(
                learning_rate=0.1, n_estimators=50, num_leaves=30, random_state=RANDNUM + 8,
            ),
        )
        estimators = [
            # ("scale", RobustScaler()),
            # ("pca", PCA()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_lgb_model_lerror(self, param_grid=None):
        """
        setup lightgbm model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "learn__estimator__n_estimators": [100, 300],
                "learn__estimator__num_leaves": [10, 400],
                "learn__estimator__learning_rate": [0.01, 0.1],
            }
        mdl = MultiOutputRegressor(
            LGBMRegressor(
                learning_rate=0.1, n_estimators=50, num_leaves=30,
                objective='quantile', alpha=0.159,
                random_state=RANDNUM + 8,
            ),
        )
        estimators = [
            # ("scale", RobustScaler()),
            # ("pca", PCA()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_lgb_model_uerror(self, param_grid=None):
        """
        setup lightgbm model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "learn__estimator__n_estimators": [100, 300],
                "learn__estimator__num_leaves": [10, 400],
                "learn__estimator__learning_rate": [0.01, 0.1],
            }
        mdl = MultiOutputRegressor(
            LGBMRegressor(
                learning_rate=0.1, n_estimators=50, num_leaves=30,
                objective='quantile', alpha=0.841,
                random_state=RANDNUM + 8,
            ),
        )
        estimators = [
            # ("scale", RobustScaler()),
            # ("pca", PCA()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_lgb_model_lbound(self, param_grid=None):
        """
        setup lightgbm model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "learn__estimator__n_estimators": [100, 300],
                "learn__estimator__num_leaves": [10, 400],
                "learn__estimator__learning_rate": [0.01, 0.1],
            }
        mdl = MultiOutputRegressor(
            LGBMRegressor(
                learning_rate=0.1, n_estimators=50, num_leaves=30,
                objective='quantile', alpha=0.025,
                random_state=RANDNUM + 8,
            ),
        )
        estimators = [
            # ("scale", RobustScaler()),
            # ("pca", PCA()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_lgb_model_ubound(self, param_grid=None):
        """
        setup lightgbm model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "learn__estimator__n_estimators": [100, 300],
                "learn__estimator__num_leaves": [10, 400],
                "learn__estimator__learning_rate": [0.01, 0.1],
            }
        mdl = MultiOutputRegressor(
            LGBMRegressor(
                learning_rate=0.1, n_estimators=50, num_leaves=30,
                objective='quantile', alpha=0.975,
                random_state=RANDNUM + 8,
            ),
        )
        estimators = [
            # ("scale", RobustScaler()),
            # ("pca", PCA()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_mlp_model(self, param_grid=None):
        """
        setup mlp model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "learn__hidden_layer_sizes": [5, 300],
                "learn__learning_rate_init": [0.01, 0.1],
            }
        mdl = MLPRegressor(
            learning_rate_init=0.1, hidden_layer_sizes=(50,), random_state=RANDNUM + 9
        )
        estimators = [("scale", RobustScaler()), ("pca", PCA()), ("learn", mdl)]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_lassocv_model(self, param_grid=None):
        """
        setup lassocv model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {}
        mdl = LassoCV(random_state=RANDNUM + 10)
        estimators = [("scale", RobustScaler()),
                      # ("pca", PCA()),
                      ("learn", mdl)]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_ridgecv_model(self, param_grid=None):
        """
        setup lassocv model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "scale": [
                    StandardScaler(),
                    RobustScaler(),
                    PowerTransformer(),
                    QuantileTransformer(),
                ],
                "poly": [PolynomialFeatures(1), PolynomialFeatures(2)],
            }
        mdl = MultiOutputRegressor(
            RidgeCV(alphas=[1e-3, 1e-2, 1e-1, 1])
        )
        estimators = [
            ("scale", RobustScaler()),
            ("poly", PolynomialFeatures()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_rfecv_model(self, param_grid=None):
        """
        setup RFE model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {
                "scale": [
                    StandardScaler(),
                    RobustScaler(),
                    PowerTransformer(),
                    QuantileTransformer(),
                ],
                "anova__percentile": [5, 10, 20],
                "poly": [PolynomialFeatures(1), PolynomialFeatures(2)],
            }
        # anova = SelectPercentile(f_regression)
        anova = SelectPercentile(mutual_info_regression)
        rfe = RFECV(RidgeCV(alphas=[1e-3, 1e-2, 1e-1, 1]), cv=5, step=1)
        estimators = [
            ("scale", RobustScaler()),
            ("anova", anova),
            ("poly", PolynomialFeatures(2)),
            ("learn", rfe),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_elascv_model(self, param_grid=None):
        """
        setup ElasticNetCV model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {}
        mdl = ElasticNetCV(
            l1_ratio=[0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99], random_state=RANDNUM + 12, n_jobs=-1
        )
        estimators = [
            ("scale", RobustScaler()),
            ("impute", KNNImputer()),
            ("pca", PCA()),
            ("poly", PolynomialFeatures(1)),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_svr_model(self, param_grid=None):
        """
        setup svr model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {"learn__C": [1, 100], "learn__epsilon": [0.01, 0.1]}
        mdl = SVR(C=1, epsilon=0.01)
        estimators = [
            ("scale", RobustScaler()),
            ("impute", SimpleImputer()),
            ("pca", PCA()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid

    def setup_knn_model(self, param_grid=None):
        """
        setup knn model
        :return: pipe, param_grid
        """
        if param_grid is None:
            param_grid = {"pca__n_components": [2, 10, 30], "learn__n_neighbors": [3, 30]}
        mdl = KNeighborsRegressor(n_neighbors=5, weights="distance", n_jobs=-1)
        estimators = [
            ("scale", RobustScaler()),
            ("impute", SimpleImputer()),
            ("pca", PCA()),
            ("learn", mdl),
        ]
        pipe = Pipeline(estimators)
        return pipe, param_grid
