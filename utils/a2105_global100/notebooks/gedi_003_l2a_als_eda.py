# import modules
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rioxarray
import seaborn as sns
import urllib3
import xarray as xr
from scipy.cluster import hierarchy
from scipy.stats import spearmanr
from collections import defaultdict
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import roc_auc_score, r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
from dtreeviz.trees import dtreeviz

sys.path.append('a2105_global100')
# sys.path.append('/data2/a2105_global100')
# sys.path.append('/work/codes/a2105_global100')
from a2105_global100.ml_functions import data_train_rfe, density_scatter_plot, data_train_ridgeClassifier

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

if __name__ == "__main__":
    start = time.time()
    os.chdir("E:\global_100m\gedi_data")
    # os.chdir("/data2/output")
    # os.chdir("/work/output")

    df2 = pd.read_parquet(f"gedi_002_l2av2_250m_als_overlapv0v1_power_df3.pqt").convert_dtypes()
    # df2 = pd.read_parquet(f"gedi_002_l2av2_250m_als_overlapv0v1_df3.pqt").convert_dtypes()
    # df2 = pd.read_parquet(f"gedi_grids/gedi_002_l2av2_250m_als_overlap_df3.pqt").convert_dtypes()
    # df2 = pd.read_parquet(f"gedi_grids/gedi_002_l2av2_250m_als_overlapv0v1_df3.pqt").convert_dtypes()
    # df2 = df2.apply(pd.to_numeric, errors='coerce')
    print(df2.info())
    print(df2.columns)
    # df2a = df2

    df4 = pd.read_parquet(f"gedi_002_l2av2_250m_als_testv0_power_df3.pqt").convert_dtypes()

    out_file = "../lc/gfc_gain_loss_250m.tif"
    da0 = rioxarray.open_rasterio(out_file, chunks=[1, 3000, 3000])
    da1 = da0.mean("band")
    ind1 = da1.sel(y=xr.DataArray(df2.y.values, dims='z'),
                   x=xr.DataArray(df2.x.values, dims='z'),
                   method="nearest", tolerance=0.0015)
    df2a = df2[ind1.values == 0]
    ind1 = da1.sel(y=xr.DataArray(df4.y.values, dims='z'),
                   x=xr.DataArray(df4.x.values, dims='z'),
                   method="nearest", tolerance=0.0015)
    df4a = df4[ind1.values == 0]

    df2a['RH90maxovmean'] = (df2a.rh90_max / np.abs(df2a.rh90_mean + 1e-5)).astype(float)
    df2a['sens_diff1'] = df2a['sensitivity_mean'].to_numpy('float64')*100 - df2a['landsat_vcf_mean'].to_numpy('float64')
    df2a['sens_diff2'] = df2a['sensitivity_mean'].to_numpy('float64')*100 - df2a['modis_vcf_mean'].to_numpy('float64')
    df2a['elev_diff1'] = df2a['elev_lowest_mean'].to_numpy('float64') - df2a['elev_tandem_mean'].to_numpy('float64')
    df2a['elev_diff2'] = df2a['elev_lowest_mean'].to_numpy('float64') - df2a['elev_srtm_mean'].to_numpy('float64')

    df4a['RH90maxovmean'] = (df4a.rh90_max / np.abs(df4a.rh90_mean + 1e-5)).astype(float)
    df4a['sens_diff1'] = df4a['sensitivity_mean'].to_numpy('float64')*100 - df4a['landsat_vcf_mean'].to_numpy('float64')
    df4a['sens_diff2'] = df4a['sensitivity_mean'].to_numpy('float64')*100 - df4a['modis_vcf_mean'].to_numpy('float64')
    df4a['elev_diff1'] = df4a['elev_lowest_mean'].to_numpy('float64') - df4a['elev_tandem_mean'].to_numpy('float64')
    df4a['elev_diff2'] = df4a['elev_lowest_mean'].to_numpy('float64') - df4a['elev_srtm_mean'].to_numpy('float64')

    # fig, ax = plt.subplots(figsize=(6, 4))
    # ax.hist(df2a['shot_count'].to_numpy('float64'), bins=np.arange(2, 14), alpha=0.7, rwidth=0.85)
    # ax.set_xlabel("Number of shots per pixel")
    # ax.set_ylabel("Pixel counts")
    # plt.savefig(f"gedi_003_shot_counts_250m_hist.png",
    #             dpi=300, bbox_inches='tight')

    df2a = df2a.drop('elev_bias_mean', axis=1)
    df3a = df2a[df2a.x > 33]
    # df3b = df2a[(df2a.x > 15) & (df2a.x <= 33)]
    df3b = df2a[(df2a.x <= 33)]
    df3c = df2a[df2a.x <= 15]

    df4a = df4a.drop('elev_bias_mean', axis=1)
    df5a = df4a[df4a.x > 33]
    # df5b = df4a[(df4a.x > 15) & (df4a.x <= 33)]
    df5b = df4a[(df4a.x <= 33)]
    df5c = df4a[df4a.x <= 15]

    # df2a, df3a and df3b separate models
    df_lst = [df2a, df3a, df3b, df3c]
    df_lst_test = [df4a, df5a, df5b, df5c]
    # ind2 = np.concatenate([np.arange(4, 18), np.array([20, 21]), np.arange(26, 30), np.arange(32, 46), np.array([58])])
    # ind2 = np.concatenate([np.arange(5, 14), np.arange(40, 49)])
    ind2 = np.concatenate([np.arange(5, 15), np.arange(40, 50)])
    ind3 = np.concatenate(
        [np.arange(5, 21), np.array([26, 27, ]), np.arange(32, 37), np.arange(40, 49, 74), np.arange(76, 80)])
    # ind3 = [74]   # shot_count
    print(df2a.columns[ind2])
    print(df2a.columns[ind3])

    # selcols = [
    #     ['sensitivity_mean', 'rh98_std_mean', 'num_modes_mean', 'landsat_vcf_mean', 'rh2_mean',
    #      'elev_diff2', 'RH90maxovmean', 'energy_lowest_mean_mean', 'energy_lowest_std_mean', 'sens_diff1',
    #      'elev_lowest_mean', 'energy_total_mean', 'elev_bias_mean', 'solar_elev_mean'],
    #     ['sensitivity_mean', 'rh98_std_mean', 'num_modes_mean', 'landsat_vcf_mean', 'rh2_mean',
    #      'elev_diff2', 'RH90maxovmean', 'energy_lowest_mean_mean', 'energy_lowest_std_mean', 'sens_diff1',
    #      'elev_lowest_mean', 'energy_total_mean', 'elev_bias_mean', 'solar_elev_mean'],
    #     ['sensitivity_mean', 'rh98_std_mean', 'num_modes_mean', 'landsat_vcf_mean', 'rh2_mean',
    #      'elev_diff2', 'RH90maxovmean', 'energy_lowest_mean_mean', 'energy_lowest_std_mean', 'sens_diff1',
    #      'elev_lowest_mean', 'energy_total_mean', 'elev_bias_mean', 'solar_elev_mean'],
    # ]
    # selcols = [
    #     ['sensitivity_mean', 'num_modes_mean', 'rh2_mean', 'rh5_mean',
    #      'elev_diff1', 'elev_diff2', 'energy_lowest_mean_mean',
    #      'beam_mean', 'solar_elev_mean', 'shot_count',
    #      'RH90maxovmean', 'energy_lowest_std_mean',
    #      'rh98_std_mean', 'sens_diff1', 'sens_diff2', 'pft_class_mean',
    #      'energy_total_mean', 'elev_srtm_mean', 'landsat_vcf_mean', 'modis_vcf_mean'
    #      ],
    # ]
    selcols = []
    # dtcols = [
    #     ['energy_total_mean', 'rh2_mean', 'RH90maxovmean', 'sensitivity_mean', ],
    #     ['landsat_vcf_mean', 'rh10_mean', 'rh50_mean', 'elev_lowest_mean'],
    #     ['elev_diff1', 'energy_lowest_mean_mean', 'rh25_mean', 'elev_lowest_mean', ],
    #     ['energy_total_mean'],
    # ]
    dtcols = [
        ['rh25_mean', 'rh5_mean', 'energy_lowest_mean_mean', 'energy_total_mean'],
        ['rh5_mean', 'rh10_mean', 'rh98_std_mean', 'rh2_mean'],
        ['rh2_mean', 'modis_vcf_mean', 'sens_diff2', 'rh5_mean'],
        ['energy_total_mean'],
    ]

    # test set
    i_df = 0
    df1t = df_lst_test[i_df][df_lst_test[i_df].shot_count >= 7]
    X = df1t.iloc[:, ind2].to_numpy('float64')
    y = df1t.target_0.to_numpy('float64')
    print(X.shape)
    xgb = data_train_rfe(X, y, outname=f"gedi_003_als_model_i{i_df}_rfe_n7power_test")
    r2, rmse = density_scatter_plot(
        y,
        xgb[0].best_models[0].predict(X),
        file_name=f"gedi_003_als_model_i{i_df}_rfe_n7power_test_xyscatter.png",
    )
    id_select = xgb[0].best_models[0][1].get_support()
    df_col = df1t.iloc[:, ind2].columns[id_select]
    print(df_col)
    pred_tf = np.zeros(y.shape)
    pred_y = xgb[0].best_models[0].predict(X)
    diff_y = pred_y - y
    pred_tf[diff_y > 2] = 1
    pred_tf[diff_y > 5] = 2
    pred_tf[diff_y > 10] = 3
    pred_tf[diff_y < -2] = -1
    pred_tf[diff_y < -5] = -2
    pred_tf[diff_y < -10] = -3
    df1t['Retrieval quality'] = pred_tf
    df1t['Residual'] = xgb[0].best_models[0].predict(X[:, :]) - y
    df1t['Retrieval class'] = (np.abs(df1t['Retrieval quality']) >= 1).astype(float)

    for i_df in range(len(df_lst)):
        df1x = df_lst[i_df][df_lst[i_df].shot_count >= 7]
        # df1x = df1x[df1x.energy_lowest_mean_mean > 2000]
        # df1x = df1x[df1x.elev_diff2 < 2]
        # df1x = df1x[df1x.elev_bias_mean < 0.05]
        # df1x = df1x[df1x.RH90maxovmean <= 1.8]

        X = df1x.iloc[:, ind2].to_numpy('float64')
        y = df1x.target_0.to_numpy('float64')
        print(X.shape)
        xgb = data_train_rfe(X, y, outname=f"gedi_003_als_model_i{i_df}_rfe_n7power")
        r2, rmse = density_scatter_plot(
            y,
            xgb[0].best_models[0].predict(X),
            file_name=f"gedi_003_als_model_i{i_df}_rfe_n7power_xyscatter.png",
        )
        id_select = xgb[0].best_models[0][1].get_support()
        df_col = df1x.iloc[:, ind2].columns[id_select]
        print(df_col)

        pred_tf = np.zeros(y.shape)
        pred_y = xgb[0].best_models[0].predict(X)
        diff_y = pred_y - y
        print(diff_y.shape)
        print(y.shape)
        print(diff_y.dtype)
        pred_tf[diff_y > 2] = 1
        pred_tf[diff_y > 5] = 2
        pred_tf[diff_y > 10] = 3
        pred_tf[diff_y < -2] = -1
        pred_tf[diff_y < -5] = -2
        pred_tf[diff_y < -10] = -3
        df1x['Retrieval quality'] = pred_tf
        df1x['Residual'] = xgb[0].best_models[0].predict(X[:, :]) - y

        # fig, ax = plt.subplots(figsize=[6, 4])
        # sns.scatterplot(x='target_0', y=xgb[0].best_models[0].predict(X[:, :]), hue='Retrieval quality', palette='coolwarm',
        #                 data=df1x)
        # ax.set_xlabel('MCH')
        # ax.set_ylabel('Predicted')
        # ax.set_xlim([-10, 42])
        # ax.set_ylim([-10, 42])
        # plt.tight_layout()
        # plt.savefig(f"gedi_003_als_mch_vs_pred_xyscatter_quality_n7power_i{i_df}.png", dpi=300, bbox_inches='tight')
        # plt.close(fig)

        # for i in ind3:
        #     fig, ax = plt.subplots(figsize=[10, 4])
        #     ax = sns.boxplot(x="Retrieval quality", y=df1x.columns[i], data=df1x, showfliers=False)
        #     ax.set_xlabel('Retrieval quality')
        #     ax.set_ylabel(df1x.columns[i])
        #     plt.tight_layout()
        #     plt.savefig(f"gedi_003_als_mch_vs_pred_boxplot_{df1x.columns[i]}_n7power_i{i_df}.png",
        #                 dpi=300, bbox_inches='tight')
        #     plt.close(fig)

        df1x['Retrieval class'] = (np.abs(df1x['Retrieval quality']) >= 1).astype(float)

        df0 = df1x.iloc[:, ind3]
        # fig, ax = plt.subplots(figsize=[16, 12])
        # sns.heatmap(df0.corr(), annot=True, vmin=-1, vmax=1, center=0, cmap='coolwarm')
        # plt.savefig(f"gedi_003_als_corr_matrix_n7power_i{i_df}.png", dpi=300, bbox_inches='tight')
        # plt.close(fig)

        fig, ax1 = plt.subplots(figsize=(8, 6))
        corr = spearmanr(df0.iloc[:, :]).correlation
        corr_linkage = hierarchy.ward(corr)
        dendro = hierarchy.dendrogram(
            corr_linkage, labels=df0.iloc[:, :].columns.tolist(), ax=ax1, leaf_rotation=90
        )
        plt.savefig(f"gedi_003_als_dendroplot_n7power_i{i_df}.png", dpi=300, bbox_inches='tight')
        plt.close(fig)

        cluster_ids = hierarchy.fcluster(corr_linkage, 1, criterion='distance')
        cluster_id_to_feature_ids = defaultdict(list)
        for idx, cluster_id in enumerate(cluster_ids):
            cluster_id_to_feature_ids[cluster_id].append(idx)
        selected_features = [v[0] for v in cluster_id_to_feature_ids.values()]
        selcols = df0.columns[selected_features]


        # Use selected columns and n_shots >= 7
        X_err = df1x[selcols]
        y_err = df1x['Retrieval class'].to_numpy('float64')
        # y_err = df1x['Retrieval quality'].to_numpy('float64')
        xgb, X_test, y_test = data_train_ridgeClassifier(X_err, y_err, outname=f"gedi_003_als_errmodel_n7power_i{i_df}_rfe")

        result = permutation_importance(xgb.best_models[0], X_err, y_err, n_repeats=100,
                                        random_state=42, n_jobs=20)
        sorted_idx = result.importances_mean.argsort()
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.boxplot(result.importances[sorted_idx].T,
                   vert=False, labels=X_err.columns[sorted_idx])
        fig.tight_layout()
        plt.savefig(f"gedi_003_als_permutation_importance_n7power_i{i_df}.png", dpi=300, bbox_inches='tight')
        plt.close(fig)


        # find decision rules
        X_err = df1x[dtcols[i_df]]
        y_err = df1x['Retrieval class'].to_numpy('float64')
        # y_err = df1x['Retrieval quality'].to_numpy('float64')
        X_train, X_test, y_train, y_test = train_test_split(
            X_err, y_err, test_size=0.2, random_state=77
        )

        print(f"depth is {len(dtcols[i_df])}")
        clf0 = DecisionTreeClassifier(random_state=66, max_depth=4)
        # clf0 = DecisionTreeClassifier(random_state=66, max_depth=len(dtcols[i_df]))
        # clf0 = DecisionTreeRegressor(random_state=66, max_depth=3)
        # clf0.fit(X_err, y_err)
        # path = clf0.cost_complexity_pruning_path(X_err, y_err)
        clf0.fit(X_train, y_train)
        path = clf0.cost_complexity_pruning_path(X_train, y_train)
        ccp_alphas, impurities = path.ccp_alphas, path.impurities
        clfs = []
        for ccp_alpha in ccp_alphas:
            # clf = DecisionTreeClassifier(random_state=66, ccp_alpha=ccp_alpha, max_depth=len(dtcols[i_df]))
            clf = DecisionTreeClassifier(random_state=66, ccp_alpha=ccp_alpha, max_depth=4)
            # clf = DecisionTreeRegressor(random_state=66, ccp_alpha=ccp_alpha, max_depth=3)
            # clf.fit(X_err, y_err)
            clf.fit(X_train, y_train)
            clfs.append(clf)
        clfs = clfs[:-1]
        ccp_alphas = ccp_alphas[:-1]


        X_test = df1t[dtcols[i_df]]
        y_test = df1t['Retrieval class'].to_numpy('float64')
        # y_test = df1t['Retrieval quality'].to_numpy('float64')

        # train_scores = [roc_auc_score(y_err, clf.predict(X_err)) for clf in clfs]
        train_scores = [roc_auc_score(y_train, clf.predict(X_train)) for clf in clfs]
        test_scores = [roc_auc_score(y_test, clf.predict(X_test)) for clf in clfs]
        # train_scores = [mean_squared_error(y_err, clf.predict(X_err)) for clf in clfs]
        # test_scores = [mean_squared_error(y_test, clf.predict(X_test)) for clf in clfs]

        fig, ax = plt.subplots()
        ax.set_xlabel("alpha")
        ax.set_ylabel(r"$Score$")
        ax.set_title("AUC-ROC score vs alpha")
        # ax.set_title("Regression score vs alpha")
        ax.plot(ccp_alphas, train_scores, marker='o', label="train")
        ax.plot(ccp_alphas, test_scores, marker='o', label="test")
        ax.legend()
        fig.tight_layout()
        plt.savefig(f"gedi_003_als_accuracy_n7power_i{i_df}.png", dpi=300, bbox_inches='tight')
        plt.close(fig)

        viz = dtreeviz(clf0, X_train, y_train,
                       target_name="Retrievals",
                       feature_names=X_err.columns.values,
                       class_names=["good", "bad"],
                       )
        viz.save(f"gedi_003_als_tree_plot0_n7power_i{i_df}.svg")

        idx = np.where(test_scores > max(test_scores)-0.01)[0][-1]
        print(f"alpha is {ccp_alphas[idx]}")
        viz = dtreeviz(clfs[idx], X_train, y_train,
                       target_name="Retrievals",
                       feature_names=X_err.columns.values,
                       class_names=["good", "bad"]
                       )
        viz.save(f"gedi_003_als_tree_plot{idx}_n7power_i{i_df}.svg")


    # filtered data
    i_df = 0
    df4 = df_lst[i_df][df_lst[i_df].shot_count >= 7]
    # df4 = df4[
    #     (df4.rh2_mean>-3.11) & (df4.energy_total_mean>4049) |
    #     (df4.rh2_mean <= -3.11) & (df4.energy_total_mean > 4858)
    #     ]
    # df4 = df4[
    #     (df4.energy_lowest_mean_mean >5121) |
    #     ((df4.energy_lowest_mean_mean <=5121) & (df4.energy_total_mean>4407) & (df4.sensitivity_mean<=0.95)) |
    #     ((df4.energy_lowest_mean_mean <= 5121) & (df4.energy_total_mean > 5497) & (df4.sensitivity_mean > 0.95))
    #     ]
    df4 = df4[
        (df4.rh25_mean > 8.44) |
        ((df4.rh25_mean > 0) & (df4.energy_total_mean>10000)) |
        ((df4.rh25_mean <= 0) & (df4.energy_total_mean > 5000))
        ]
    print(df4.shape)
    X = df4.iloc[:, ind2].to_numpy('float64')
    y = df4.target_0.to_numpy('float64')
    xgb = data_train_rfe(X, y, outname=f"gedi_003_als_model_filtered_n7power_i{i_df}_rfe")
    r2, rmse = density_scatter_plot(
        y,
        xgb[0].best_models[0].predict(X),
        file_name=f"gedi_003_als_model_filtered_n7power_i{i_df}_rfe_xyscatter.png",
    )
    id_select = xgb[0].best_models[0][1].get_support()
    df_col = df4.iloc[:, ind2].columns[id_select]
    print(df_col)


    i_df = 1
    df4 = df_lst[i_df][df_lst[i_df].shot_count >= 7]
    df4a = df4[
        (df4.rh98_std_mean<=180) |
        ((df4.rh98_std_mean > 180) & (df4.rh10_mean < 0.54))
    ]
    i_df = 2
    df4 = df_lst[i_df][df_lst[i_df].shot_count >= 7]
    df4b = df4[
        (df4.rh5_mean <= -2.56) |
        ((df4.rh5_mean > -2.56) & (df4.sens_diff2 <= 28.4))
    ]
    df4 = pd.concat([df4a, df4b], ignore_index=True)
    print(df4.shape)
    X = df4.iloc[:, ind2].to_numpy('float64')
    y = df4.target_0.to_numpy('float64')
    xgb = data_train_rfe(X, y, outname=f"gedi_003_als_model_filtered2_n7power_i{12}_rfe")
    r2, rmse = density_scatter_plot(
        y,
        xgb[0].best_models[0].predict(X),
        file_name=f"gedi_003_als_model_filtered2_n7power_i{12}_rfe_xyscatter.png",
    )
    id_select = xgb[0].best_models[0][1].get_support()
    df_col = df4.iloc[:, ind2].columns[id_select]
    print(df_col)



    print(time.time() - start)


    df1 = pd.read_parquet(f"gedi_002_l2av2_250m_als_overlapv0v1_power_df3.pqt").convert_dtypes()
    df1 = df1[df1.shot_count >= 7]
    df2 = pd.read_parquet(f"gedi_002_l2av2_250m_als_overlapv0v1_coverage_df3.pqt").convert_dtypes()
    df2 = df2[df2.shot_count >= 7]
    y1 = df1.rh98_mean.values
    y2 = df2.rh98_mean.values
    plt.hist(y1, bins=np.arange(0, 60, 3), alpha=0.6)
    plt.hist(y2, bins=np.arange(0, 60, 3), alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"gedi_003_rh98_power_vs_cover_hist_i0.png", dpi=300, bbox_inches='tight')
    plt.close()


    df1 = pd.read_parquet(f"gedi_002_l2av2_250m_als_overlapv0v1_power_df3.pqt").convert_dtypes()
    df1 = df1[df1.shot_count >= 7]
    df1 = df1[df1.x >33]
    df2 = pd.read_parquet(f"gedi_002_l2av2_250m_als_overlapv0v1_coverage_df3.pqt").convert_dtypes()
    df2 = df2[df2.shot_count >= 7]
    df2 = df2[df2.x >33]
    y1 = df1.rh98_mean.values
    y2 = df2.rh98_mean.values
    plt.hist(y1, bins=np.arange(0, 60, 3), alpha=0.6)
    plt.hist(y2, bins=np.arange(0, 60, 3), alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"gedi_003_rh98_power_vs_cover_hist_i1.png", dpi=300, bbox_inches='tight')
    plt.close()

    df1 = pd.read_parquet(f"gedi_002_l2av2_250m_als_overlapv0v1_power_df3.pqt").convert_dtypes()
    df1 = df1[df1.shot_count >= 7]
    df1 = df1[df1.x <= 15]
    df2 = pd.read_parquet(f"gedi_002_l2av2_250m_als_overlapv0v1_coverage_df3.pqt").convert_dtypes()
    df2 = df2[df2.shot_count >= 7]
    df2 = df2[df2.x <= 15]
    y1 = df1.rh98_mean.values
    y2 = df2.rh98_mean.values
    plt.hist(y1, bins=np.arange(0, 60, 3), alpha=0.6)
    plt.hist(y2, bins=np.arange(0, 60, 3), alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"gedi_003_rh98_power_vs_cover_hist_i3.png", dpi=300, bbox_inches='tight')
    plt.close()

    df1 = pd.read_parquet(f"gedi_002_l2av2_250m_als_overlapv0v1_power_df3.pqt").convert_dtypes()
    df1 = df1[df1.shot_count >= 7]
    df1 = df1[(df1.x <=33) & (df1.x>15)]
    df2 = pd.read_parquet(f"gedi_002_l2av2_250m_als_overlapv0v1_coverage_df3.pqt").convert_dtypes()
    df2 = df2[df2.shot_count >= 7]
    df2 = df2[(df2.x <=33) & (df2.x>15)]
    y1 = df1.rh98_mean.values
    y2 = df2.rh98_mean.values
    plt.hist(y1, bins=np.arange(0, 60, 3), alpha=0.6)
    plt.hist(y2, bins=np.arange(0, 60, 3), alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"gedi_003_rh98_power_vs_cover_hist_i2.png", dpi=300, bbox_inches='tight')
    plt.close()


