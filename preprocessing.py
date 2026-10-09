import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def handle_absences(X, strategy='mean'):
    """
    Obsługa nieobecności w wektorach głosowań.
    Usuwa kolumny z samymi NaN i uzupełnia pozostałe zgodnie ze strategią.
    """

    all_nan_cols = np.where(np.all(np.isnan(X), axis=0))[0]
    if len(all_nan_cols) > 0:
        print(f"{len(all_nan_cols)} columns contain only NaN values — removing them.")
        print(f"Column indices: {all_nan_cols.tolist()}")
        X = np.delete(X, all_nan_cols, axis=1)

    if strategy == 'mean':
        col_means = np.nanmean(X, axis=0)
        nan_mask = np.isnan(X)
        X[nan_mask] = np.take(col_means, np.where(nan_mask)[1])

    elif strategy == 'zero':
        X = np.nan_to_num(X, nan=0.0)

    elif strategy == 'ignore':
        nan_ratio = np.isnan(X).mean(axis=0)
        valid_cols = nan_ratio <= 0.3
        dropped = np.where(~valid_cols)[0]
        if len(dropped) > 0:
            print(f"{len(dropped)} columns dropped (>30% NaN). Indices: {dropped.tolist()}")
        X = X[:, valid_cols]
        col_means = np.nanmean(X, axis=0)
        nan_mask = np.isnan(X)
        X[nan_mask] = np.take(col_means, np.where(nan_mask)[1])

    return X


def filter_low_variance_features(X, min_std=0.01):
    feature_std = X.std(axis=0)
    keep_mask = feature_std >= min_std
    removed_count = int((~keep_mask).sum())
    return X[:, keep_mask].astype(np.float32), removed_count


def apply_optional_scaling(X, do_scale=True):
    if do_scale:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    return X.astype(np.float32)


def apply_pca(X, n_components=None):
    if n_components is not None and 0 < n_components < X.shape[1]:
        pca = PCA(n_components=n_components, svd_solver="randomized")
        X = pca.fit_transform(X)
    return X.astype(np.float32)