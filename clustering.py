"""
clustering.py
-------------
K-means clustering with elbow method and PCA dimensionality reduction.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ClusteringResult:
    k: int
    labels: np.ndarray            # shape (n_consumers,)
    inertia: float
    centers_scaled: np.ndarray    # shape (k, n_features) in scaled space
    centers_original: Optional[np.ndarray] = None  # shape (k, n_features) original space
    pca_coords: Optional[np.ndarray] = None         # shape (n_consumers, 2)
    pca_variance: Optional[np.ndarray] = None       # shape (2,) explained variance ratio


@dataclass
class ElbowResult:
    k_values: list[int]
    inertias: list[float]
    results: dict = field(default_factory=dict)  # k -> ClusteringResult


def run_elbow(
    X_scaled: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    seed: int = 42,
) -> ElbowResult:
    """
    Run K-means for k = k_min to k_max and collect inertia values.

    Parameters
    ----------
    X_scaled : np.ndarray
        Scaled feature matrix, shape (n_consumers, n_features).
    k_min, k_max : int
        Range of k values to test.
    seed : int
        Random state for reproducibility.

    Returns
    -------
    ElbowResult
    """
    k_values = list(range(k_min, k_max + 1))
    inertias = []
    results = {}

    # Compute PCA once for all k
    pca = PCA(n_components=2, random_state=seed)
    pca_coords = pca.fit_transform(X_scaled)

    for k in k_values:
        km = KMeans(n_clusters=k, random_state=seed, n_init=20, max_iter=500)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
        results[k] = ClusteringResult(
            k=k,
            labels=km.labels_,
            inertia=km.inertia_,
            centers_scaled=km.cluster_centers_,
            pca_coords=pca_coords,
            pca_variance=pca.explained_variance_ratio_,
        )

    return ElbowResult(k_values=k_values, inertias=inertias, results=results)


def get_cluster_result(
    elbow: ElbowResult,
    k: int,
    df_features: "pd.DataFrame",
    scaler,
) -> ClusteringResult:
    """
    Retrieve the ClusteringResult for a chosen k and compute
    cluster centers in the original (unscaled) feature space.
    """
    result = elbow.results[k]
    # Inverse-transform cluster centers
    result.centers_original = scaler.inverse_transform(result.centers_scaled)
    return result


def get_cluster_profiles(
    df_features: "pd.DataFrame",
    labels: np.ndarray,
    feature_labels: dict,
) -> pd.DataFrame:
    """
    Compute the mean value of each feature per cluster.

    Returns
    -------
    pd.DataFrame  shape (k, n_features), index = cluster id
    """
    df = df_features.copy()
    df["cluster"] = labels
    profile = df.groupby("cluster").mean()
    profile.columns = [feature_labels.get(c, c) for c in profile.columns]
    return profile


def suggest_best_k(k_values: list[int], inertias: list[float]) -> int:
    """
    Simple elbow detection using the 'knee point' method
    (maximum curvature = second derivative).
    """
    if len(k_values) < 3:
        return k_values[0]

    inertias_arr = np.array(inertias, dtype=float)
    # Normalize
    norm = (inertias_arr - inertias_arr.min()) / (inertias_arr.max() - inertias_arr.min() + 1e-9)
    # Second derivative
    second_diff = np.diff(norm, n=2)
    best_idx = int(np.argmax(second_diff)) + 1   # +1 offset from double diff
    return k_values[best_idx]
