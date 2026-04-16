"""
validation.py
-------------
Cluster validity indices:
  - Silhouette Score       (higher = better, [-1, 1])
  - Davies-Bouldin Index   (lower = better, [0, +∞))
  - Dunn Index             (higher = better, (0, +∞))
"""

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.spatial.distance import cdist
from dataclasses import dataclass


@dataclass
class ValidationResult:
    k: int
    silhouette: float
    davies_bouldin: float
    dunn: float


def compute_dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute the Dunn Index for a clustering solution.

    Dunn = min(inter-cluster distances) / max(intra-cluster diameters)

    Higher is better.

    Parameters
    ----------
    X      : np.ndarray, shape (n_samples, n_features)
    labels : np.ndarray, shape (n_samples,)

    Returns
    -------
    float
    """
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)

    if n_clusters < 2:
        return 0.0

    # ── Intra-cluster diameters ────────────────────────────────────────────────
    intra_diameters = []
    clusters = []
    for lbl in unique_labels:
        mask = labels == lbl
        pts = X[mask]
        clusters.append(pts)
        if len(pts) < 2:
            intra_diameters.append(0.0)
        else:
            # Max pairwise distance within cluster
            dists = cdist(pts, pts, metric="euclidean")
            intra_diameters.append(float(dists.max()))

    max_diameter = max(intra_diameters) if intra_diameters else 1.0
    if max_diameter == 0:
        return 0.0

    # ── Inter-cluster distances ────────────────────────────────────────────────
    min_inter = np.inf
    for i in range(n_clusters):
        for j in range(i + 1, n_clusters):
            # Min distance between any two points in clusters i and j
            inter_dists = cdist(clusters[i], clusters[j], metric="euclidean")
            min_inter = min(min_inter, float(inter_dists.min()))

    return min_inter / max_diameter


def validate_all_k(
    X_scaled: np.ndarray,
    elbow_result,
    k_min: int = 2,
    k_max: int = 10,
) -> pd.DataFrame:
    """
    Compute all three validity indices for each k in the elbow_result.

    Parameters
    ----------
    X_scaled     : scaled feature matrix
    elbow_result : ElbowResult from clustering.py

    Returns
    -------
    pd.DataFrame with columns [k, Silhouette, Davies-Bouldin, Dunn]
    """
    rows = []
    for k in elbow_result.k_values:
        if k < k_min or k > k_max:
            continue
        labels = elbow_result.results[k].labels

        sil = silhouette_score(X_scaled, labels)
        db  = davies_bouldin_score(X_scaled, labels)
        dunn = compute_dunn_index(X_scaled, labels)

        rows.append({
            "k": k,
            "Silhouette ↑": round(sil, 4),
            "Davies-Bouldin ↓": round(db, 4),
            "Dunn ↑": round(dunn, 4),
        })

    return pd.DataFrame(rows).set_index("k")


def recommend_best_k(validation_df: pd.DataFrame) -> dict:
    """
    Recommend the best k for each index individually and return a consensus.

    Returns
    -------
    dict with keys: best_silhouette_k, best_db_k, best_dunn_k, consensus_k
    """
    best_sil_k = int(validation_df["Silhouette ↑"].idxmax())
    best_db_k  = int(validation_df["Davies-Bouldin ↓"].idxmin())
    best_dunn_k = int(validation_df["Dunn ↑"].idxmax())

    # Consensus: most common best k (mode), fall back to silhouette
    votes = [best_sil_k, best_db_k, best_dunn_k]
    from collections import Counter
    consensus_k = Counter(votes).most_common(1)[0][0]

    return {
        "best_silhouette_k": best_sil_k,
        "best_db_k":         best_db_k,
        "best_dunn_k":       best_dunn_k,
        "consensus_k":       consensus_k,
    }
