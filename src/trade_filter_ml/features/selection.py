"""Feature pruning: drop near-duplicates by correlation clustering, then keep stable importances.

Both steps must run inside training folds only; nothing here looks at test rows. Permutation
importance is computed per fold with a caller-supplied model factory and split iterator, so the
same code serves any model and any purged splitter.
"""

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.base import BaseEstimator
from sklearn.inspection import permutation_importance


def correlation_clusters(features: pd.DataFrame, threshold: float = 0.9) -> list[list[str]]:
    """Group features whose absolute Spearman correlation exceeds ``threshold`` (complete link)."""
    corr = features.corr(method="spearman").abs().fillna(0.0).to_numpy(copy=True)
    np.fill_diagonal(corr, 1.0)
    distance = np.clip(1.0 - corr, 0.0, None)
    linkage = hierarchy.linkage(squareform(distance, checks=False), method="complete")
    ids = hierarchy.fcluster(linkage, t=1.0 - threshold, criterion="distance")
    clusters: dict[int, list[str]] = {}
    for name, cluster_id in zip(features.columns, ids, strict=True):
        clusters.setdefault(int(cluster_id), []).append(str(name))
    order = {name: i for i, name in enumerate(features.columns)}
    return sorted(clusters.values(), key=lambda members: order[members[0]])


def drop_near_duplicates(features: pd.DataFrame, threshold: float = 0.9) -> list[str]:
    """Return one representative per cluster: the member with the fewest missing values."""
    missing = features.isna().mean()
    order = {name: i for i, name in enumerate(features.columns)}
    return [
        min(c, key=lambda f: (float(missing[f]), order[f]))
        for c in correlation_clusters(features, threshold)
    ]


def permutation_importance_by_fold(
    make_model: Callable[[], BaseEstimator],
    features: pd.DataFrame,
    labels: pd.Series,
    weights: pd.Series,
    splits: Iterable[tuple[np.ndarray, np.ndarray]],
    *,
    scoring: str = "neg_log_loss",
    n_repeats: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """Return the mean score drop from permuting each feature, one row per fold."""
    rows = []
    for fold, (train, test) in enumerate(splits):
        model = make_model()
        model.fit(features.iloc[train], labels.iloc[train], sample_weight=weights.iloc[train])
        result = permutation_importance(
            model,
            features.iloc[test],
            labels.iloc[test],
            sample_weight=weights.iloc[test],
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=seed + fold,
        )
        rows.append(pd.Series(result.importances_mean, index=features.columns, name=fold))
    return pd.DataFrame(rows)


def importance_stability(by_fold: pd.DataFrame) -> pd.DataFrame:
    """Summarize per-fold importances: mean, spread, and the share of folds where it helped."""
    return pd.DataFrame(
        {
            "mean": by_fold.mean(),
            "std": by_fold.std(ddof=1),
            "positive_share": (by_fold > 0).mean(),
        }
    ).sort_values("mean", ascending=False)


def stable_features(by_fold: pd.DataFrame, min_positive_share: float = 0.8) -> list[str]:
    """Return features whose importance was positive in at least ``min_positive_share`` of folds."""
    summary = importance_stability(by_fold)
    return summary.index[summary["positive_share"] >= min_positive_share].tolist()
