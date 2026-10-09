import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
import collections
from typing import Dict, List, Iterable

def calculate_silhouette(X, labels):
    if len(np.unique(labels)) < 2:
        return None
    return silhouette_score(X, labels, metric='cosine')


def calculate_adjusted_rand_index(labels, names, groups) -> float:
    """Calculate ARI between cluster labels and parliamentary groups."""
    labels = list(labels)
    names = list(names)
    if len(labels) != len(names):
        raise ValueError("labels and names must have the same length")
    true_groups = [groups.get(name, "N/A") for name in names]
    from sklearn.metrics import adjusted_rand_score

    return float(adjusted_rand_score(true_groups, labels))


def _vote_category(value):
    if pd.isna(value):
        return 2
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"sí", "si", "yes", "tak", "1", "1.0"}:
            return 0
        if normalized in {"no", "nie", "-1", "-1.0"}:
            return 1
        return 2
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return 2
    if numeric_value > 0:
        return 0
    if numeric_value < 0:
        return 1
    return 2


def calculate_agreement_index(votes, names, groups):
    """Calculate the Hix agreement index for each group and its mean.

    The per-vote index is ``(max(y, n, a) - (total - max(y, n, a)) / 2) / total``.
    Missing and abstention votes are treated as the third category ``a``.
    """
    votes = np.asarray(votes, dtype=object)
    names = list(names)
    if votes.ndim != 2:
        raise ValueError("votes must be a two-dimensional array")
    if votes.shape[0] != len(names):
        raise ValueError("votes and names must have the same number of rows")

    group_indices = collections.defaultdict(list)
    for index, name in enumerate(names):
        group_indices[groups.get(name, "N/A")].append(index)

    by_group = {}
    for group, indices in group_indices.items():
        vote_scores = []
        for column in votes[indices].T:
            counts = np.bincount([_vote_category(value) for value in column], minlength=3)
            total = int(counts.sum())
            majority = int(counts.max())
            vote_scores.append((majority - (total - majority) / 2) / total)
        by_group[group] = float(np.mean(vote_scores)) if vote_scores else None

    valid_scores = [score for score in by_group.values() if score is not None]
    return {
        "by_group": by_group,
        "mean": float(np.mean(valid_scores)) if valid_scores else None,
    }


def calculate_rae_index(
    labels: Iterable[int], names: List[str], groups: Dict[str, str]
) -> Dict[str, float]:
    """Calculate Rae's fractionalization index for each parliamentary group.

    For a group ``g``, the index is ``F_g = 1 - sum(p_k ** 2)``, where
    ``p_k`` is the share of that group's members assigned to cluster ``k``.
    """
    labels = list(labels)
    names = list(names)
    if len(labels) != len(names):
        raise ValueError("labels and names must have the same length")

    group_cluster_counts = collections.defaultdict(collections.Counter)
    group_sizes = collections.Counter()
    for label, name in zip(labels, names):
        group = groups.get(name, "N/A")
        group_cluster_counts[group][label] += 1
        group_sizes[group] += 1

    return {
        group: float(
            1.0
            - sum((count / group_sizes[group]) ** 2 for count in counts.values())
        )
        for group, counts in group_cluster_counts.items()
        if group_sizes[group] > 0
    }

def analyze_clusters_stats(labels: Iterable[int], names: List[str], groups: Dict[str, str], top_n=None) -> None:
    cluster_group_counts = collections.defaultdict(lambda: collections.Counter())
    cluster_sizes = collections.Counter()

    for lab, name in zip(labels, names):
        grp = groups.get(name, "N/A")
        cluster_group_counts[lab][grp] += 1
        cluster_sizes[lab] += 1

    for lab in sorted(cluster_group_counts.keys()):
        size = cluster_sizes[lab]
        print(f"\nCluster {lab} (n={size})")
        top_groups = cluster_group_counts[lab].most_common(top_n)
        for grp, cnt in top_groups:
            pct = 100.0 * cnt / size if size else 0.0
            print(f"  - {grp}: {cnt} ({pct:.1f}%)")
        omitted = len(cluster_group_counts[lab]) - len(top_groups)
        if omitted > 0:
            print(f"  - pozostałe etykiety: {omitted}")

def analyze_groups_perspective_stats(labels: Iterable[int], names: List[str], groups: Dict[str, str], top_n=3) -> None:
    group_cluster_counts = collections.defaultdict(lambda: collections.Counter())
    group_sizes = collections.Counter()

    for lab, name in zip(labels, names):
        grp = groups.get(name, "N/A")
        group_cluster_counts[grp][lab] += 1
        group_sizes[grp] += 1

    print("\nRozkład klastrów w grupach/partiach:")
    groups_by_size = sorted(group_cluster_counts, key=lambda group: (-group_sizes[group], str(group)))
    for grp in groups_by_size:
        size = group_sizes[grp]
        distribution = group_cluster_counts[grp].most_common(top_n)
        dominant_cluster, dominant_count = distribution[0]
        dominant_pct = 100.0 * dominant_count / size if size else 0.0
        details = ", ".join(f"{lab}: {100.0 * cnt / size:.1f}%" for lab, cnt in distribution)
        print(f"  - {grp} (n={size}): dom. klaster {dominant_cluster} ({dominant_pct:.1f}%), {details}")
