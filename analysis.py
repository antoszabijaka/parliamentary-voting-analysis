import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
import collections
from typing import Dict, List, Iterable

def calculate_silhouette(X, labels):
    if len(np.unique(labels)) < 2:
        return None
    return silhouette_score(X, labels)

def analyze_clusters_stats(labels: Iterable[int], names: List[str], groups: Dict[str, str]) -> None:
    """
    Wypisuje statystyki składu klastrów po grupach (z perspektywy klastra).
    """
    cluster_group_counts = collections.defaultdict(lambda: collections.Counter())
    cluster_sizes = collections.Counter()

    for lab, name in zip(labels, names):
        grp = groups.get(name, "N/A")
        cluster_group_counts[lab][grp] += 1
        cluster_sizes[lab] += 1

    for lab in sorted(cluster_group_counts.keys()):
        size = cluster_sizes[lab]
        print(f"\nCluster {lab} (n={size})")
        for grp, cnt in cluster_group_counts[lab].most_common():
            pct = 100.0 * cnt / size if size else 0.0
            print(f"  - {grp}: {cnt} ({pct:.1f}%)")

def analyze_groups_perspective_stats(labels: Iterable[int], names: List[str], groups: Dict[str, str]) -> None:
    """
    Wypisuje statystyki z perspektywy grupy: dla każdej grupy rozkład liczby członków po klastrach.
    """
    group_cluster_counts = collections.defaultdict(lambda: collections.Counter())
    group_sizes = collections.Counter()

    for lab, name in zip(labels, names):
        grp = groups.get(name, "N/A")
        group_cluster_counts[grp][lab] += 1
        group_sizes[grp] += 1

    print("\nGroup perspective: cluster distribution within each parliamentary group")
    for grp in sorted(group_cluster_counts.keys()):
        size = group_sizes[grp]
        print(f"\nGroup {grp} (n={size})")
        for lab, cnt in group_cluster_counts[grp].most_common():
            pct = 100.0 * cnt / size if size else 0.0
            print(f"  - Cluster {lab}: {cnt} ({pct:.1f}%)")
