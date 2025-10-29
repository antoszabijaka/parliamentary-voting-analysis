import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

def analyze_cluster_stats(df):
    """
    Analizuje i wyświetla szczegółowe statystyki klastrów.
    """
    stats = df.groupby(['cluster', 'parliamentary_group']).size().unstack(fill_value=0)
    percentages = stats.div(stats.sum(axis=1), axis=0) * 100
    
    print("\n=== Analiza grup parlamentarnych ===")
    group_stats = df.groupby('parliamentary_group').size().sort_values(ascending=False)
    total_deputies = len(df)
    
    for group, count in group_stats.items():
        percentage = (count / total_deputies) * 100
        clusters_with_group = stats[stats[group] > 0].shape[0]
        print(f"\n{group}:")
        print(f"- {count} posłów ({percentage:.1f}% wszystkich)")
        print(f"- Rozproszenie: występuje w {clusters_with_group} klastrach")
        
        main_cluster = stats[group].idxmax()
        main_cluster_count = stats.loc[main_cluster, group]
        main_cluster_percentage = (main_cluster_count / count) * 100
        print(f"- Największe skupisko: {main_cluster_count} posłów w klastrze {main_cluster} ({main_cluster_percentage:.1f}% grupy)")
    
    print("\n=== Analiza klastrów ===")
    
    cluster_sizes = df['cluster'].value_counts()
    significant_clusters = cluster_sizes[cluster_sizes >= 3]
    small_clusters_count = (cluster_sizes < 3).sum()
    
    if small_clusters_count > 0:
        print(f"\nPominięto {small_clusters_count} małych klastrów (< 3 posłów)")
    
    for cluster in significant_clusters.index:
        cluster_data = df[df['cluster'] == cluster]
        total_in_cluster = len(cluster_data)
        
        group_counts = cluster_data['parliamentary_group'].value_counts()
        
        print(f"\nKlaster {cluster} ({total_in_cluster} posłów, {(total_in_cluster/total_deputies)*100:.1f}% wszystkich):")
        print("-" * 40)
        
        significant_groups = group_counts[group_counts/total_in_cluster > 0.05]
        for group, count in significant_groups.items():
            percentage = (count / total_in_cluster) * 100
            print(f"{group}: {count} posłów ({percentage:.1f}%)")
        
        dominant_group = group_counts.index[0]
        dominant_percentage = (group_counts.iloc[0] / total_in_cluster) * 100
        
        if dominant_percentage > 80:
            print(f"→ Klaster zdominowany przez {dominant_group}")
        elif dominant_percentage > 50:
            print(f"→ Klaster z przewagą {dominant_group}")
        else:
            print("→ Klaster mieszany")
    
    print("\n=== Podsumowanie ===")
    print(f"Łącznie posłów: {total_deputies}")
    print(f"Liczba klastrów: {len(cluster_sizes)} ({len(significant_clusters)} znaczących)")
    
    if len(significant_clusters) > 0:
        avg_size = significant_clusters.mean()
        print(f"Średnia wielkość znaczącego klastra: {avg_size:.1f} posłów")
        
        dominated_clusters = 0
        for cluster in significant_clusters.index:
            cluster_data = df[df['cluster'] == cluster]
            top_group_percentage = (cluster_data['parliamentary_group'].value_counts().iloc[0] / len(cluster_data)) * 100
            if top_group_percentage > 80:
                dominated_clusters += 1
        
        print(f"Klastry zdominowane (>80% jedna grupa): {dominated_clusters} z {len(significant_clusters)}")
            
    return stats, percentages

def evaluate(X, labels):
    """
    Oblicza silhouette score dla klastrowania.
    """
    from sklearn.metrics import silhouette_score
    if len(np.unique(labels)) < 2:
        return None
    return silhouette_score(X, labels)