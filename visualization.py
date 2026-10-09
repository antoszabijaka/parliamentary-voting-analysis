import os
import collections
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Iterable
matplotlib.use("Agg")


# Visualizations are saved into a plots directory. The function will use
# kwargs['plots_dir'] if provided, otherwise it will place plots into the
# same directory as `out_path` (or fall back to 'experiment_plots').

def generate_and_save_visualizations(
    X: np.ndarray, 
    labels: Iterable[int], 
    names: List[str], 
    groups: Dict[str, str], 
    method: str, 
    out_path: str,
    random_state: int = 42,
    **kwargs
):

    print(f"\n--- Generowanie wizualizacji 2D ({method.upper()}) ---")
    
    # --- Krok 1: Projekcja do 2D ---
    if method == 'pca':
        # Skalowanie przed PCA to standard
        X_scaled = StandardScaler().fit_transform(X)
        proj = PCA(n_components=2, random_state=random_state)
        X_proj = proj.fit_transform(X_scaled)
        print(f"PCA - Wyjaśniona wariancja: {proj.explained_variance_ratio_.sum():.2f}")
    elif method == 'tsne':
        tsne = TSNE(n_components=2, 
                    perplexity=kwargs.get('viz_perplexity', 30.0), # Użycie parametru z programu
                    n_jobs=-1, 
                    random_state=random_state,
                    init='pca', # Inicjalizacja PCA jest często lepsza niż losowa
                    learning_rate='auto')
        X_proj = tsne.fit_transform(X)
    elif method == 'umap':
        try:
            # UMAP jest często szybszy i lepiej zachowuje globalną strukturę
            from umap import UMAP
            proj = UMAP(n_components=2, 
                        n_neighbors=kwargs.get('viz_n_neighbors', 15), 
                        min_dist=kwargs.get('viz_min_dist', 0.1),
                        random_state=random_state)
            X_proj = proj.fit_transform(X)
        except ImportError:
            print("Biblioteka UMAP (umap-learn) nie jest zainstalowana. Użyj t-SNE lub PCA.")
            return
    else:
        print(f"Nieznana metoda projekcji: {method}. Dostępne: pca, tsne, umap.")
        return
        
    # --- Krok 2: Przygotowanie danych do rysowania ---
    df = pd.DataFrame(X_proj, columns=['Dim 1', 'Dim 2'])
    df['Cluster'] = np.array(labels).astype(str)
    df['Group'] = [groups.get(name, "N/A") for name in names]
    
    unique_clusters = sorted(df['Cluster'].unique())
    unique_groups = sorted(df['Group'].unique())

    # --- Krok 3: Rysowanie klastrów ---
    plt.figure(figsize=(12, 10))
    # Użycie palety, która obsłuży większą liczbę klastrów
    cmap_clusters = plt.cm.get_cmap('tab20', len(unique_clusters))
    
    for i, cluster_label in enumerate(unique_clusters):
        subset = df[df['Cluster'] == cluster_label]
        color = cmap_clusters(i % cmap_clusters.N)
        plt.scatter(
            subset['Dim 1'], 
            subset['Dim 2'], 
            label=f'Klaster {cluster_label} (n={len(subset)})', 
            s=25, 
            alpha=0.7,
            color=color
        )

    plt.title(f'Projekcja {method.upper()} - Kolor: Klastry Leiden')
    plt.xlabel('Wymiar 1')
    plt.ylabel('Wymiar 2')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', markerscale=2, title='Klastry')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    
    plots_dir = kwargs.get('plots_dir') or os.path.dirname(out_path) or 'experiment_plots'
    if plots_dir == '':
        plots_dir = 'experiment_plots'
    os.makedirs(plots_dir, exist_ok=True)

    cluster_out = os.path.join(plots_dir, f"{kwargs.get('resolution', 1.3)}_viz_{method}_clusters.png")
    plt.savefig(cluster_out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"- Zapisano wizualizację klastrów: {cluster_out}")

    plt.figure(figsize=(12, 10))
    cmap_groups = plt.cm.get_cmap('Dark2', len(unique_groups))
    
    for i, group_name in enumerate(unique_groups):
        subset = df[df['Group'] == group_name]
        color = cmap_groups(i % cmap_groups.N)
        plt.scatter(
            subset['Dim 1'], 
            subset['Dim 2'], 
            label=f'{group_name} (n={len(subset)})', 
            s=25, 
            alpha=0.7,
            color=color
        )

    plt.title(f'Projekcja {method.upper()} - Kolor: Grupy Parlamentarne')
    plt.xlabel('Wymiar 1')
    plt.ylabel('Wymiar 2')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', markerscale=2, title='Grupy')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout(rect=[0, 0, 0.85, 1])

    group_out = os.path.join(plots_dir, f"{kwargs.get('resolution', 1.3)}_viz_{method}_groups.png")
    plt.savefig(group_out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"- Zapisano wizualizację grup: {group_out}")


def export_dendrogram_text(linkage_matrix, labels=None, out_path=None, groups=None, parties=None):
    """Export a hierarchical clustering dendrogram as a readable ASCII tree."""
    from scipy.cluster.hierarchy import to_tree

    if linkage_matrix.ndim != 2 or linkage_matrix.shape[1] != 4:
        raise ValueError("linkage_matrix must be a 2D array with 4 columns")

    n_leaves = linkage_matrix.shape[0] + 1
    if labels is None:
        labels = [str(i) for i in range(n_leaves)]
    if len(labels) != n_leaves:
        labels = [str(i) for i in range(n_leaves)]

    if parties is None:
        parties = groups or {}

    root = to_tree(linkage_matrix)

    def _walk(node, prefix="", is_last=True):
        if node.count == 1:
            raw_label = labels[node.id] if node.id < len(labels) else f"leaf_{node.id}"
            if node.id < len(labels):
                party = parties.get(raw_label, None)
                if party not in (None, "", "N/A"):
                    leaf_label = f"{raw_label} ({party})"
                else:
                    leaf_label = raw_label
            else:
                leaf_label = raw_label
            return [f"{prefix}{'└── ' if is_last else '├── '}{leaf_label}"]

        branch = f"{prefix}{'└── ' if is_last else '├── '}merge (distance={node.dist:.4f}, size={node.count})"
        lines = [branch]
        child_prefix = prefix + ("    " if is_last else "│   ")
        lines.extend(_walk(node.left, child_prefix, False))
        lines.extend(_walk(node.right, child_prefix, True))
        return lines

    text = "\n".join(_walk(root, "", True))

    if out_path:
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")

    return text


def export_leiden_resolution_text(labels_by_resolution, names=None, groups=None,
                                  parties=None, out_path=None, modularities=None):
    """Export a textual summary of Leiden clustering for multiple resolutions."""
    if not labels_by_resolution:
        raise ValueError("labels_by_resolution must not be empty")

    if names is None:
        names = [str(i) for i in range(len(next(iter(labels_by_resolution.values()))))]

    if modularities is None:
        modularities = {}

    lines = []
    for resolution, labels in sorted(labels_by_resolution.items(), key=lambda item: item[0]):
        unique_labels = sorted(set(labels))
        mod_value = modularities.get(resolution, None)
        mod_text = f" | modularity={mod_value:.4f}" if mod_value is not None else ""
        lines.append(f"resolution={resolution}{mod_text}")
        lines.append("-" * 20)
        for idx, label in enumerate(unique_labels):
            members = [name for name, member_label in zip(names, labels) if member_label == label]
            lines.append(f"cluster {idx}: {len(members)} members")
            if groups is not None:
                group_counts = collections.Counter(groups.get(member, "N/A") for member in members)
                lines.append("  groups: " + ", ".join(
                    f"{name}={count}" for name, count in group_counts.most_common()
                ))
            if parties is not None:
                party_counts = collections.Counter(parties.get(member, "N/A") for member in members)
                lines.append("  parties: " + ", ".join(
                    f"{name}={count}" for name, count in party_counts.most_common()
                ))
        lines.append("")

    text = "\n".join(lines).strip()

    if out_path:
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")

    print("\nLeiden resolution summary:")
    print(text)
    return text


def generate_and_save_dendrogram(
    linkage_matrix,
    out_path,
    plots_dir='experiment_plots',
    method='hierarchical',
    linkage_method='ward',
    affinity='euclidean',
    labels=None,
    groups=None,
    parties=None
):
    """Generate and save a dendrogram plot from a linkage matrix."""
    import scipy.cluster.hierarchy as sch

    plots_dir = plots_dir or os.path.dirname(out_path) or 'experiment_plots'
    if plots_dir == '':
        plots_dir = 'experiment_plots'
    os.makedirs(plots_dir, exist_ok=True)

    plt.figure(figsize=(14, 8))
    sch.dendrogram(linkage_matrix, color_threshold=None, no_labels=True)
    plt.title(f'Dendrogram - {method.capitalize()} ({linkage_method}, {affinity})')
    plt.xlabel('Obserwacje')
    plt.ylabel('Odległość')
    plt.tight_layout()

    output_stem = os.path.splitext(os.path.basename(out_path))[0]
    dendro_prefix = f"{output_stem}_{method}_{linkage_method}_{affinity}_dendrogram"
    dendro_out = os.path.join(plots_dir, f"{dendro_prefix}.png")
    plt.savefig(dendro_out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"- Zapisano dendrogram: {dendro_out}")

    txt_out = os.path.join(plots_dir, f"{dendro_prefix}.txt")
    export_dendrogram_text(
        linkage_matrix,
        labels=labels,
        out_path=txt_out,
        groups=groups,
        parties=parties,
    )
    print(f"- Zapisano tekstowy dendrogram: {txt_out}")
