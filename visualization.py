import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # backend nie wymagający GUI
from sklearn.decomposition import PCA
import umap
from sklearn.manifold import TSNE

GROUP_NAMES = {
    'GVOX': 'G.P. VOX',
    'GP': 'G.P. Popular en el Congreso',
    'GS': 'G.P. Socialista',
    'GCUP-ECP-EC':'G.P. UP-ECP-EC',
    'GV (EAJ/PNV)': 'Vasco EAJ/PNV',
    'GCs': 'G.P. Ciudadanos',
    'GEH Bildu': 'G.P. EH Bildu',
    'GMx':'G.P. Mixto',
    'GPlu':'G.P. Plural',
    'GR':'G.P. Republicano'
}

def visualize_projection(X, labels, method='pca', n_neighbors=15, min_dist=0.1,
                         perplexity=30.0, random_state=None, title=None, out_prefix='clusters_visualization',
                         groups=None, names=None):
    """
    Projekcja 2D do wizualizacji klastrów.
    
    Parameters:
    -----------
    X : array-like
        Dane do wizualizacji
    labels : array-like
        Etykiety klastrów
    method : str
        Metoda projekcji ('pca', 'umap', 'tsne')
    groups : dict, optional
        Słownik mapujący nazwy posłów na ich grupy polityczne
    names : array-like, optional
        Lista nazw posłów (w tej samej kolejności co X)
    """
    # Mapowanie nazw grup na pełne polskie nazwy

    if title is None:
        title = f"Clustering Results ({method.upper()})"

    proj = get_projection(X, method, n_neighbors, min_dist, perplexity, random_state)

    plt.figure(figsize=(12, 8))
    
    if groups is not None and names is not None:
        # Kolorowanie według grup politycznych
        unique_groups = sorted(set(groups.values()))
        colors = plt.cm.tab20(np.linspace(0, 1, len(unique_groups)))
        color_dict = dict(zip(unique_groups, colors))
        
        # Mapa grup dla każdego punktu
        point_groups = [groups.get(name, "N/A") for name in names]
        
        # Rysuj punkty dla każdej grupy
        for group in unique_groups:
            mask = np.array(point_groups) == group
            plt.scatter(proj[mask, 0], proj[mask, 1], 
                       c=[color_dict[group]], 
                       label=GROUP_NAMES.get(group, group), alpha=0.7, s=50)
        
        # Dodaj numery klastrów jako adnotacje
        for label in np.unique(labels):
            mask = labels == label
            center = np.mean(proj[mask], axis=0)
            plt.annotate(f'C{label}', center, 
                        bbox=dict(facecolor='white', edgecolor='black', alpha=0.7),
                        ha='center', va='center')
    else:
        # Domyślne kolorowanie według klastrów
        unique_labels = np.unique(labels)
        colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
        for label, color in zip(unique_labels, colors):
            mask = labels == label
            plt.scatter(proj[mask, 0], proj[mask, 1], c=[color], 
                       label=f'Klaster {label}', alpha=0.7, s=50)

    plt.title(title)
    plt.xlabel('Dim 1')
    plt.ylabel('Dim 2')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    out_name = f"{out_prefix}_{method}.png"
    plt.savefig(out_name, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Zapisano wizualizację: {out_name}")

def visualize_quarters_projections(quarter_data, method='pca', n_neighbors=15, min_dist=0.1,
                              perplexity=30.0, random_state=None, out_prefix='clusters_visualization',
                              groups=None, names=None):
    """
    Wizualizuje projekcje dla wszystkich ćwiartek na jednym wykresie.
    """
    fig, axs = plt.subplots(2, 2, figsize=(24, 20))
    fig.suptitle(f'Porównanie klastrów w kolejnych ćwiartkach kadencji ({method.upper()})', fontsize=16)
    
    axs_flat = axs.flatten()
    
    if groups is not None and names is not None:
        # Przygotuj kolory dla grup politycznych
        unique_groups = sorted(set(groups.values()))
        colors_dict = dict(zip(unique_groups, plt.cm.tab20(np.linspace(0, 1, len(unique_groups)))))
        point_groups = [groups.get(name, "N/A") for name in names]
    
    for idx, (X, labels, score) in enumerate(quarter_data):
        ax = axs_flat[idx]
        proj = get_projection(X, method, n_neighbors, min_dist, perplexity, random_state)
        
        if groups is not None and names is not None:
            # Rysuj punkty według grup politycznych
            for group in unique_groups:
                mask = np.array(point_groups) == group
                ax.scatter(proj[mask, 0], proj[mask, 1], 
                          c=[colors_dict[group]], 
                          label=GROUP_NAMES.get(group, group), alpha=0.7, s=50)
            
            # Dodaj numery klastrów jako adnotacje
            for label in np.unique(labels):
                mask = labels == label
                center = np.mean(proj[mask], axis=0)
                ax.annotate(f'C{label}', center, 
                           bbox=dict(facecolor='white', edgecolor='black', alpha=0.7),
                           ha='center', va='center')
        else:
            # Domyślne kolorowanie według klastrów
            unique_labels = np.unique(labels)
            colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
        
        for label, color in zip(unique_labels, colors):
            mask = labels == label
            ax.scatter(proj[mask, 0], proj[mask, 1], c=[color], 
                      label=f'Klaster {label}', alpha=0.7, s=50)
            
        ax.set_title(f'Ćwiartka {idx+1}\nSilhouette: {score:.3f}')
        ax.set_xlabel('Dim 1')
        ax.set_ylabel('Dim 2')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.savefig(f'{out_prefix}_all_quarters_{method}.png', bbox_inches='tight', dpi=300)
    plt.close()

def get_projection(X, method='pca', n_neighbors=15, min_dist=0.1, perplexity=30.0, random_state=None):
    """
    Generuje projekcję 2D używając wybranej metody.
    """
    if method == 'pca':
        return PCA(n_components=2).fit_transform(X)
    elif method == 'umap':
        try:
            reducer = umap.UMAP(
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                n_components=2,
                metric='cosine',
                random_state=random_state
            )
            return reducer.fit_transform(X)
        except Exception as e:
            print(f"UMAP error: {e} — falling back to PCA")
            return PCA(n_components=2).fit_transform(X)
    elif method == 'tsne':
        try:
            tsne = TSNE(
                n_components=2,
                perplexity=max(5.0, min(50.0, perplexity)),
                random_state=random_state
            )
            return tsne.fit_transform(X)
        except Exception as e:
            print(f"t-SNE error: {e} — falling back to PCA")
            return PCA(n_components=2).fit_transform(X)
    else:
        raise ValueError("Nieznana metoda projekcji")