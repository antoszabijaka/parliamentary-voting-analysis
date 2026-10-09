import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
import igraph as ig
import leidenalg
from utils import export_graph_to_gexf

def cluster_hierarchical(X, n_clusters=5, affinity='euclidean', linkage_method='ward'):
    """
    Hierarchiczne klastrowanie aglomeracyjne na danych latentnych.
    Zwraca etykiety klastrów i macierz połączeń do wykreślenia dendrogramu.
    """
    if X.ndim != 2:
        raise ValueError("Input data must be a 2D array for hierarchical clustering.")

    if linkage_method == 'ward' and affinity != 'euclidean':
        raise ValueError("Ward linkage requires euclidean affinity.")

    # Linkage can accept either raw observations or a condensed distance matrix.
    Z = linkage(X, method=linkage_method, metric=affinity)
    labels = fcluster(Z, t=n_clusters, criterion='maxclust') - 1
    return labels.astype(int), Z

def cluster_leiden(X, resolution=1.0, similarity='cosine', threshold=0.5, seed=None, export_gephi_path=None, names=None, groups=None):
    """
    Klastrowanie używając algorytmu Leiden.
    """
    if seed is not None:
        np.random.seed(seed)
    
    g = vectors_to_graph(X, threshold=threshold, similarity=similarity)
    
    partition = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        weights='weight',
        resolution_parameter=resolution,
        seed=seed
    )
    
    labels = np.array(partition.membership)
    modularity = float(g.modularity(partition.membership, weights='weight', resolution=resolution)) if g.ecount() > 0 else 0.0

    if export_gephi_path:
        export_graph_to_gexf(g, export_gephi_path, names=names, groups=groups, labels=labels)

    return labels, modularity

def vectors_to_graph(X, threshold=0.5, similarity='cosine'):
    """
    Konwertuje macierz wektorów głosowań na graf ważony.
    """
    if similarity == 'cosine':
        dist_matrix = pdist(X, metric='cosine')
        sim_matrix = 1 - squareform(dist_matrix)
    
    n_vertices = X.shape[0]
    g = ig.Graph()
    g.add_vertices(n_vertices)
    
    edges = []
    weights = []
    dist_matrix = np.zeros((n_vertices, n_vertices))
    for i in range(n_vertices):
        for j in range(i+1, n_vertices):
            if sim_matrix[i,j] > threshold:
                edges.append((i,j))
                weights.append(sim_matrix[i,j])
                dist_matrix[i,j] = 1 - sim_matrix[i,j]
                
    
    g.add_edges(edges)
    g.es['weight'] = weights
    
    return g