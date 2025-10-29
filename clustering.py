import numpy as np
import faiss
from scipy.spatial.distance import pdist, squareform
import igraph as ig
import leidenalg

def cluster_faiss(X, n_clusters=10, niter=50, nredo=1, seed=123):
    """
    K-means przy użyciu faiss.
    """
    d = X.shape[1]
    kmeans = faiss.Kmeans(d, n_clusters, niter=niter, nredo=nredo, seed=seed, verbose=False)
    kmeans.train(X)
    D, I = kmeans.index.search(X, 1)
    labels = I.ravel().astype(int)
    centroids = kmeans.centroids
    return labels, centroids

def cluster_leiden(X, resolution=1.0, similarity='cosine', threshold=0.5, seed=None):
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
    
    return labels, None

def vectors_to_graph(X, threshold=0.5, similarity='cosine'):
    """
    Konwertuje macierz wektorów głosowań na graf ważony.
    """
    if similarity == 'cosine':
        dist_matrix = pdist(X, metric='cosine')
        sim_matrix = 1 - squareform(dist_matrix)
    else:  # correlation
        dist_matrix = pdist(X, metric='correlation')
        sim_matrix = 1 - squareform(dist_matrix)
    
    n_vertices = X.shape[0]
    g = ig.Graph()
    g.add_vertices(n_vertices)
    
    edges = []
    weights = []
    for i in range(n_vertices):
        for j in range(i+1, n_vertices):
            if sim_matrix[i,j] > threshold:
                edges.append((i,j))
                weights.append(sim_matrix[i,j])
    
    g.add_edges(edges)
    g.es['weight'] = weights
    
    return g