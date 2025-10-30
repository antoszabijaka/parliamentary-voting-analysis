#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Analiza wpływu na głosowanie parlamentarne.

Usage:
  python project.py input [--out OUTPUT] [--min-participation MIN_PARTICIPATION] [options...]

Arguments:
  input                    path to .npy or .csv file with voting vectors (row = deputy)
  -h, --help              show this help message
  --out OUTPUT            output file path [default: clusters.csv]
  --min-participation     minimum required participation ratio (0.0-1.0) [default: None]

Options:
  --method {kmeans,leiden}  clustering method [default: kmeans]
  --pca PCA               PCA dimensions (0 = no PCA) [default: 50]
  --scale                 apply standardization
  --seed SEED             random seed [default: 123]
  --absence {mean,zero,ignore}  
                          absence handling strategy [default: mean]

Visualization options:
  --viz-method {pca,umap,tsne}
                          2D projection method [default: pca]
  --viz-n-neighbors       UMAP n_neighbors [default: 15]
  --viz-min-dist         UMAP min_dist [default: 0.1] 
  --viz-perplexity       t-SNE perplexity [default: 30.0]

Embedding options:
  --embed-method {pca,autoencoder}
                          embedding method [default: pca]
  --embed-epochs         autoencoder epochs [default: 100]
  --embed-batch-size     autoencoder batch size [default: 32]

K-means options:
  --n_clusters           number of clusters [default: 8]
  --niter                k-means iterations [default: 50]

Leiden options:
  --resolution           Leiden resolution parameter [default: 1.0]
  --similarity {cosine,correlation}
                          similarity measure [default: cosine]
  --threshold           edge threshold for graph [default: 0.5]

Analysis options:
  --quarters             split voting chronologically into 4 quarters

Example:
  python project.py data.csv --method leiden --pca 50 --scale
"""

import argparse
import numpy as np
from sklearn.preprocessing import StandardScaler
from data_loading import load_vectors
from autoencoder import get_embeddings_autoencoder
from preprocessing import handle_absences, preprocess
from clustering import cluster_faiss, cluster_leiden
from visualization import visualize_projection
from analysis import calculate_silhouette
from analysis import analyze_clusters_stats
from analysis import analyze_groups_perspective_stats
from utils import save_results

def parse_arguments():
    parser = argparse.ArgumentParser(description="Clustering of deputies based on voting vectors.")

    # General parameters
    parser.add_argument("input", help="Path to .npy or .csv with voting vectors")
    parser.add_argument("--out", default="clusters.csv", help="Output CSV file")
    parser.add_argument("--min-participation", type=float, default=None, help="Minimum voting participation ratio (0.0-1.0)")
    parser.add_argument("--method", choices=['kmeans', 'leiden'], default='leiden', help="Clustering method")
    parser.add_argument("--scale", action="store_true", help="Apply standardization") 
    parser.add_argument("--seed", type=int, default=123, help="Random seed")
    parser.add_argument("--absence", choices=['mean', 'zero', 'ignore'], default='mean', help="Absence handling strategy")

    # Visualization
    parser.add_argument("--viz-method", choices=['pca', 'umap', 'tsne'], default='pca', help="2D projection method")
    parser.add_argument("--viz-n-neighbors", type=int, default=15, help="UMAP n_neighbors")
    parser.add_argument("--viz-min-dist", type=float, default=0.1, help="UMAP min_dist")
    parser.add_argument("--viz-perplexity", type=float, default=30.0, help="t-SNE perplexity")

    # Embedding
    parser.add_argument("--embed-size", type=int, default=16, help="Embedding size / PCA components")
    parser.add_argument("--embed-method", choices=['pca', 'autoencoder'], default='pca', help="Embedding method")
    parser.add_argument("--embed-epochs", type=int, default=100, help="Autoencoder epochs")
    parser.add_argument("--embed-batch-size", type=int, default=32, help="Autoencoder batch size")

    # Method-specific parameters
    parser.add_argument("--n_clusters", type=int, default=8, help="Number of clusters (kmeans)")
    parser.add_argument("--niter", type=int, default=50, help="K-means iterations")
    parser.add_argument("--resolution", type=float, default=1.0, help="Leiden resolution")
    parser.add_argument("--similarity", choices=['cosine', 'correlation'], default='cosine', help="Similarity measure (Leiden)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Graph edge threshold (Leiden)")

    # Analysis options
    parser.add_argument("--quarters", action="store_true", help="Split into 4 chronological quarters")
    return parser.parse_args()

def main():
    args = parse_arguments()
    print(f"Loading voting vectors from {args.input}...")

    # Wczytaj macierz głosowań oraz (deputowany, grupa)
    X, deputies_groups = load_vectors(args.input, min_participation=args.min_participation, start=2, stop=6000)
    print(f"Loaded data: {X.shape}")

    # Rozdziel nazwy i grupy do wizualizacji i statystyk
    names = [row[0] for row in deputies_groups]
    groups_map = {row[0]: row[1] for row in deputies_groups}

    X = handle_absences(X, strategy=args.absence)
    print(f"After handling absences: {X.shape}")

    # Embedding
    if args.embed_method == 'pca':
        Xp = preprocess(X, pca_components=(args.embed_size if args.embed_size > 0 else None), do_scale=args.scale)
        print(f"After preprocessing: {Xp.shape}")
    else:
        if args.scale:
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X)
        else:
            Xs = X.astype('float32')
        print(f"Training autoencoder (latent_dim={args.embed_size}, epochs={args.embed_epochs})")
        Xp = get_embeddings_autoencoder(
            Xs, latent_dim=args.embed_size, epochs=args.embed_epochs,
            batch_size=args.embed_batch_size, seed=args.seed, verbose=1
        )

    # Clustering
    if args.method == 'kmeans':
        print("Using method: k-means (faiss)")
        labels, _ = cluster_faiss(Xp, n_clusters=args.n_clusters, niter=args.niter, seed=args.seed)
    else:
        print("Using method: Leiden")
        labels, _ = cluster_leiden(Xp, resolution=args.resolution, similarity=args.similarity,
                                   threshold=args.threshold, seed=args.seed)
        print(f"Found {len(np.unique(labels))} clusters")
    
    # Evaluate
    score = calculate_silhouette(Xp, labels)
    if score is not None:
        print(f"Silhouette score: {score:.4f}")
    else:
        print("Cannot compute silhouette (less than 2 clusters)")

    # Save results (z pełnymi danymi do CSV + statystyki)
    save_results(labels, args.out, deputies_names=names, groups=groups_map)

    # Statystyki do konsoli
    print("\nCluster composition by parliamentary groups:")
    analyze_clusters_stats(labels=labels, names=names, groups=groups_map)

    print("\nGroup perspective (members per cluster):")
    analyze_groups_perspective_stats(labels=labels, names=names, groups=groups_map)


    # Visualize
    visualize_projection(
        Xp,
        labels,
        method=args.viz_method,
        n_neighbors=args.viz_n_neighbors,
        min_dist=args.viz_min_dist,
        perplexity=args.viz_perplexity,
        random_state=args.seed,
        title=f"Clustering Results (Silhouette: {score:.3f})" if score is not None else "Clustering Results",
        out_prefix='clusters_visualization',
        groups=groups_map,
        names=names
    )

if __name__ == "__main__":
    main()