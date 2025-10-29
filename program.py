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
from data_loading import (load_vectors, load_parliamentary_groups)
from autoencoder import get_embeddings_autoencoder
from preprocessing import (handle_absences, preprocess)
from clustering import (cluster_faiss, cluster_leiden)
from visualization import visualize_projection
from analysis import evaluate
from utils import save_results


def parse_arguments():
    parser = argparse.ArgumentParser(description="Clustering of deputies based on voting vectors.")
    parser.add_argument("input", help="Path to .npy or .csv with voting vectors")
    parser.add_argument("--out", default="clusters.csv", help="Output CSV file")
    parser.add_argument("--min-participation", type=float, default=None,
                      help="Minimum voting participation ratio (0.0-1.0)")

    # General parameters
    parser.add_argument("--method", choices=['kmeans', 'leiden'], default='kmeans',
                      help="Clustering method")
    parser.add_argument("--embed-size", type=int, default=50, help="Embedding size / PCA components")
    parser.add_argument("--scale", action="store_true", help="Apply standardization") 
    parser.add_argument("--seed", type=int, default=123, help="Random seed")
    parser.add_argument("--absence", choices=['mean', 'zero', 'ignore'], default='mean',
                      help="Absence handling strategy")

    # Visualization
    parser.add_argument("--viz-method", choices=['pca', 'umap', 'tsne'], default='pca',
                      help="2D projection method")
    parser.add_argument("--viz-n-neighbors", type=int, default=15, help="UMAP n_neighbors")
    parser.add_argument("--viz-min-dist", type=float, default=0.1, help="UMAP min_dist")
    parser.add_argument("--viz-perplexity", type=float, default=30.0, help="t-SNE perplexity")

    # Embedding
    parser.add_argument("--embed-method", choices=['pca', 'autoencoder'], default='pca',
                      help="Embedding method")
    parser.add_argument("--embed-epochs", type=int, default=100, help="Autoencoder epochs")
    parser.add_argument("--embed-batch-size", type=int, default=32, help="Autoencoder batch size")

    # Method-specific parameters
    parser.add_argument("--n_clusters", type=int, default=8, help="Number of clusters (kmeans)")
    parser.add_argument("--niter", type=int, default=50, help="K-means iterations")
    parser.add_argument("--resolution", type=float, default=1.0, help="Leiden resolution")
    parser.add_argument("--similarity", choices=['cosine', 'correlation'], default='cosine',
                      help="Similarity measure (Leiden)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Graph edge threshold (Leiden)")

    # Analysis options
    parser.add_argument("--quarters", action="store_true", help="Split into 4 chronological quarters")
    return parser.parse_args()

def main():
    args = parse_arguments()
    print(f"Loading voting vectors from {args.input}...")

    X, deputies_gruops = load_vectors(args.input, min_participation=args.min_participation, start=2, stop=1500)
    print(f"Loaded data: {X.shape}")

    X = handle_absences(X, strategy=args.absence)
    print(f"After handling absences: {X.shape}")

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

        Xp = get_embeddings_autoencoder(Xs, latent_dim=args.embed_size, epochs=args.embed_epochs,
                                          batch_size=args.embed_batch_size, seed=args.seed, verbose=1)

    # Clustering

    if args.method == 'kmeans':
        print("Using method: k-means (faiss)")
        labels, _ = cluster_faiss(Xp, n_clusters=args.n_clusters, niter=args.niter, seed=args.seed)
    elif args.method == 'leiden':
        print("Using method: Leiden")
        labels, _ = cluster_leiden(Xp, resolution=args.resolution, similarity=args.similarity,
                              threshold=args.threshold, seed=args.seed)
        print(f"Found {len(np.unique(labels))} clusters")
    
    # Evaluate
    score = evaluate(Xp, labels)
    if score is not None:
        print(f"Silhouette score: {score:.4f}")
    else:
        print("Cannot compute silhouette (less than 2 clusters)")

    # Save results
    groups = load_parliamentary_groups()
    save_results(labels, args.out, deputies_names=globals().get('deputies_names'), groups=groups)

    # Visualize
    groups = load_parliamentary_groups()
    visualize_projection(
        Xp,
        labels,
        method=args.viz_method,
        n_neighbors=args.viz_n_neighbors,
        min_dist=args.viz_min_dist,
        perplexity=args.viz_perplexity,
        random_state=args.seed,
        title=f"Clustering Results (Silhouette: {score:.3f})",
        groups=groups,
        names=globals().get('deputies_names')
    )
if __name__ == "__main__":
    main()