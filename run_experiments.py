import subprocess
from types import SimpleNamespace
import program
import pandas as pd
import numpy as np
from itertools import product
import json
from datetime import datetime
from sklearn.metrics import (
    silhouette_score, 
    calinski_harabasz_score, 
    davies_bouldin_score,
    adjusted_rand_score,
    adjusted_mutual_info_score,
    v_measure_score
)
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

import configparser

# Konfiguracja eksperymentów - łatwa do modyfikacji
CONFIG = {
    'parameter_space': {
        'embed_method': ['pca', 'autoencoder'],
        'pca': [30, 50, 100],
        'scale': [True],
        'method': ['hierarchical', 'leiden'],
        'n_clusters': [5, 8, 12, 15],
        'resolution': [0.5, 1.0, 1.5, 2.0],
        'absence': ['mean', 'ignore'],
        'embed_epochs': [150],  # dla autoencodera
        'embed_batch_size': [32]  # dla autoencodera
    },
    'metrics': {
        'silhouette': {'higher_better': True},
        'calinski_harabasz': {'higher_better': True},
        'davies_bouldin': {'higher_better': False},
        'v_measure': {'higher_better': True},
        'adjusted_rand': {'higher_better': True},
        'adjusted_mutual_info': {'higher_better': True},
        'cluster_size_std': {'higher_better': False},  # mniejsza wariancja = lepiej
        'dominated_clusters_percentage': {'higher_better': None}  # zależy od celu
    },
    'output_dir': 'experiment_results',
    'plots_dir': 'experiment_plots'
}

from analysis_utils import (
    generate_latex_tables,
    generate_plots,
    analyze_statistical_significance,
    save_summary_report
)

def calculate_metrics(X, labels, groups=None):
    """
    Oblicza wszystkie metryki dla danego klastrowania.
    """
    metrics = {}
    
    # Podstawowe metryki klastrowania.
    # Silhouette w tym projekcie jest liczony w przestrzeni embeddingów,
    # więc należy używać tej samej metryki cosinusowej co w main pipeline.
    metrics['silhouette'] = silhouette_score(X, labels, metric='cosine')
    metrics['calinski_harabasz'] = calinski_harabasz_score(X, labels)
    metrics['davies_bouldin'] = davies_bouldin_score(X, labels)
    
    # Metryki względem grup parlamentarnych (jeśli dostępne)
    if groups is not None:
        metrics['adjusted_rand'] = adjusted_rand_score(groups, labels)
        metrics['adjusted_mutual_info'] = adjusted_mutual_info_score(groups, labels)
        metrics['v_measure'] = v_measure_score(groups, labels)
    
    # Metryki struktury klastrów
    cluster_sizes = pd.Series(labels).value_counts()
    metrics['cluster_size_std'] = cluster_sizes.std()  # mniejsza = bardziej równomierne
    
    return metrics

def run_experiment(params):
    """
    Uruchamia pojedynczy eksperyment z danymi parametrami.
    Zwraca wyniki jako słownik.
    """
    # Ustaw unikalną nazwę dla plików wyjściowych (z użyciem CONFIG['output_dir'])
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_output_dir = CONFIG.get('output_dir', 'results')
    os.makedirs(base_output_dir, exist_ok=True)
    experiment_dir = os.path.join(base_output_dir, f"experiment_{timestamp}")
    os.makedirs(experiment_dir, exist_ok=True)

    # Zbuduj obiekt argumentów i uruchom pipeline bez subprocessu
    args = SimpleNamespace()
    args.input = CONFIG.get('input', 'data/votes_parties.csv')
    args.statistics_level = params.get('statistics_level', CONFIG.get('statistics_level', 'both'))
    # Zapisywać wyniki klastrów w katalogu eksperymentu
    args.out = os.path.join(experiment_dir, "clusters.csv")
    args.min_participation = params.get('min_participation', None)
    args.method = params.get('method', 'leiden')
    args.scale = params.get('scale', False)
    args.seed = params.get('seed', 123)
    args.absence = params.get('absence', 'mean')
    args.viz_method = params.get('viz_method', 'pca')
    args.viz_n_neighbors = params.get('viz_n_neighbors', 15)
    args.viz_min_dist = params.get('viz_min_dist', 0.1)
    args.viz_perplexity = params.get('viz_perplexity', 30.0)
    args.embed_size = params.get('pca', params.get('embed_size', 16))
    args.embed_method = params.get('embed_method', 'pca')
    args.embed_epochs = params.get('embed_epochs', 100)
    args.embed_batch_size = params.get('embed_batch_size', 32)
    args.n_clusters = params.get('n_clusters', 8)
    args.resolution = params.get('resolution', 1.0)
    args.linkage = params.get('linkage', 'ward')
    args.distance_metric = params.get('distance_metric', 'euclidean')
    args.plot_dendrogram = params.get('plot_dendrogram', True)
    args.similarity = params.get('similarity', 'cosine')
    args.threshold = params.get('threshold', 0.5)

    print(f"\nRunning experiment with params: {params}")
    metrics = program.run_pipeline(args)

    # Zbierz wyniki
    results = params.copy()
    results['timestamp'] = timestamp
    results['silhouette_score'] = metrics.get('silhouette')
    
    # Załaduj dane klastrów do dodatkowych metryk
    try:
        clusters_path = os.path.join(experiment_dir, "clusters.csv")
        stats_path = os.path.join(experiment_dir, "clusters_stats.csv")
        clusters_df = pd.read_csv(clusters_path)
        stats_df = pd.read_csv(stats_path)

        # Liczba klastrów (z pominięciem małych, <3 posłów)
        significant_clusters = clusters_df['cluster'].value_counts()
        significant_clusters = significant_clusters[significant_clusters >= 3]
        results['n_significant_clusters'] = len(significant_clusters)

        # Średnia wielkość klastra
        results['avg_cluster_size'] = significant_clusters.mean()

        # Procent posłów w klastrach zdominowanych (>80% jedna grupa)
        if 'parliamentary_group' in clusters_df.columns:
            dominated_size = 0
            total_size = len(clusters_df)
            for cluster in significant_clusters.index:
                cluster_data = clusters_df[clusters_df['cluster'] == cluster]
                top_group_percentage = (cluster_data['parliamentary_group'].value_counts().iloc[0] / len(cluster_data)) * 100
                if top_group_percentage > 80:
                    dominated_size += len(cluster_data)
            results['dominated_clusters_percentage'] = (dominated_size / total_size) * 100

        # Zapisz pełne statystyki
        stats_df.to_csv(os.path.join(experiment_dir, "experiment_detailed_stats.csv"))

    except Exception as e:
        print(f"Błąd przy analizie wyników: {e}")
    
    # Zapisz krótkie podsumowanie eksperymentu (metryki i parametry)
    with open(os.path.join(experiment_dir, "experiment_log.json"), 'w', encoding='utf-8') as f:
        f.write(json.dumps(results, indent=2, default=str))
    
    return results

def run_experiments():
    """
    Przeprowadza serię eksperymentów z różnymi parametrami.
    """
    # Zdefiniuj przestrzeń parametrów
    param_space = {
        # Metody reprezentacji
        'embed_method': ['pca', 'autoencoder'],
        'pca': [30, 50, 100],  # wymiary ukryte
        'scale': [True],
        
        # Metody klastrowania
        'method': ['hierarchical', 'leiden'],
        
        # Parametry specyficzne dla metod
        'n_clusters': [5, 8, 12],  # dla hierarchical
        'resolution': [0.5, 1.0, 1.5],  # dla leiden
        
        # Obsługa braków
        'absence': ['mean', 'ignore']
    }
    
    # Lista wszystkich eksperymentów
    experiments = []
    
    # Dla PCA
    pca_params = [
        dict(zip(param_space.keys(), values))
        for values in product(
            ['pca'],  # embed_method
            param_space['pca'],  # pca
            [True],  # scale
            param_space['method'],  # method
            param_space['n_clusters'],  # n_clusters
            param_space['resolution'],  # resolution
            param_space['absence']  # absence
        )
    ]
    
    # Dla autoencodera
    ae_params = [
        dict(zip(param_space.keys(), values))
        for values in product(
            ['autoencoder'],  # embed_method
            param_space['pca'],  # pca (latent_dim)
            [True],  # scale
            param_space['method'],  # method
            param_space['n_clusters'],  # n_clusters
            param_space['resolution'],  # resolution
            param_space['absence']  # absence
        )
    ]
    
    all_params = pca_params + ae_params
    
    # Uruchom eksperymenty
    results = []
    for params in all_params:
        # Usuń niepotrzebne parametry
        if params['method'] == 'hierarchical':
            params['resolution'] = None
        else:  # leiden
            params['n_clusters'] = None
            
        # Uruchom eksperyment
        result = run_experiment(params)
        results.append(result)
        
        # Zapisz bieżące wyniki
        df = pd.DataFrame(results)
        df.to_csv('experiment_results.csv', index=False)
        
        # Pokaż najlepsze wyniki
        print("\nNajlepsze wyniki według Silhouette score:")
        best_results = df.nlargest(5, 'silhouette_score')
        print(best_results[['embed_method', 'pca', 'method', 'n_clusters', 'resolution', 'silhouette_score', 'n_significant_clusters']])

if __name__ == "__main__":
    # If an experiments.ini exists, use it to override CONFIG.parameter_space
    if os.path.exists('experiments.ini'):
        cfg = configparser.ConfigParser()
        cfg.read('experiments.ini')
        if 'parameter_space' in cfg:
            for k, v in cfg['parameter_space'].items():
                # split comma-separated lists
                values = [s.strip() for s in v.split(',') if s.strip()]
                parsed = []
                for item in values:
                    if item.lower() in ('true', 'false'):
                        parsed.append(item.lower() == 'true')
                        continue
                    try:
                        parsed.append(int(item))
                        continue
                    except ValueError:
                        pass
                    try:
                        parsed.append(float(item))
                        continue
                    except ValueError:
                        pass
                    parsed.append(item)
                CONFIG['parameter_space'][k] = parsed

    # Utwórz katalogi na wyniki
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    os.makedirs(CONFIG['plots_dir'], exist_ok=True)

    # Uruchom eksperymenty
    results_df = run_experiments()
    
    # Przeprowadź analizę statystyczną
    stats_df = analyze_statistical_significance(results_df, CONFIG)
    
    # Wygeneruj wykresy
    generate_plots(results_df, CONFIG['plots_dir'], CONFIG)
    
    # Wygeneruj tabele LaTeX
    generate_latex_tables(results_df, CONFIG['output_dir'], CONFIG)
    
    # Zapisz pełny raport
    save_summary_report(results_df, stats_df, CONFIG['output_dir'], CONFIG)
    
    print("\nAnaliza zakończona. Sprawdź katalogi:")
    print(f"- {CONFIG['output_dir']}: wyniki i raporty")
    print(f"- {CONFIG['plots_dir']}: wykresy")