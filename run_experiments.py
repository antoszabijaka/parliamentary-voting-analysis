import subprocess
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

# Konfiguracja eksperymentów - łatwa do modyfikacji
CONFIG = {
    'parameter_space': {
        'embed_method': ['pca', 'autoencoder'],
        'pca': [30, 50, 100],
        'scale': [True],
        'method': ['kmeans', 'leiden'],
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
    
    # Podstawowe metryki klastrowania
    metrics['silhouette'] = silhouette_score(X, labels)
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
    cmd = ["python", "project.py", "votings_numerical.csv"]
    
    # Dodaj parametry do komendy
    for k, v in params.items():
        if v is not None:
            cmd.extend([f"--{k}", str(v)])
    
    # Ustaw unikalną nazwę dla plików wyjściowych
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_base = f"results/experiment_{timestamp}"
    os.makedirs("results", exist_ok=True)
    
    cmd.extend(["--out", f"{output_base}.csv"])
    
    # Uruchom eksperyment
    print(f"\nUruchamiam: {' '.join(cmd)}")
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stdout, stderr = process.communicate()
    
    # Zbierz wyniki
    results = params.copy()
    results['timestamp'] = timestamp
    
    # Wyciągnij Silhouette score z outputu
    for line in stdout.split('\n'):
        if "Silhouette score:" in line:
            results['silhouette_score'] = float(line.split(': ')[1])
            break
    
    # Załaduj dane klastrów do dodatkowych metryk
    try:
        clusters_df = pd.read_csv(f"{output_base}.csv")
        stats_df = pd.read_csv(f"{output_base}_cluster_stats.csv")
        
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
        stats_df.to_csv(f"{output_base}_detailed_stats.csv")
        
    except Exception as e:
        print(f"Błąd przy analizie wyników: {e}")
    
    # Zapisz stdout i stderr
    with open(f"{output_base}_log.txt", 'w') as f:
        f.write("STDOUT:\n")
        f.write(stdout)
        f.write("\nSTDERR:\n")
        f.write(stderr)
    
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
        'method': ['kmeans', 'leiden'],
        
        # Parametry specyficzne dla metod
        'n_clusters': [5, 8, 12],  # dla kmeans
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
        if params['method'] == 'kmeans':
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
    # Utwórz katalogi na wyniki
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    os.makedirs(CONFIG['plots_dir'], exist_ok=True)
    
    # Uruchom eksperymenty
    results_df = run_experiments()
    
    # Przeprowadź analizę statystyczną
    stats_df = analyze_statistical_significance(results_df)
    
    # Wygeneruj wykresy
    generate_plots(results_df, CONFIG['plots_dir'])
    
    # Wygeneruj tabele LaTeX
    generate_latex_tables(results_df, CONFIG['output_dir'])
    
    # Zapisz pełny raport
    save_summary_report(results_df, stats_df, CONFIG['output_dir'])
    
    print("\nAnaliza zakończona. Sprawdź katalogi:")
    print(f"- {CONFIG['output_dir']}: wyniki i raporty")
    print(f"- {CONFIG['plots_dir']}: wykresy")