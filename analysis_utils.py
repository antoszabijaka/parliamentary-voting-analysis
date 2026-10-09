import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


def _removed_generate_latex_tables(df: pd.DataFrame, output_dir: str, config: dict):
    """
    Generuje tabele LaTeX z wynikami.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame z wynikami eksperymentów
    output_dir : str
        Katalog, w którym mają być zapisane pliki .tex
    config : dict
        Słownik konfiguracyjny (oczekiwany klucz: 'metrics')
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Tabela 1: Najlepsze wyniki według każdej metryki
    with open(f"{output_dir}/best_results.tex", 'w') as f:
        f.write("% Najlepsze wyniki dla każdej metryki\n")
        f.write("\\begin{table}[h]\n")
        f.write("\\centering\n")
        f.write("\\begin{tabular}{lccccc}\n")
        f.write("\\toprule\n")
        f.write("Metryka & Wartość & Metoda & Wymiar & Klastrowanie & Parametry \\\\\n")
        f.write("\\midrule\n")
        
        for metric in config.get('metrics', {}):
            if metric in df.columns:
                better = config['metrics'][metric].get('higher_better')
                if better is not None:
                    best_idx = df[metric].idxmax() if better else df[metric].idxmin()
                    best = df.loc[best_idx]
                    method = f"{best['embed_method']}"
                    dim = f"{best['pca']}"
                    clustering = f"{best['method']}"
                    params = f"{'n_clusters=' + str(best['n_clusters']) if best['method']=='hierarchical' else 'res=' + str(best['resolution'])}"
                    f.write(f"{metric} & {best[metric]:.3f} & {method} & {dim} & {clustering} & {params} \\\\\n")
        
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\caption{Najlepsze wyniki dla każdej metryki}\n")
        f.write("\\label{tab:best_results}\n")
        f.write("\\end{table}\n")
    
    # Tabela 2: Porównanie metod (średnie wyniki)
    methods_comparison = df.groupby('embed_method').agg({
        metric: ['mean', 'std'] for metric in config.get('metrics', {}) if metric in df.columns
    }).round(3)
    
    with open(f"{output_dir}/methods_comparison.tex", 'w') as f:
        f.write("% Porównanie metod (średnie wyniki)\n")
        latex_table = methods_comparison.to_latex(escape=False)
        f.write(latex_table)





# --- New, improved functions that explicitly accept a config dict ---

def generate_latex_tables(df: pd.DataFrame, output_dir: str, config: dict):
    """Wrapper/updated implementation that takes explicit config instead of relying on module globals."""
    # Reuse the existing implementation logic but refer to 'config' explicitely
    os.makedirs(output_dir, exist_ok=True)

    # Tabela 1: Najlepsze wyniki według każdej metryki
    with open(f"{output_dir}/best_results.tex", 'w', encoding='utf-8') as f:
        f.write("% Najlepsze wyniki dla każdej metryki\n")
        f.write("\\begin{table}[h]\n")
        f.write("\\centering\n")
        f.write("\\begin{tabular}{lccccc}\n")
        f.write("\\toprule\n")
        f.write("Metryka & Wartość & Metoda & Wymiar & Klastrowanie & Parametry \\\\n")
        f.write("\\midrule\n")

        for metric in config.get('metrics', {}):
            if metric in df.columns:
                better = config['metrics'][metric].get('higher_better')
                if better is not None:
                    best_idx = df[metric].idxmax() if better else df[metric].idxmin()
                    best = df.loc[best_idx]
                    method = f"{best.get('embed_method', 'N/A')}"
                    dim = f"{best.get('pca', 'N/A')}"
                    clustering = f"{best.get('method', 'N/A')}"
                    params = f"{'n_clusters=' + str(best.get('n_clusters')) if best.get('method')=='hierarchical' else 'res=' + str(best.get('resolution'))}"
                    f.write(f"{metric} & {best[metric]:.3f} & {method} & {dim} & {clustering} & {params} \\\\n")

        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\caption{Najlepsze wyniki dla każdej metryki}\n")
        f.write("\\label{tab:best_results}\n")
        f.write("\\end{table}\n")

    # Tabela 2: Porównanie metod (średnie wyniki)
    metrics_present = [metric for metric in config.get('metrics', {}) if metric in df.columns]
    if metrics_present:
        methods_comparison = df.groupby('embed_method').agg({
            metric: ['mean', 'std'] for metric in metrics_present
        }).round(3)

        with open(f"{output_dir}/methods_comparison.tex", 'w', encoding='utf-8') as f:
            f.write("% Porównanie metod (średnie wyniki)\n")
            latex_table = methods_comparison.to_latex(escape=False)
            f.write(latex_table)


def generate_plots(df: pd.DataFrame, output_dir: str, config: dict):
    os.makedirs(output_dir, exist_ok=True)
    try:
        plt.style.use('seaborn')
    except Exception:
        # seaborn style may not be available in minimal test environments
        pass

    metrics = [m for m in config.get('metrics', {}) if m in df.columns][:4]
    fig, axes = plt.subplots(2, 2, figsize=(15, 15))
    fig.suptitle('Porównanie metod embedowania', fontsize=16)
    for ax, metric in zip(axes.flat, metrics):
        sns.boxplot(data=df, x='embed_method', y=metric, ax=ax)
        ax.set_title(f'Rozkład {metric}')

    plt.tight_layout()
    plt.savefig(f"{output_dir}/embedding_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Wpływ wymiaru
    fig, axes = plt.subplots(2, 2, figsize=(15, 15))
    for ax, metric in zip(axes.flat, metrics):
        sns.lineplot(data=df, x='pca', y=metric, hue='embed_method', ax=ax)
        ax.set_title(f'Wymiar ukryty vs {metric}')

    plt.tight_layout()
    plt.savefig(f"{output_dir}/dimension_impact.png", dpi=300, bbox_inches='tight')
    plt.close()

    metric_cols = [m for m in config.get('metrics', {}) if m in df.columns]
    if metric_cols:
        plt.figure(figsize=(10, 8))
        correlation = df[metric_cols].corr()
        sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0)
        plt.title('Korelacja między metrykami')
        plt.savefig(f"{output_dir}/metric_correlation.png", dpi=300, bbox_inches='tight')
        plt.close()


def analyze_statistical_significance(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    results = []
    metrics_list = [m for m in config.get('metrics', {}) if m in df.columns]
    for metric in metrics_list:
        pca_scores = df[df['embed_method'] == 'pca'][metric].dropna()
        ae_scores = df[df['embed_method'] == 'autoencoder'][metric].dropna()
        if len(pca_scores) < 2 or len(ae_scores) < 2:
            continue
        t_stat, p_val = stats.ttest_ind(pca_scores, ae_scores)
        better = config['metrics'][metric].get('higher_better')
        if better is not None:
            winner = 'autoencoder' if (t_stat > 0) == better else 'pca'
        else:
            winner = 'N/A'
        results.append({
            'metric': metric,
            'p_value': p_val,
            'significant': p_val < 0.05,
            'better_method': winner if p_val < 0.05 else 'no significant difference',
            't_statistic': t_stat
        })
    return pd.DataFrame(results)


def save_summary_report(df: pd.DataFrame, stats_df: pd.DataFrame, output_dir: str, config: dict):
    os.makedirs(output_dir, exist_ok=True)
    with open(f"{output_dir}/summary_report.md", 'w', encoding='utf-8') as f:
        f.write("# Podsumowanie eksperymentów klastrowania\n\n")
        f.write("## Podstawowe informacje\n")
        f.write(f"- Liczba eksperymentów: {len(df)}\n")
        f.write(f"- Testowane metody embedowania: {', '.join(df['embed_method'].unique())}\n")
        f.write(f"- Testowane wymiary ukryte: {', '.join(map(str, sorted(df['pca'].dropna().unique())))}\n\n")

        for metric in config.get('metrics', {}):
            if metric in df.columns:
                better = config['metrics'][metric].get('higher_better')
                if better is not None:
                    best_idx = df[metric].idxmax() if better else df[metric].idxmin()
                    best = df.loc[best_idx]
                    f.write(f"\n### {metric}\n")
                    f.write(f"- Wartość: {best[metric]:.3f}\n")
                    f.write(f"- Metoda: {best.get('embed_method', 'N/A')}\n")
                    f.write(f"- Wymiar: {best.get('pca', 'N/A')}\n")
                    f.write(f"- Klastrowanie: {best.get('method', 'N/A')}\n")
                    if best.get('method') == 'hierarchical':
                        f.write(f"- Liczba klastrów: {best.get('n_clusters')}\n")
                    else:
                        f.write(f"- Resolution: {best.get('resolution')}\n")

        f.write("\n## Testy statystyczne\n")
        try:
            f.write(stats_df.to_markdown())
        except Exception:
            # Optional dependency 'tabulate' may be missing in minimal environments
            f.write(stats_df.to_string())

        f.write("\n\n## Wnioski\n")
        significant_better = stats_df[stats_df['significant']]['better_method'].value_counts()
        if not significant_better.empty:
            f.write("\nIstotnie lepsze metody:\n")
            for method, count in significant_better.items():
                f.write(f"- {method}: lepsza w {count} metryk(ach)\n")

        f.write("\n### Wykresy\n")
        f.write("- `embedding_comparison.png`: Porównanie rozkładów metryk dla różnych metod embedowania\n")
        f.write("- `dimension_impact.png`: Wpływ wymiaru ukrytego na metryki\n")
        f.write("- `metric_correlation.png`: Korelacje między metrykami\n")