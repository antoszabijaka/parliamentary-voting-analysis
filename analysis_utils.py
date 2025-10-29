def generate_latex_tables(df, output_dir):
    """
    Generuje tabele LaTeX z wynikami.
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
        
        for metric in CONFIG['metrics']:
            if metric in df.columns:
                better = CONFIG['metrics'][metric]['higher_better']
                if better is not None:
                    best_idx = df[metric].idxmax() if better else df[metric].idxmin()
                    best = df.loc[best_idx]
                    method = f"{best['embed_method']}"
                    dim = f"{best['pca']}"
                    clustering = f"{best['method']}"
                    params = f"{'n_clusters=' + str(best['n_clusters']) if best['method']=='kmeans' else 'res=' + str(best['resolution'])}"
                    f.write(f"{metric} & {best[metric]:.3f} & {method} & {dim} & {clustering} & {params} \\\\\n")
        
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\caption{Najlepsze wyniki dla każdej metryki}\n")
        f.write("\\label{tab:best_results}\n")
        f.write("\\end{table}\n")
    
    # Tabela 2: Porównanie metod (średnie wyniki)
    methods_comparison = df.groupby('embed_method').agg({
        metric: ['mean', 'std'] for metric in CONFIG['metrics'] if metric in df.columns
    }).round(3)
    
    with open(f"{output_dir}/methods_comparison.tex", 'w') as f:
        f.write("% Porównanie metod (średnie wyniki)\n")
        latex_table = methods_comparison.to_latex(escape=False)
        f.write(latex_table)

def generate_plots(df, output_dir):
    """
    Generuje wykresy porównawcze.
    """
    os.makedirs(output_dir, exist_ok=True)
    plt.style.use('seaborn')
    
    # 1. Porównanie metod embedowania
    fig, axes = plt.subplots(2, 2, figsize=(15, 15))
    fig.suptitle('Porównanie metod embedowania', fontsize=16)
    
    metrics = [m for m in CONFIG['metrics'] if m in df.columns][:4]  # pierwsze 4 metryki
    for ax, metric in zip(axes.flat, metrics):
        sns.boxplot(data=df, x='embed_method', y=metric, ax=ax)
        ax.set_title(f'Rozkład {metric}')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/embedding_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Wpływ wymiaru ukrytego
    fig, axes = plt.subplots(2, 2, figsize=(15, 15))
    fig.suptitle('Wpływ wymiaru ukrytego', fontsize=16)
    
    for ax, metric in zip(axes.flat, metrics):
        sns.lineplot(data=df, x='pca', y=metric, hue='embed_method', ax=ax)
        ax.set_title(f'Wymiar ukryty vs {metric}')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/dimension_impact.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Korelacja metryk
    plt.figure(figsize=(10, 8))
    metric_cols = [m for m in CONFIG['metrics'] if m in df.columns]
    correlation = df[metric_cols].corr()
    sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0)
    plt.title('Korelacja między metrykami')
    plt.savefig(f"{output_dir}/metric_correlation.png", dpi=300, bbox_inches='tight')
    plt.close()

def analyze_statistical_significance(df):
    """
    Przeprowadza testy statystyczne porównujące metody.
    """
    results = []
    
    # Porównaj metody embedowania dla każdej metryki
    for metric in [m for m in CONFIG['metrics'] if m in df.columns]:
        # t-test między metodami embedowania
        pca_scores = df[df['embed_method'] == 'pca'][metric]
        ae_scores = df[df['embed_method'] == 'autoencoder'][metric]
        
        t_stat, p_val = stats.ttest_ind(pca_scores, ae_scores)
        
        better = CONFIG['metrics'][metric]['higher_better']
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

def save_summary_report(df, stats_df, output_dir):
    """
    Generuje raport podsumowujący w markdown.
    """
    with open(f"{output_dir}/summary_report.md", 'w') as f:
        f.write("# Podsumowanie eksperymentów klastrowania\n\n")
        
        # Podstawowe statystyki
        f.write("## Podstawowe informacje\n")
        f.write(f"- Liczba eksperymentów: {len(df)}\n")
        f.write(f"- Testowane metody embedowania: {', '.join(df['embed_method'].unique())}\n")
        f.write(f"- Testowane wymiary ukryte: {', '.join(map(str, sorted(df['pca'].unique())))}\n\n")
        
        # Najlepsze wyniki
        f.write("## Najlepsze wyniki\n")
        for metric in CONFIG['metrics']:
            if metric in df.columns:
                better = CONFIG['metrics'][metric]['higher_better']
                if better is not None:
                    best_idx = df[metric].idxmax() if better else df[metric].idxmin()
                    best = df.loc[best_idx]
                    f.write(f"\n### {metric}\n")
                    f.write(f"- Wartość: {best[metric]:.3f}\n")
                    f.write(f"- Metoda: {best['embed_method']}\n")
                    f.write(f"- Wymiar: {best['pca']}\n")
                    f.write(f"- Klastrowanie: {best['method']}\n")
                    if best['method'] == 'kmeans':
                        f.write(f"- Liczba klastrów: {best['n_clusters']}\n")
                    else:
                        f.write(f"- Resolution: {best['resolution']}\n")
        
        # Wyniki testów statystycznych
        f.write("\n## Testy statystyczne\n")
        f.write("\nPorównanie metod embedowania:\n\n")
        f.write(stats_df.to_markdown())
        
        # Wnioski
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