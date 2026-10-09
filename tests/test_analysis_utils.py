import pandas as pd
import numpy as np
from analysis_utils import (
    generate_latex_tables,
    generate_plots,
    analyze_statistical_significance,
    save_summary_report,
)


def make_sample_results():
    # Small sample DataFrame with two embed methods and a single metric
    rows = []
    for method in ['pca', 'autoencoder']:
        for pca in [30, 50]:
            for i in range(3):
                rows.append({
                    'embed_method': method,
                    'pca': pca,
                    'silhouette': 0.5 + 0.1 * (0 if method == 'pca' else 1),
                    'method': 'hierarchical',
                    'n_clusters': 5
                })
    df = pd.DataFrame(rows)
    return df


def test_analyze_statistical_significance():
    df = make_sample_results()
    config = {'metrics': {'silhouette': {'higher_better': True}}}

    res = analyze_statistical_significance(df, config)
    assert not res.empty
    assert 'metric' in res.columns
    assert 'p_value' in res.columns


def test_generate_latex_and_plots(tmp_path):
    df = make_sample_results()
    config = {'metrics': {'silhouette': {'higher_better': True}}}

    out_dir = tmp_path / "out"
    out_dir.mkdir()

    # LaTeX tables
    generate_latex_tables(df, str(out_dir), config)
    assert (out_dir / 'best_results.tex').exists()
    assert (out_dir / 'methods_comparison.tex').exists()

    # Plots
    generate_plots(df, str(out_dir), config)
    assert (out_dir / 'embedding_comparison.png').exists()
    assert (out_dir / 'dimension_impact.png').exists()
    assert (out_dir / 'metric_correlation.png').exists()


def test_save_summary_report(tmp_path):
    df = make_sample_results()
    config = {'metrics': {'silhouette': {'higher_better': True}}}
    stats_df = analyze_statistical_significance(df, config)

    out_dir = tmp_path / "out2"
    out_dir.mkdir()

    save_summary_report(df, stats_df, str(out_dir), config)
    assert (out_dir / 'summary_report.md').exists()
