import json
from pathlib import Path

import pandas as pd

try:
    import igraph as ig
except ImportError:  # pragma: no cover - optional dependency
    ig = None


def save_metrics(metrics, out_path):
    """Save computed clustering metrics to a JSON sidecar next to the main output file."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    base_path = str(out_file.with_suffix(''))
    json_path = f"{base_path}_metrics.json"
    with open(json_path, 'w', encoding='utf-8') as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2, sort_keys=True)
    print(f"Zapisano metryki: {json_path}")
    return json_path

def export_graph_to_gexf(graph, file_path, names=None, groups=None, labels=None):
    """Exports an igraph graph to a GEXF (or alternative) file with node attributes.

    Some igraph builds do not support direct GEXF writing. If GEXF is requested
    and networkx is available we convert and write via networkx; otherwise we
    fall back to GraphML (or other format inferred from the path suffix).
    """
    if names:
        graph.vs["label"] = names
    if groups:
        graph.vs["group"] = [groups.get(name, "N/A") for name in names]
    if labels is not None:
        graph.vs["cluster"] = labels

    from pathlib import Path
    p = Path(file_path)
    suffix = p.suffix.lower()

    # Preferred: write GEXF using networkx if requested
    if suffix == '.gexf':
        try:
            import networkx as nx
            Gnx = nx.Graph()
            # add nodes with attributes
            for idx, v in enumerate(graph.vs):
                attrs = {}
                if 'label' in graph.vs.attribute_names():
                    attrs['label'] = graph.vs['label'][idx]
                if 'group' in graph.vs.attribute_names():
                    attrs['group'] = graph.vs['group'][idx]
                if 'cluster' in graph.vs.attribute_names():
                    attrs['cluster'] = graph.vs['cluster'][idx]
                Gnx.add_node(idx, **attrs)
            # add edges
            for e in graph.get_edgelist():
                # try to find corresponding weight
                # igraph edge indices align with es objects
                # We'll look up weight attribute if present
                Gnx.add_edge(e[0], e[1])
            # Add weights separately (if available)
            if 'weight' in graph.es.attribute_names():
                for eid, (u, v) in enumerate(graph.get_edgelist()):
                    Gnx[u][v]['weight'] = graph.es['weight'][eid]

            nx.write_gexf(Gnx, str(p))
            print(f"Graph exported to {p}")
            return
        except Exception as exc:
            print(f"Could not write GEXF directly (reason: {exc}), falling back to GraphML if supported.")
            p = p.with_suffix('.graphml')

    # Fallback: try to write using igraph with inferred format.
    fmt = p.suffix.lower().lstrip('.') or 'graphml'
    try:
        graph.write(str(p), format=fmt)
        print(f"Graph exported to {p} (format={fmt})")
    except Exception as exc:
        raise IOError(f"Failed to write graph to {p} with format {fmt}: {exc}")

def save_results(labels, out_path, deputies_names=None, groups=None, parties=None,
                 statistics_level='both'):
    """
    Zapisuje wyniki klastrowania do plików CSV.
    
    Parameters:
    -----------
    labels : array-like
        Etykiety klastrów
    out_path : str
        Ścieżka bazowa do pliku wyjściowego (bez rozszerzenia)
    deputies_names : array-like, optional
        Lista nazwisk posłów
    groups, parties : dict, optional
        Słowniki mapujące nazwiska na grupy parlamentarne i partie.
    """

    base_path = out_path.replace('.csv', '')
    
    if deputies_names is not None:
        df = pd.DataFrame({
            "deputy": deputies_names,
            "cluster": labels,
            "parliamentary_group": [groups.get(name, "N/A") for name in deputies_names] if groups else ["N/A"] * len(deputies_names),
            "party": [parties.get(name, "N/A") for name in deputies_names] if parties else ["N/A"] * len(deputies_names),
        })

        levels = []
        if statistics_level in ('group', 'both') and groups:
            levels.append(('group', 'parliamentary_group'))
        if statistics_level in ('party', 'both') and parties:
            levels.append(('party', 'party'))
        level_tables = {}
        for level, column in levels:
            stats = df.groupby(['cluster', column]).size().unstack(fill_value=0).sort_index()
            percentages = stats.div(stats.sum(axis=1), axis=0) * 100.0
            group_stats = df.groupby([column, 'cluster']).size().unstack(fill_value=0).sort_index()
            group_percentages = group_stats.div(group_stats.sum(axis=1), axis=0) * 100.0
            level_tables[level] = (stats, percentages, group_stats, group_percentages)
        
        # Save główne wyniki
        df.to_csv(f"{base_path}.csv", index=False)
        for level, (stats, percentages, group_stats, group_percentages) in level_tables.items():
            suffix = '' if level == 'group' else f'_{level}'
            stats.to_csv(f"{base_path}{suffix}_stats.csv")
            percentages.round(1).to_csv(f"{base_path}{suffix}_percentages.csv")
            group_stats.to_csv(f"{base_path}{suffix}_group_stats.csv")
            group_percentages.round(1).to_csv(f"{base_path}{suffix}_group_percentages.csv")
        
        print(f"\nZapisano wyniki:")
        print(f"- Główne wyniki: {base_path}.csv")
        print(f"- Statystyki (klaster→grupy): {base_path}_stats.csv")
        print(f"- Statystyki % (klaster→grupy): {base_path}_percentages.csv")
        print(f"- Statystyki (grupa→klastry): {base_path}_group_stats.csv")
        print(f"- Statystyki % (grupa→klastry): {base_path}_group_percentages.csv")
    else:
        df = pd.DataFrame({
            "id": range(len(labels)),
            "cluster": labels
        })
        df.to_csv(out_path, index=False)
        print(f"Zapisano wyniki: {out_path}")
        return df

    # Zapis także pod out_path dla zgodności
    df.to_csv(out_path, index=False)
    print(f"Zapisano wyniki: {out_path}")
    return df