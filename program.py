import configparser
import os
import re
from types import SimpleNamespace
import numpy as np
from visualization import generate_and_save_visualizations, generate_and_save_dendrogram, export_leiden_resolution_text
from sklearn.metrics import adjusted_rand_score
from data_loading import load_vectors, get_vote_dates_aligned
from datetime import date, timedelta
from autoencoder import get_embeddings_autoencoder
from preprocessing import (
    handle_absences,
    filter_low_variance_features,
    apply_optional_scaling,
    apply_pca,
)
from clustering import cluster_leiden, cluster_hierarchical
from analysis import calculate_silhouette
from analysis import analyze_clusters_stats
from analysis import analyze_groups_perspective_stats
from analysis import calculate_rae_index
from analysis import calculate_adjusted_rand_index, calculate_agreement_index
from utils import save_results, save_metrics


def load_config(path='program.ini'):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")

    overrides = load_ini_config(path)

    defaults = {
        'input': 'data/voting_vectors_numeric.csv',
        'statistics_level': 'both',
        'out': 'results/clusters.csv',
        'min_participation': None,
        'vote_start': 1,
        'vote_stop': None,
        'vote_window': None,
        'vote_step': 1,
        'method': 'leiden',
        'scale': False,
        'min_feature_std': 0.01,
        'seed': 123,
        'absence': 'mean',
        'viz_method': 'pca',
        'viz_n_neighbors': 15,
        'viz_min_dist': 0.1,
        'viz_perplexity': 30.0,
        'embed_size': 16,
        'embed_method': 'pca',
        'embed_epochs': 100,
        'embed_batch_size': 32,
        'n_clusters': 5,
        'resolution': 1.4,
        'similarity': 'cosine',
        'threshold': 0.5,
        'linkage': 'ward',
        'distance_metric': 'euclidean',
        'plot_dendrogram': True,
        'quarters': False,
        'date_based': True,
        'date_window_days': 365,
        'date_step_days': 365
    }

    # Merge defaults with overrides
    conf = {**defaults, **overrides}

    # Build args-like object
    args = SimpleNamespace()
    for k, v in conf.items():
        setattr(args, k, v)
    return args


def load_ini_config(path):
    cfg = configparser.ConfigParser()
    cfg.read(path)
    section = cfg['program'] if 'program' in cfg else cfg['DEFAULT']
    overrides = {}
    for k, v in section.items():
        key = k.replace('-', '_')
        sval = v.strip()

        if sval.lower() in ('none', ''):
            overrides[key] = None
            continue

        if sval.lower() in ('true', 'false', '1', '0'):
            overrides[key] = sval.lower() in ('true', '1')
            continue

        if ',' in sval or ';' in sval:
            parts = [part.strip() for part in re.split(r'[;,]', sval) if part.strip()]
            if len(parts) > 1:
                try:
                    overrides[key] = [float(part) for part in parts]
                    continue
                except ValueError:
                    pass
                try:
                    overrides[key] = [int(part) for part in parts]
                    continue
                except ValueError:
                    pass
                overrides[key] = parts
                continue

        try:
            overrides[key] = int(sval)
            continue
        except ValueError:
            pass

        try:
            overrides[key] = float(sval)
            continue
        except ValueError:
            pass

        overrides[key] = sval
    return overrides


def prepare_X(X_data, args):
    X = X_data.astype(np.float32)
    X = handle_absences(X, strategy=args.absence)
    print(f"After handling absences: {X.shape}")
    return X


def get_embedding(X, args):
    X, removed_count = filter_low_variance_features(X, min_std=args.min_feature_std)
    if removed_count > 0:
        print(f"Low-variance filter: removed {removed_count} columns (std < {args.min_feature_std}).")

    X = apply_optional_scaling(X, do_scale=args.scale)
    if args.scale:
        print("Scaling enabled: StandardScaler applied before embedding.")
    else:
        print("Scaling disabled: embeddings receive raw float32 data.")

    if args.embed_method == 'pca':
        Xp = apply_pca(
            X,
            n_components=(args.embed_size if args.embed_size > 0 else None),
        )
        print(f"After preprocessing: {Xp.shape}")
        return Xp

    print(f"Training autoencoder (latent_dim={args.embed_size}, epochs={args.embed_epochs})")
    Xp = get_embeddings_autoencoder(
        X,
        latent_dim=args.embed_size,
        epochs=args.embed_epochs,
        batch_size=args.embed_batch_size,
        seed=args.seed,
        verbose=1,
    )
    return Xp


def do_clustering(Xp, args):
    cluster_info = {}
    if args.method == 'hierarchical':
        print("Using method: hierarchical clustering")
        labels, linkage_matrix = cluster_hierarchical(
            Xp,
            n_clusters=args.n_clusters,
            affinity=args.distance_metric,
            linkage_method=args.linkage
        )
        print(f"Found {len(np.unique(labels))} clusters")
        modularity = None
        cluster_info['linkage'] = linkage_matrix
    else:
        print("Using method: Leiden")
        if isinstance(args.resolution, (list, tuple, np.ndarray)):
            resolutions = [float(res) for res in args.resolution]
            labels_by_resolution = {}
            modularities = {}
            for resolution in resolutions:
                labels, modularity = cluster_leiden(
                    Xp, resolution=resolution, similarity=args.similarity,
                    threshold=args.threshold, seed=args.seed, export_gephi_path='graph.gexf'
                )
                labels_by_resolution[resolution] = labels
                modularities[resolution] = modularity
                print(f"Resolution={resolution}: {len(np.unique(labels))} clusters")
            cluster_info['labels_by_resolution'] = labels_by_resolution
            cluster_info['modularities'] = modularities
            labels = labels_by_resolution[resolutions[-1]]
            modularity = None
        else:
            labels, modularity = cluster_leiden(
                Xp, resolution=args.resolution, similarity=args.similarity,
                threshold=args.threshold, seed=args.seed, export_gephi_path='graph.gexf'
            )
            print(f"Found {len(np.unique(labels))} clusters")
    return labels, modularity, cluster_info


def evaluate_and_save(
    labels, modularity, Xp, args, names, groups_map, parties_map=None,
    cluster_info=None, raw_votes=None
):
    parties_map = parties_map or {}
    statistics_level = getattr(args, 'statistics_level', 'party')
    label_maps = []
    if parties_map:
        label_maps.append(('party', parties_map))

    score = calculate_silhouette(Xp, labels)
    if score is not None:
        print(f"Silhouette score: {score:.4f}")
    else:
        print("Cannot compute silhouette (less than 2 clusters)")

    if modularity is not None:
        print(f"Modularity: {modularity:.4f}")

    # Compute the primary ARI against political party labels.
    ari_score = None
    if parties_map and names:
        if len(names) == len(labels):
            ari_score = calculate_adjusted_rand_index(labels, names, parties_map)
            print(f"Adjusted Rand Index (party vs clusters): {ari_score:.4f}")
        else:
            print("Cannot compute ARI: true label count and cluster label count differ.")
    else:
        print("No political party labels available for ARI calculation.")

    # Ensure output directory exists before saving
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    rae_by_label = {}
    agreement_by_label = {}
    cluster_sizes = np.bincount(np.asarray(labels, dtype=int))
    non_empty_cluster_sizes = cluster_sizes[cluster_sizes > 0]
    print(
        f"\nPodsumowanie klastrów: liczba={len(non_empty_cluster_sizes)}, "
        f"rozmiar min/mediana/max="
        f"{non_empty_cluster_sizes.min()}/{np.median(non_empty_cluster_sizes):.0f}/{non_empty_cluster_sizes.max()}"
    )
    for level, label_map in label_maps:
        print(f"\nPartie polityczne uporządkowane według klastra:")
        analyze_clusters_stats(labels=labels, names=names, groups=label_map, top_n=None)
        rae_by_label[level] = calculate_rae_index(labels=labels, names=names, groups=label_map)
        agreement_by_label[level] = calculate_agreement_index(raw_votes, names, label_map) if raw_votes is not None else {"by_group": {}, "mean": None}

        rae_values = rae_by_label[level]
        agreement_values = agreement_by_label[level]["by_group"]
        if rae_values:
            highest_rae = max(rae_values.items(), key=lambda item: item[1])
            print(
                f"Podsumowanie Rae ({level}): średnia={np.mean(list(rae_values.values())):.4f}; "
                f"maksimum={highest_rae[0]} ({highest_rae[1]:.4f})"
            )
        if agreement_values:
            lowest_agreement = min(agreement_values.items(), key=lambda item: item[1])
            print(
                f"Podsumowanie Agreement ({level}): średnia={np.mean(list(agreement_values.values())):.4f}; "
                f"minimum={lowest_agreement[0]} ({lowest_agreement[1]:.4f})"
            )

    primary_level = 'party' if statistics_level == 'party' else 'group'
    primary_rae = rae_by_label.get(primary_level, {})
    primary_agreement = agreement_by_label.get(primary_level, {"by_group": {}, "mean": None})
    rae_score = float(np.mean(list(primary_rae.values()))) if primary_rae else None

    save_results(
        labels, args.out, deputies_names=names, groups=groups_map,
        parties=parties_map, statistics_level=statistics_level
    )
    save_metrics({
        'silhouette': score,
        'n_clusters': int(len(set(labels))) if labels is not None else 0,
        'adjusted_rand': ari_score,
        'rae_index': rae_score,
        'rae_index_by_group': primary_rae,
        'agreement_index': primary_agreement['mean'],
        'agreement_index_by_group': primary_agreement['by_group'],
        'rae_index_by_label': rae_by_label,
        'agreement_index_by_label': agreement_by_label,
    }, args.out)

    plots_dir = os.path.join(os.path.dirname(args.out) or '', 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    # generate_and_save_visualizations(
    #     X=Xp, labels=labels, names=names, groups=groups_map, method=args.viz_method,
    #     out_path=args.out, random_state=args.seed,
    #     viz_n_neighbors=args.viz_n_neighbors, viz_min_dist=args.viz_min_dist,
    #     viz_perplexity=args.viz_perplexity, resolution=args.resolution,
    #     plots_dir=plots_dir
    # )

    if cluster_info is not None and 'linkage' in cluster_info and args.plot_dendrogram:
        linkage_matrix = cluster_info['linkage']
        generate_and_save_dendrogram(
            linkage_matrix=linkage_matrix,
            out_path=args.out,
            plots_dir=plots_dir,
            method=args.method,
            linkage_method=args.linkage,
            affinity=args.distance_metric,
            labels=names,
            groups=groups_map,
            parties=parties_map
        )
        try:
            base_path = args.out.replace('.csv', '')
            np.savetxt(f"{base_path}_linkage.csv", linkage_matrix, delimiter=',')
            print(f"Zapisano macierz linkage: {base_path}_linkage.csv")
        except Exception as exc:
            print(f"Nie udało się zapisać macierzy linkage: {exc}")

    if cluster_info is not None and 'labels_by_resolution' in cluster_info and args.plot_dendrogram:
        txt_out = os.path.join(plots_dir, f"leiden_resolutions_{args.method}.txt")
        export_leiden_resolution_text(
            cluster_info['labels_by_resolution'],
            names=names,
            groups=groups_map,
            parties=parties_map,
            out_path=txt_out,
            modularities=cluster_info.get('modularities', {}),
        )
        print(f"- Zapisano tekstowy raport Leiden: {txt_out}")

    metrics = {
        'silhouette': score,
        'n_clusters': int(len(set(labels))) if labels is not None else 0,
        'adjusted_rand': ari_score,
        'rae_index': rae_score,
        'rae_index_by_group': primary_rae,
        'agreement_index': primary_agreement['mean'],
        'agreement_index_by_group': primary_agreement['by_group'],
        'rae_index_by_label': rae_by_label,
        'agreement_index_by_label': agreement_by_label,
    }
    return metrics


def compare_adjacent_window_clusterings(window_results):
    if len(window_results) < 2:
        return

    print("\nComparing clusterings across adjacent windows:")
    for i in range(1, len(window_results)):
        prev = window_results[i - 1]
        curr = window_results[i]
        prev_names = prev['names']
        curr_names = curr['names']
        prev_label_map = {name: idx for idx, name in enumerate(prev_names)}
        curr_label_map = {name: idx for idx, name in enumerate(curr_names)}
        common_names = [name for name in prev_names if name in curr_label_map]

        if not common_names:
            print(f"Window {prev['vote_window']} vs {curr['vote_window']}: no common deputies to compare.")
            continue

        labels_prev = [prev['labels'][prev_label_map[name]] for name in common_names]
        labels_curr = [curr['labels'][curr_label_map[name]] for name in common_names]
        ari = adjusted_rand_score(labels_prev, labels_curr)
        print(f"Window {prev['vote_window']} vs {curr['vote_window']}: common deputies={len(common_names)}, ARI={ari:.4f}")


def build_vote_windows(args):
    start = int(getattr(args, 'vote_start', 1) or 1)
    stop = getattr(args, 'vote_stop', None)
    window = getattr(args, 'vote_window', None)

    if stop is None:
        if window is None:
            return [(start, start)]
        stop = start + int(window)
    else:
        stop = int(stop)

    if window is None:
        window = max(1, stop - start + 1)

    start = max(1, start)
    stop = max(start, stop)
    window = int(window)

    if window <= 0:
        raise ValueError("vote_window must be positive")
    step = int(getattr(args, 'vote_step', 1) or 1)

    if window <= 0:
        raise ValueError("vote_window must be positive")
    if step <= 0:
        raise ValueError("vote_step must be positive")

    windows = []
    current_start = start
    while current_start < stop:
        current_stop = min(current_start + window, stop)
        windows.append((current_start, current_stop))
        if current_stop >= stop:
            break
        current_start += step
    return windows


def build_date_windows(args):
    json_dir = os.path.join(os.path.dirname(args.input), '..', 'json_data') if os.path.dirname(args.input) else 'json_data'
    dates = get_vote_dates_aligned(json_dir)
    if len(dates) < 1:
        raise ValueError("No voting dates available")

    window_days = int(getattr(args, 'date_window_days', 365))
    step_days = int(getattr(args, 'date_step_days', window_days))
    if window_days <= 0 or step_days <= 0:
        raise ValueError("date_window_days and date_step_days must be positive")

    first_date = dates[0]
    last_date = dates[-1]
    windows = []
    period_start = first_date
    while period_start <= last_date:
        period_end = period_start + timedelta(days=window_days)
        indices = [index for index, vote_date in enumerate(dates)
                   if period_start <= vote_date < period_end]
        if indices:
            display_end = min(period_end - timedelta(days=1), last_date)
            windows.append((indices[0] + 1, indices[-1] + 1, period_start, display_end))
        period_start += timedelta(days=step_days)
    return windows


def vote_range_to_dataframe_slice(vote_start, vote_stop):
    start_col = max(0, int(vote_start) - 1)
    if vote_stop is None:
        return start_col, None
    stop_col = int(vote_stop)
    return start_col, stop_col


def run_pipeline(args):
    print(f"Loading voting vectors from {args.input}...")

    if getattr(args, 'date_based', False):
        windows = build_date_windows(args)
        print("Using calendar-date windows:")
        for _, _, start_date, end_date in windows:
            print(f"  {start_date} to {end_date}")
    else:
        windows = [(start, stop, None, None) for start, stop in build_vote_windows(args)]
        print(f"Using vote windows: {windows}")

    results = []
    pending_evaluations = []
    for window_start, window_stop, date_start, date_stop in windows:
        date_label = f" ({date_start} to {date_stop})" if date_start else ""
        print(f"Processing votes [{window_start}:{window_stop}]{date_label}...")
        start_col, stop_col = vote_range_to_dataframe_slice(window_start, window_stop)
        X_data, deputies_metadata, metadata_columns = load_vectors(
            args.input,
            min_participation=args.min_participation,
            start=start_col,
            stop=stop_col,
            numeric=True
        )
        print(f"Loaded data: {X_data.shape}")
        print(f"Threshold: {args.threshold}")

        names = [row[0] for row in deputies_metadata]
        groups_map = {row[0]: row[1] for row in deputies_metadata}
        parties_map = ({row[0]: row[2] for row in deputies_metadata}
                   if 'party' in metadata_columns or 'partia' in metadata_columns or 'partido' in metadata_columns
                   else {})

        X = prepare_X(X_data, args)
        Xp = get_embedding(X, args)
        labels, modularity, cluster_info = do_clustering(Xp, args)
        out_path = args.out
        if len(windows) > 1:
            base, ext = os.path.splitext(out_path)
            out_path = f"{base}_w{window_start}_{window_stop}{ext}"
        pending_evaluations.append({
            'window': (window_start, window_stop),
            'date_label': date_label,
            'out_path': out_path,
            'labels': labels,
            'modularity': modularity,
            'Xp': Xp,
            'names': names,
            'groups_map': groups_map,
            'parties_map': parties_map,
            'cluster_info': cluster_info,
            'raw_votes': X_data,
        })

    print("\nPodsumowanie wszystkich okien:")
    summary_headers = ("okno", "rozdzielczość", "klastry", "modularity", "silhouette", "ARI party")
    summary_rows = []
    for pending in pending_evaluations:
        window_start, window_stop = pending['window']
        window_text = pending['date_label'].strip(' ()') or f"{window_start}:{window_stop}"
        cluster_info = pending['cluster_info']
        if 'labels_by_resolution' in cluster_info:
            for resolution, resolution_labels in sorted(cluster_info['labels_by_resolution'].items()):
                modularity = cluster_info.get('modularities', {}).get(resolution)
                modularity_text = f"{modularity:.4f}" if modularity is not None else "brak"
                silhouette = calculate_silhouette(pending['Xp'], resolution_labels)
                silhouette_text = f"{silhouette:.4f}" if silhouette is not None else "brak"
                ari_party = calculate_adjusted_rand_index(
                    resolution_labels, pending['names'], pending['parties_map']
                ) if pending['parties_map'] else None
                ari_party_text = f"{ari_party:.4f}" if ari_party is not None else "brak"
                summary_rows.append((window_text, f"{resolution:.2f}", str(len(np.unique(resolution_labels))), modularity_text, silhouette_text, ari_party_text))
        else:
            modularity = pending['modularity']
            modularity_text = f"{modularity:.4f}" if modularity is not None else "brak"
            silhouette = calculate_silhouette(pending['Xp'], pending['labels'])
            silhouette_text = f"{silhouette:.4f}" if silhouette is not None else "brak"
            ari_party = calculate_adjusted_rand_index(
                pending['labels'], pending['names'], pending['parties_map']
            ) if pending['parties_map'] else None
            ari_party_text = f"{ari_party:.4f}" if ari_party is not None else "brak"
            summary_rows.append((window_text, str(getattr(args, 'resolution', '-')), str(len(np.unique(pending['labels']))), modularity_text, silhouette_text, ari_party_text))

    summary_widths = [max(len(header), *(len(row[index]) for row in summary_rows)) for index, header in enumerate(summary_headers)]
    print("  ".join(f"{header:<{summary_widths[index]}}" if index < 2 else f"{header:>{summary_widths[index]}}" for index, header in enumerate(summary_headers)))
    print("  ".join("-" * width for width in summary_widths))
    for row in summary_rows:
        print("  ".join(f"{value:<{summary_widths[index]}}" if index < 2 else f"{value:>{summary_widths[index]}}" for index, value in enumerate(row)))

    for pending in pending_evaluations:
        args.out = pending['out_path']
        window_start, window_stop = pending['window']
        print("\n" + "=" * 72)
        print(f"ANALIZA OKNA GŁOSOWAŃ: {pending['date_label'].strip(' ()') or f'{window_start}:{window_stop}'}")
        print("=" * 72)
        metrics = evaluate_and_save(
            pending['labels'], pending['modularity'], pending['Xp'], args,
            pending['names'], pending['groups_map'], pending['parties_map'],
            pending['cluster_info'], raw_votes=pending['raw_votes']
        )
        metrics['labels'] = pending['labels']
        metrics['names'] = pending['names']
        metrics['vote_window'] = (window_start, window_stop)
        results.append(metrics)

    compare_adjacent_window_clusterings(results)
    return results[-1] if results else None

if __name__ == "__main__":
    # Prefer `program.ini`, fall back to example if present
    cfg = 'program.ini' if os.path.exists('program.ini') else ('example_program.ini' if os.path.exists('example_program.ini') else None)
    if not cfg:
        print("No configuration file found. Create 'program.ini' or copy 'example_program.ini'. Exiting.")
        raise SystemExit(2)

    args = load_config(cfg)
    run_pipeline(args)