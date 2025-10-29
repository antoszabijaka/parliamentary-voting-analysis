import pandas as pd

def save_results(labels, out_path, deputies_names=None, groups=None):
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
    groups : dict, optional
        Słownik mapujący nazwiska na grupy parlamentarne
    """

    # Remove .csv extension if present
    base_path = out_path.replace('.csv', '')
    
    if deputies_names is not None:
        df = pd.DataFrame({
            "deputy": deputies_names,
            "cluster": labels,
            "parliamentary_group": [groups.get(name, "N/A") for name in deputies_names] if groups else ["N/A"] * len(deputies_names)
        })
        
        from analysis import analyze_cluster_stats
        stats, percentages = analyze_cluster_stats(df)
        
        # Save main clustering results
        df.to_csv(f"{base_path}.csv", index=False)
        
        # Save detailed statistics
        stats.to_csv(f"{base_path}_stats.csv")
        percentages.round(1).to_csv(f"{base_path}_percentages.csv")
        
        print(f"\nZapisano wyniki:")
        print(f"- Główne wyniki: {base_path}.csv")
        print(f"- Statystyki szczegółowe: {base_path}_stats.csv")
        print(f"- Statystyki procentowe: {base_path}_percentages.csv")
    else:
        df = pd.DataFrame({
            "id": range(len(labels)),
            "cluster": labels
        })
    
    df.to_csv(out_path, index=False)
    print(f"Zapisano wyniki: {out_path}")
    
    return df