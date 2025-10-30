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

    base_path = out_path.replace('.csv', '')
    
    if deputies_names is not None:
        df = pd.DataFrame({
            "deputy": deputies_names,
            "cluster": labels,
            "parliamentary_group": [groups.get(name, "N/A") for name in deputies_names] if groups else ["N/A"] * len(deputies_names)
        })
        
        # Statystyki: klaster -> grupy
        stats = df.groupby(['cluster', 'parliamentary_group']).size().unstack(fill_value=0).sort_index()
        percentages = stats.div(stats.sum(axis=1), axis=0) * 100.0

        # Statystyki: grupa -> klastry (perspektywa grupy)
        group_stats = df.groupby(['parliamentary_group', 'cluster']).size().unstack(fill_value=0).sort_index()
        group_percentages = group_stats.div(group_stats.sum(axis=1), axis=0) * 100.0
        
        # Save główne wyniki
        df.to_csv(f"{base_path}.csv", index=False)
        # Save statystyki z perspektywy klastra
        stats.to_csv(f"{base_path}_stats.csv")
        percentages.round(1).to_csv(f"{base_path}_percentages.csv")
        # Save statystyki z perspektywy grupy
        group_stats.to_csv(f"{base_path}_group_stats.csv")
        group_percentages.round(1).to_csv(f"{base_path}_group_percentages.csv")
        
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