# Raport: Analiza Sieci Parlamentarnych

## 1. Opis Projektu

Projekt służy do analizy wzorców głosowań parlamentarzystów poprzez wykorzystanie technik klastrowania. Głównym celem jest grupowanie posłów na podstawie ich zachowań podczas głosowań.

## 2. Główne Funkcjonalności

1. Wczytywanie i przetwarzanie danych
   - Obsługa plików CSV i NPY
   - Filtrowanie posłów na podstawie frekwencji
   - Obsługa nieobecności w głosowaniach

2. Metody redukcji wymiarowości:
   - PCA (Principal Component Analysis)
   - Autoencoder (wykorzystujący PyTorch)

3. Metody klastrowania:
   - Algorytm Leiden

4. Analiza wyników:
   - Obliczanie metryk jakości (Silhouette score)
   - Szczegółowa analiza statystyczna klastrów
   - Wizualizacja wyników

## 3. Wymagania Systemowe

Podstawowe biblioteki:
```
numpy
scikit-learn
pandas
python-igraph
leidenalg
scipy
matplotlib
seaborn
```

Opcjonalne (dla autoencodera):
```
torch
```

## 4. Sposób Użycia

### Podstawowe Uruchomienie (konfiguracja przez INI)

Program nie korzysta z parsowania argumentów w linii komend — konfiguracja przekazywana jest wyłącznie przez plik INI.

1. Skopiuj `example_program.ini` do `program.ini` i edytuj wartości (np. `input`, `out`, `embed_size`, `embed_method`).
2. Uruchom:

```powershell
python program.py
```

Plik `program.ini` powinien zawierać sekcję `[program]` z kluczami odpowiadającymi parametrom (np. `embed_size`, `scale = true`).

### Konfiguracja przez plik INI

Zamiast długiej listy argumentów CLI można przygotować plik `.ini` z sekcją `[program]` i uruchomić program podając ścieżkę do pliku konfiguracyjnego:

```powershell
python program.py --config example_program.ini
```

W pliku INI używaj nazw parametrów odpowiadających argumentom CLI (z podkreśleniami zamiast myślników), np. `embed_size`, `embed_method`, `scale = true`.


### Przykłady Zaawansowanych Konfiguracji

1. Klastrowanie z filtrowaniem posłów o niskiej frekwencji:
```powershell
python project.py votings_numerical.csv --min-participation 0.5 --n_clusters 10 --scale
```

2. Użycie autoencodera zamiast PCA:
```powershell
python project.py votings_numerical.csv --embed-method autoencoder --embed-epochs 100 --scale
```

3. Klastrowanie algorytmem Leiden:
```powershell
python project.py votings_numerical.csv --method leiden --resolution 1.0 --similarity cosine --threshold 0.5
```

## 5. Parametry Konfiguracyjne

### Ogólne Parametry
- `input`: ścieżka do pliku wejściowego (.csv lub .npy)
- `--out`: nazwa pliku wyjściowego (domyślnie: clusters.csv)
- `--min-participation`: minimalny próg uczestnictwa w głosowaniach (0.0-1.0)
- `--method`: metoda klastrowania ('hierarchical' lub 'leiden')
- `--scale`: włączenie standaryzacji danych
- `--seed`: ziarno losowości

### Parametry Redukcji Wymiarowości
- `--embed-method`: metoda tworzenia reprezentacji ('pca' lub 'autoencoder')
- `--pca`: liczba wymiarów po redukcji (0 = brak redukcji)
- `--embed-epochs`: liczba epok dla autoencodera
- `--embed-batch-size`: rozmiar batcha dla autoencodera

### Parametry klastrowania hierarchicznego
- `--n_clusters`: liczba klastrów
- `--linkage`: metoda łączenia klastrów
- `--distance-metric`: metryka odległości

### Parametry Leiden
- `--resolution`: parametr rozdzielczości
- `--similarity`: miara podobieństwa ('cosine' lub 'correlation')
- `--threshold`: próg podobieństwa dla krawędzi grafu

## 6. Pliki Wyjściowe

1. clusters.csv: główny plik z wynikami klastrowania
2. `clusters_stats.csv`: szczegółowe statystyki klastrów
3. `clusters_percentages.csv`: procentowy udział grup w klastrach
4. clusters_visualization.png: wizualizacja klastrów w przestrzeni 2D

## 7. Automatyzacja Eksperymentów

Przykłady skryptów do automatyzacji różnych eksperymentów:

### Uruchomienie metod klastrowania
```powershell
# Leiden
python project.py votings_numerical.csv --method leiden --resolution 1.0 --scale --out leiden_results.csv

# Hierarchical
python project.py votings_numerical.csv --method hierarchical --n_clusters 8 --scale --out hierarchical_results.csv
```

### Analiza Wpływu Liczby Klastrów
```powershell
foreach ($n in 5,8,10,12,15) {
    python project.py votings_numerical.csv --n_clusters $n --scale --out "clusters_k${n}.csv"
}
```

Możesz też zdefiniować przestrzeń parametrów w pliku `experiments.ini` i uruchomić `run_experiments.py`, aby automatycznie wykonać zestaw eksperymentów.


### Eksperyment z Różnymi Progami Uczestnictwa
```powershell
foreach ($threshold in 0.3,0.4,0.5,0.6,0.7) {
    python project.py votings_numerical.csv --min-participation $threshold --n_clusters 8 --scale --out "clusters_participation${threshold}.csv"
}
```

## 8. Dobre Praktyki

1. Zawsze używaj parametru `--scale` dla lepszych wyników klastrowania
2. Rozpocznij od klastrowania hierarchicznego z 8-10 klastrami
3. Eksperymentuj z różnymi progami uczestnictwa (0.4-0.6)
4. Używaj autoencodera dla bardziej złożonych wzorców głosowań
5. Zawsze sprawdzaj wyniki wizualne i metryki jakości
6. Zapisuj wyniki każdego eksperymentu z unikalnymi nazwami plików

## 9. Analiza Wyników

Program automatycznie generuje szczegółową analizę statystyczną, która zawiera:
- Rozkład grup parlamentarnych w klastrach
- Dominujące grupy w każdym klastrze
- Statystyki rozproszenia grup
- Homogeniczność klastrów
- Metryki jakości klastrowania

## 10. Rozwiązywanie Problemów

   - Użyj mniejszej liczby wymiarów PCA
   - Zmniejsz liczbę wymiarów PCA

2. Problemy z pamięcią:
   - Zmniejsz liczbę wymiarów PCA
   - Użyj mniejszego batch size dla autoencodera

3. Słabe wyniki klastrowania:
   - Zwiększ próg uczestnictwa
   - Eksperymentuj z różną liczbą klastrów
   - Wypróbuj inne metody embedowania