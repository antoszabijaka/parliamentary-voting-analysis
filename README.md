# Parliamentary Voting Network Analysis

Polski pipeline do analizy głosowań parlamentarnych. Projekt wczytuje macierz
głosowań posłów, usuwa lub uzupełnia brakujące głosy, tworzy reprezentację
PCA albo autoenkodera, wykonuje klastrowanie hierarchiczne lub Leiden i zapisuje
wyniki, metryki, wykresy oraz raporty tekstowe.

## 1. Zakres funkcjonalności

- wczytywanie macierzy głosowań z pliku CSV,
- filtrowanie posłów według minimalnego udziału w głosowaniach,
- obsługa braków: uzupełnianie średnią, zero albo odrzucanie kolumn,
- filtrowanie cech o małym zróżnicowaniu,
- skalowanie cech przez `StandardScaler`,
- redukcja wymiaru przez PCA albo osadzenie PyTorch autoenkoderem,
- klastrowanie hierarchiczne i klastrowanie grafowe Leiden,
- podział analizy na okna liczone według numerów głosowań albo dat,
- porównanie kolejnych okien za pomocą Adjusted Rand Index,
- metryki zgodności grup, Rae fractionalization i ARI względem partii,
- eksport wyników do CSV, JSON, GEXF/GraphML, PNG i tekstu.

## 2. Struktura projektu

| Plik/moduł | Odpowiedzialność |
|---|---|
| `program.py` | Główny pipeline, konfiguracja INI, okna analizy i orkiestracja wyników |
| `data_loading.py` | Wczytanie CSV i metadanych posłów oraz dat głosowań z JSON |
| `preprocessing.py` | Braki danych, filtrowanie cech, skalowanie i PCA |
| `autoencoder.py` | Sieć autoenkodera i generowanie osadzenia latentnego |
| `clustering.py` | Klastrowanie hierarchiczne i Leiden oraz budowa grafu podobieństwa |
| `analysis.py` | Silhouette, Hix agreement, Rae index i statystyki klastra |
| `visualization.py` | Projekcje 2D, dendrogramy i tekstowe raporty |
| `utils.py` | Zapis wyników, metryk i grafów |
| `run_experiments.py` | Uruchamianie siatek eksperymentów i agregacja wyników |
| `analysis_utils.py` | Statystyki eksperymentów, wykresy, tabele LaTeX i raporty |
| `example_program.ini` | Przykładowa konfiguracja pojedynczego uruchomienia |
| `example_experiments.ini` | Przykładowa konfiguracja siatki eksperymentów |
| `tests/` | Testy jednostkowe i integracyjne lekkich elementów projektu |

## 3. Instalacja

Wymagane jest Python 3. Zależności są zdefiniowane w `requirements.txt`.

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Zależności

- NumPy i pandas — macierze danych i tabele,
- scikit-learn — PCA, skalowanie i metryki,
- PyTorch — autoenkoder,
- python-igraph i leidenalg — graf i klastrowanie Leiden,
- SciPy — klastrowanie hierarchiczne i dendrogramy,
- Matplotlib i seaborn — wizualizacje,
- UMAP — opcjonalna projekcja 2D,
- pytest — testy.

## 4. Format danych wejściowych

Podstawowy plik wejściowy jest CSV i musi mieć trzy rodzaje kolumn:

```text
identyfikator_posła, grupa_parlamentarna, partycja, glosowanie_1, ..., glosowanie_n
```

Pierwsza kolumna musi zawierać nazwę albo identyfikator posła. Druga to grupa
parlamentarna. Opcjonalna trzecia kolumna jest rozpoznawana jako partia, jeżeli
jej nazwa zawiera jedno z słów: `party`, `partia`, `partido` albo
`partido político`.

Pozostałe kolumny są traktowane jako głosy. Dopuszczalne są liczby, wartości
tekstowe oraz brakujące wartości. `_vote_category` normalizuje m.in. `sí`, `si`,
`yes`, `tak`, `no`, `nie` oraz wartości `1`, `-1` i `0`.

Przykład:

```csv
deputy,parliamentary_group,party,vote_001,vote_002,vote_003
Jan Kowalski,Group A,Party X,1,-1,
Anna Nowak,Group A,Party X,-1,-1,1
Piotr Zielinski,Group B,Party Y,1,,1
```

Domyślna ścieżka konfiguracji to `data/voting_vectors_numeric.csv`. W
`.gitignore` katalogi `data/` i `json_data/` są wyłączone z kontroli wersji.

### Metadane i daty

Przy analizie opartej na dniach projekt szuka katalogu `json_data/`
współrzędnego z katalogiem wejściowego CSV:

- dla `input = data/votes.csv` szuka `json_data/`,
- oczekuje plików z nazwami typu `sesion1votacion1.json`,
- z każdego JSON odczytuje datę głosowania i dopasowuje ją do kolumny CSV.

## 5. Uruchomienie analizy

Najprostszy sposób:

```powershell
Copy-Item example_program.ini program.ini
python program.py
```

Jeżeli `program.ini` nie istnieje, `program.py` użyje `example_program.ini`.
Program kończy się kodem `2`, gdy żadnego pliku konfiguracji nie ma.

### Konfiguracja `[program]`

Wartości mogą być liczbami, tekstem, wartościami logicznymi, a listy mogą być
rozdzielane przecinkiem lub średnikiem.

| Parametr | Domyślnie | Znaczenie |
|---|---:|---|
| `input` | `data/voting_vectors_numeric.csv` | Ścieżka do wejściowego CSV |
| `out` | `results/clusters.csv` | Ścieżka bazowa wyników |
| `statistics_level` | `both` | Poziom statystyk: `group`, `party` albo `both` |
| `min_participation` | `None` | Minimalny udział posła w analizowanych głosowaniach |
| `vote_start` | `1` | Początek zakresu numerowanego od 1 |
| `vote_stop` | `None` | Koniec zakresu; `None` oznacza koniec CSV |
| `vote_window` | `None` | Liczba głosowań w jednym oknie |
| `vote_step` | `1` | Przesunięcie kolejnego okna |
| `date_based` | `True` | Użycie dat zamiast przesuwnego zakresu głosowań |
| `date_window_days` | `365` | Szerokość okna kalendarzowego |
| `date_step_days` | `365` | Krok okna kalendarzowego |
| `method` | `leiden` | `leiden` albo `hierarchical` |
| `embed_method` | `pca` | `pca` albo `autoencoder` |
| `embed_size` | `16` | Liczba składowych PCA lub wymiar latentny |
| `embed_epochs` | `100` | Liczba epok autoenkodera |
| `embed_batch_size` | `32` | Rozmiar batcha autoenkodera |
| `scale` | `False` | Skalowanie `StandardScaler` przed embeddingiem |
| `min_feature_std` | `0.01` | Usuwanie cech poniżej tego odchylenia |
| `absence` | `mean` | `mean`, `zero` albo `ignore` |
| `seed` | `123` | Ziarno losowe |
| `n_clusters` | `5` | Maksymalna liczba klastrów dla metod hierarchicznych |
| `linkage` | `ward` | Metoda linkage |
| `distance_metric` | `euclidean` | Metryka odległości |
| `plot_dendrogram` | `True` | Generowanie dendrogramu |
| `resolution` | `1.4` | Rozdzielczość Leiden; może być listą |
| `similarity` | `cosine` | Metryka podobieństwa grafu |
| `threshold` | `0.5` | Minimalne podobieństwo wymagane do krawędzi |
| `viz_method` | `pca` | `pca`, `tsne` albo `umap` |
| `viz_n_neighbors` | `15` | Parametr UMAP |
| `viz_min_dist` | `0.1` | Parametr UMAP |
| `viz_perplexity` | `30.0` | Parametr t-SNE |

Przykładowa konfiguracja znajduje się w `example_program.ini`.

## 6. Kolejność przetwarzania

```text
CSV + metadane
  -> wybór zakresu głosowań lub okna dat
  -> filtr posłów według participation
  -> obsługa braków i usunięcie kolumn samych NaN
  -> filtr cech o małej wariancji
  -> opcjonalne skalowanie
  -> PCA lub autoenkoder
  -> klastrowanie Leiden albo hierarchiczne
  -> metryki i statystyki grup
  -> eksport CSV/JSON/wizualizacji/grafu
```

### Obsługa braków

- `mean` — usuwa kolumny wypełnione samymi `NaN`, a pozostałe braki uzupełnia
  średnią kolumny.
- `zero` — usuwa kolumny samych `NaN`, a pozostałe braki zastępuje zerem.
- `ignore` — usuwa kolumny z więcej niż 30% braków, potem uzupełnia pozostałe
  braki średnią.

Strategię `ignore` należy interpretować jako strategię odrzucania cech o dużym
udziale braków, a nie jako zaawansowaną imputację.

### PCA i autoenkoder

PCA działa, gdy `embed_method = pca`. Gdy `embed_size` jest dodatnia i jest
mniejsza od liczby cech, zachowuje tyle składowych. Wartość `0` lub ujemna
zostawia domyślną liczbę składowych PCA.

Autoenkoder posiada:

- dropout 0.4,
- liniową warstwę wejściową do wymiaru latentnego,
- aktywację `tanh`,
- liniowy dekoder,
- stratę MSE,
- optymalizację Adam,
- 15% danych walidacyjnych,
- early stopping po 10 epokach bez poprawy.

## 7. Metody klastrowania

### Klastrowanie hierarchiczne

`cluster_hierarchical()` wywołuje `scipy.cluster.hierarchy.linkage`, a potem
przekształca podział na dokładnie `n_clusters` klastrów przez `fcluster`.

Jeżeli wybrano `ward`, metryka musi być `euclidean`. Zapisuje się macierz
linkage i dendrogram.

### Leiden

Leiden buduje graf posłów:

- wierzchołki reprezentują posłów,
- krawędź jest tworzona, gdy podobieństwo cosinusowe przekracza `threshold`,
- waga krawędzi jest wartością podobieństwa,
- wynikowe partycje są obliczane przez
  `RBConfigurationVertexPartition`.

Jeżeli `resolution` jest listą, pipeline zapisuje osobne wyniki dla każdej
wartości i wybiera ostatnią rozdzielczość jako podstawowy zestaw etykiet
zapisywany do CSV.

## 8. Metryki

### Silhouette

Liczone w przestrzeni embeddingów z metryką cosinusową. Zwraca `None`, gdy
algorytm znalazł mniej niż dwa klastry.

### Adjusted Rand Index

Porównuje przypisanie posłów do klastrów z przypisaniem do partii albo grup,
zależnie od przekazanego słownika. Jest też używany do porównania sąsiednich
okien głosowań.

### Hix agreement index

Dla każdej grupy i każdego głosowania porównuje liczebności głosów za, przeciw
i trzeciej kategorii obejmującej brak/niemożność zaklasyfikowania. Formula:

```text
(maximum - (total - maximum) / 2) / total
```

Wartość średnia dla grupy jest średnią po głosowaniach. Wartość dodatnia
oznacza większą jednomyślność głosu, ale indeks powinien być interpretowany
wspólnie z wielkością grupy i liczbą ważnych głosowań.

### Rae fractionalization

Dla grupy `g`:

```text
F_g = 1 - sum(p_k^2)
```

gdzie `p_k` oznacza udział członków grupy przypisanych do klastra `k`.
Wynik `0` oznacza jedną homogeniczną partycję; większa wartość oznacza większe
rozproszenie członków po klastrach.

Posłowie bez mapowania grupy albo partii są przypisywani do etykiety `N/A`.

## 9. Pliki wynikowe

Dla `out = results/clusters.csv` typowe pliki to:

| Plik | Zawartość |
|---|---|
| `clusters.csv` | Posel, klaster, grupa parlamentarna i partia |
| `clusters_metrics.json` | Silhouette, liczba klasów, ARI, Rae i agreement |
| `clusters_stats.csv` | Liczność grup w każdym klastrze |
| `clusters_percentages.csv` | Procentowy udział grup w klastrach |
| `clusters_group_stats.csv` | Liczność klastrów w każdej grupie |
| `clusters_group_percentages.csv` | Procentowy rozkład klastrów w grupach |
| `_party_stats.csv` itd. | Analogiczne statystyki dla partii |
| `graph.gexf` / `.graphml` | Graf posłów dla Leiden |
| `plots/*.png` | Wizualizacje 2D i dendrogramy |
| `*_dendrogram.txt` | Tekstowy zapis dendrogramu |
| `leiden_resolutions_leiden.txt` | Podsumowanie wielu rozdzielczości Leiden |
| `*_linkage.csv` | Macierz linkage dla klastrowania hierarchicznego |

Nazwy okien typu `clusters_w101_201.csv` powstają, gdy uruchamiane jest wiele
okien głosowań.

## 10. Eksperymenty

Wywołanie:

```powershell
Copy-Item example_experiments.ini experiments.ini
python run_experiments.py
```

`run_experiments.py` buduje kombinacje reprezentacji, metod klastrowania,
parametrów i strategii braków. Wyniki są zapisywane między innymi do:

- `experiment_results/experiment_<timestamp>/`,
- `experiment_results.csv`,
- `experiment_plots/`,
- tabel i raportów podsumowujących generowanych przez `analysis_utils.py`.

Skrypt odczytuje sekcję `[parameter_space]` z `experiments.ini`, gdy taki plik
istnieje. Przykładowa konfiguracja jest dostępna w
`example_experiments.ini`.

## 11. Testy

Uruchom wszystkie testy:

```powershell
python -m pytest -q
```

Uruchomienie pojedynczego modułu:

```powershell
python -m pytest tests/test_analysis.py -q
```

Testy obejmują konfigurację, okna głosowań, metryki, eksport tekstowy dendrogramu,
autoenkoder i agregację eksperymentów.

## 12. Typowe problemy

### Brak pliku wejściowego

Sprawdź parametr `input` i uruchom skrypt z katalogu głównego repozytorium.
W systemie Windows pomocne są ścieżki bezwzględne lub bezpiecznie cytowane
ścieżki z ukośnikami odwrotnymi.

### Brak danych dla okien kalendarzowych

Gdy `date_based = true`, pipeline musi znaleźć datowane pliki JSON.
Zgodnie z `build_date_windows()` nazwy i struktura JSON muszą zawierać datę
głosowania oraz numerację sesji i głosowania.

### Zbyt mało klastrów

Sprawdź `threshold`, `resolution`, liczbę braków i liczbę posłów. Silhouette
jest niedostępny dla mniej niż dwóch klastrów.

### UMAP lub biblioteki grafowe

Wizualizacja UMAP działa tylko po zainstalowaniu `umap-learn`. Leiden wymaga
`python-igraph` i `leidenalg`, które są wymienione w `requirements.txt`.

## 13. Zależności między modułami

```text
program.py
├── data_loading.py
├── preprocessing.py
├── autoencoder.py
├── clustering.py
│   └── utils.py
├── analysis.py
├── visualization.py
└── utils.py

run_experiments.py
├── program.py
└── analysis_utils.py
```
