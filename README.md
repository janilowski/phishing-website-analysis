# Website Phishing — projekt statystyczny

Projekt analizuje zbiór [UCI Website Phishing](https://archive.ics.uci.edu/dataset/379/website+phishing)
(1 353 obserwacje, 9 cech, 3 klasy) i porównuje dziesięć modeli klasyfikacji wieloklasowej
dla zmiennej `Result` (`-1` phishing · `0` podejrzana · `1` legit).

📄 **[Raport PDF](report.pdf)**

---

## Wyniki

### Porównanie modeli (cross-walidacja, macro F1)

Najlepszym modelem okazał się **Random Forest** (macro F1 = 0.847 na zbiorze testowym,
accuracy = 89.3 %).

![Porównanie modeli](assets/model_comparison.svg)

### Macierz pomyłek — Random Forest (zbiór testowy)

Klasa *suspicious* (0) jest najtrudniejsza — tylko 66.7 % recall, co odzwierciedla jej
małą liczność w danych (103 z 1 353 przykładów).

![Macierz pomyłek](assets/best_model_confusion_matrix.svg)

### Ważność cech — Random Forest

Cechy `SSLfinal_State`, `URL_of_Anchor` i `web_traffic` dominują, co sugeruje,
że bezpieczeństwo połączenia i struktura odnośników są najsilniejszymi sygnałami phishingu.

![Ważność cech](assets/tree_feature_importance.svg)

### Rozkłady cech według klasy

Widoczna separacja między klasami dla kluczowych cech potwierdza, że są one
rzeczywiście dyskryminujące.

![Rozkłady cech](assets/feature_distributions_by_class.svg)

---

## Uruchomienie

Całą analizę można odtworzyć jedną komendą:

```bash
uv run python scripts/run_all.py
```

Skrypt tworzy tabele w `outputs/tables`, wykresy w `outputs/figures` i, jeśli
`typst` jest dostępny, raport PDF w `outputs/report.pdf`.

Raport można skompilować osobno:

```bash
typst compile --root . report.typ outputs/report.pdf
```

## Główne pliki

| Ścieżka | Opis |
|---|---|
| `PhishingData.arff` | lokalny zbiór danych |
| `src/phishing_project/` | kod ładowania danych, preprocessingu, modeli i metryk |
| `scripts/` | kolejne etapy analizy |
| `report.typ` | źródło raportu (Typst) |
| `report.pdf` | skompilowany raport PDF |
| `outputs/` | wygenerowane tabele, wykresy i PDF (gitignored) |
| `assets/` | kluczowe wykresy dołączone do repo |
