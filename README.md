# Website Phishing - projekt statystyczny

Projekt analizuje zbiór UCI Website Phishing i porównuje modele klasyfikacji
wieloklasowej dla zmiennej `Result`.

## Uruchomienie

Całą analizę można odtworzyć jedną komendą:

```bash
uv run python scripts/run_all.py
```

Skrypt tworzy tabele w `outputs/tables`, wykresy w `outputs/figures` i, jeśli
`typst` jest dostępny, raport PDF w `outputs/report.pdf`.

Raport można skompilować osobno:

```bash
typst compile --root . report/main.typ outputs/report.pdf
```

## Główne pliki

- `PhishingData.arff` - lokalny zbiór danych.
- `src/phishing_project/` - kod ładowania danych, preprocessingu, modeli i metryk.
- `scripts/` - kolejne etapy analizy.
- `report/main.typ` - raport.
- `outputs/` - wygenerowane tabele, wykresy i PDF.
