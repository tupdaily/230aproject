# Gold–Recession Channel-Decomposition Analysis

STAT 230A final project, Spring 2026.
Andy Chen & Peter Choi.

## Research question

Does gold's recession response persist after we control for standard financial
channels (real rates, inflation expectations, the dollar, flight-to-safety,
credit stress), and does the channel mix through which it responds differ
between the 2008 Global Financial Crisis and the 2020 COVID recession?

## Setup

1. Install Python dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Get a FRED API key (free) from
   https://fred.stlouisfed.org/docs/api/api_key.html
   and export it:
   ```
   export FRED_API_KEY="your_key_here"
   ```

## Run order

```
python data_pipeline.py    # pull from FRED + Yahoo, save data/analysis_data.csv
python analysis.py         # fit all regressions, save results/*.csv
python visualize.py        # generate figures/*.png
```

After the scripts run, fill in the `\fillin{...}` placeholders in `report.tex`
using the numbers in `results/` and compile with:

```
pdflatex report.tex
```

## File layout

```
data_pipeline.py    pull + clean monthly data
analysis.py         sequential models, full interacted model, F-tests, diagnostics, robustness
visualize.py        all figures referenced in the paper
report.tex          LaTeX paper draft with placeholders
data/               raw + cleaned CSVs (created on first run)
results/            regression tables, F-tests, diagnostics (created on first run)
figures/            PNG figures (created on first run)
```
