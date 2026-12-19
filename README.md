# Freight Rate Prediction

Predicts `posted_rate` (the price of a truck load, in $) for 12,000 Nov–Dec 2025 loads, plus a fixed
Lexington → Fort Wayne lane for every day of December 2025.

The model is LightGBM trained on **log rate per mile**. It uses distance, equipment, weight, weekday,
city coordinates, `quote_signal` and historical route/city prices. `market_index` was left out because its link to
price drifts over time and made the model consistently under-predict on later months (see `src/train.py`).
All checks use time-based splits: the model is trained on earlier months and tested on later ones, never shuffled.

## Setup

Tested with Python 3.14 (Windows / PowerShell shown). On macOS/Linux activate with `source venv/bin/activate`.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Data

Put the original files in `data/` with their original names (they are not in the repository):

```
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
data/december_chart_inputs.csv
```

## Run, in order

```powershell
# 1. Exploration (or open it in Jupyter and run all cells)
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

# 2. Baselines on the Jan-Aug train / Sep-Oct test split
python src/validate.py

# 3. LightGBM comparison, feature importances and 3-fold walk-forward check
python src/train.py

# 4. Retrain on all Jan-Oct data and write both prediction files
python src/predict.py

# 5. Check the output files and draw the December chart
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv

# 6. (Optional) Print every supporting figure quoted in the report (read-only, about 40 s)
python src/report_numbers.py
```

Step 4 writes `validation_predictions.csv` (`load_id,predicted_rate`) and fills the `predicted_rate` column of
`data/december_chart_inputs.csv`. Step 5 creates `scorer_results/candidate_december.png`.

## Project structure

```
notebooks/01_eda.ipynb   exploration, data-quality checks, key findings
src/data.py              loading, cleaning (same function for every file), outlier flag
src/features.py          features, incl. out-of-fold route/city price history
src/validate.py          time split, baselines, MAE / MAPE
src/train.py             LightGBM training, feature comparisons, walk-forward check
src/predict.py           final model and both prediction files
score.py                 provided scorer
report/                  report and chart
```

## Results

3-fold walk-forward check (train Jan–Jun → test Jul–Aug, Jan–Jul → Aug–Sep, Jan–Aug → Sep–Oct), averaged across folds.
"Outliers" are the ~1.4% of loads priced at more than 2.2× or less than 0.5× their route's normal rate per mile;
they look like data-entry errors.

| Model | MAE (all) | MAPE (all) | MAE (no outliers) | MAPE (no outliers) |
|---|---|---|---|---|
| Route baseline (route + equipment median $/mile × distance) | $146.13 | 6.30% | $94.18 | 4.00% |
| Final model (LightGBM, no `market_index`) | $112.24 | 5.02% | $60.01 | 2.73% |

## Limitations

- No Nov–Dec history in training, so holiday effects (e.g. Christmas week) can't be learned.
- About 12% of validation loads are on routes never seen in training; these use city/equipment-level fallbacks.
- August is harder to predict for every model tested (~5% MAPE), suggesting a market shift the features don't explain.