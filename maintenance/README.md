# Maintenance module (Member 3) – real data

Works on the team's window feature tables (one row per 1-second window):
`dataset.csv`, `train.csv` (normal sessions 8 and 13) and `test.csv` (normal session 7 + all fault sessions).

| File | What it does |
|---|---|
| `features.py` | Loads a feature table; lists the columns the model uses and why the others are left out. |
| `quality.py` | Drops windows with bad data (extractor flags, valid samples < 90 %, missing values, rpm out of range, negative current). |
| `anomaly.py` | Normal baseline **at the same rpm**, then one of 7 models (Isolation Forest, Mahalanobis, LOF, kNN, One-Class SVM, GMM, PCA) or the combined `if_pca`; alarm line; health index 0–100. |
| `evaluate.py` | 3-of-last-5 alarm rule; alarms on normal data, fault sessions detected, detection time. |
| `diagnose.py` | Likely cause (extra load / looseness / imbalance), evidence line for the AI assistant, `LiveMonitor` for the dashboard. |
| `train.py` | Trains one model (default `if_pca`), prints its test report, saves it. Stops with an error if train/test look swapped. |
| `compare_models.py` | Compares all models on the team split and with each normal session held out in turn; writes `model_comparison.csv`. |
| `train_report.txt` | Output of the last run. |

## Run

```
pip install numpy pandas scikit-learn joblib
python compare_models.py --data dataset.csv --train train.csv --test test.csv   # compare all models
python train.py --train train.csv --test test.csv                               # train + save if_pca
python train.py --method isolation_forest                                       # or another model
```

## Results on the real data

Rotation = each normal session held out in turn (the fairer test). See `model_comparison.csv`.

| Model | Normal windows in alarm (avg / worst) | Load caught | Loose screw caught |
|---|---|---|---|
| **IF + PCA (saved)** | **0.8 % / 2.5 %** | 100 % (80 % of windows) | **48 %** |
| Isolation Forest | 0 % / 0 % | 100 % (15 % of windows, slow) | 37 % |
| PCA | 0.8 % / 2.5 % | 100 % (77 % of windows) | 19 % |
| Mahalanobis | 5.1 % / 10.3 % | 100 % | 37 % |
| kNN | 5.9 % / 16.9 % | 100 % | 44 % |
| LOF | 7.6 % / 22.2 % | 100 % | 33 % |
| GMM | 26 % / 77 % | 100 % | 70 % |
| One-Class SVM | 55 % / 99.5 % | 100 % | 100 % (alarms on almost everything) |

## Known limits (say these in the report)

- Only **3 normal sessions (~21 min)**. Normal sessions differ from each other about as much as the loose screw differs from normal, so the loose screw cannot yet be detected reliably without false alarms on another day's normal data.
- 5 minutes of normal test data: the false-alarms-per-hour figure is very rough.
- `motor_temp_C` is not used: it follows the room and time of day. A room sensor (DHT22) would allow `temp_rise`.
- Results change noticeably with small changes in the data, so re-run `train.py` whenever new recordings arrive.

## Next recordings that would help most

1. 8–10 more normal sessions on different days, including after re-mounting the rig.
2. Fixed sensor mounting (orientation changes between sessions add normal variation).
3. A stronger, clearly staged loose-screw fault, plus imbalance sessions with 1 g / 2 g / 4 g weights.
4. Room temperature logged alongside the motor temperature.
5. Confirm which MPU6050 axis points along the shaft (`SHAFT_AXIS` in `diagnose.py`).
