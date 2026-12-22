"""Compare all anomaly models fairly on the real data (Member 3).

Two tests, the same for every model:
1. Team split: train.csv (normal 8 + 13) -> test.csv (normal 7 + all faults).
2. Rotation: each normal session is held out in turn (train on the other two),
   faults always in test. Shows how a model copes with a normal session from
   another day, which matters more than one lucky split.

Usage: python compare_models.py --data dataset.csv --train train.csv --test test.csv
"""
import argparse
import warnings

import numpy as np
import pandas as pd

from anomaly import COMBINED, METHODS, make_detector
from evaluate import evaluate_sessions
from features import load_feature_table
from quality import check_windows

warnings.filterwarnings("ignore")


def run(method, train, test):
    detector = make_detector(method).fit(train[train.condition == "normal"])
    per_session, summary, _ = evaluate_sessions(detector.score(test))
    faults = per_session[per_session.condition != "normal"]
    return {
        "normal_alarm_%": 100 * summary["normal_alarm_share"],
        "load_caught": faults[faults.condition == "fault_load"].detected.mean(),
        "loose_caught": faults[faults.condition == "fault_loose_screw"].detected.mean(),
        "load_alarm_%": 100 * faults[faults.condition == "fault_load"].alarm_share.mean(),
        "load_health": faults[faults.condition == "fault_load"].mean_health.mean(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset.csv")
    parser.add_argument("--train", default="train.csv")
    parser.add_argument("--test", default="test.csv")
    args = parser.parse_args()

    train = check_windows(load_feature_table(args.train))[0]
    test = check_windows(load_feature_table(args.test))[0]
    data = check_windows(load_feature_table(args.data))[0]
    normals = sorted(data.loc[data.condition == "normal", "session"].unique())

    rows = []
    for method in METHODS + list(COMBINED):
        split = run(method, train, test)
        rotation = [run(method, data[data.session.isin([s for s in normals if s != held])],
                        data[(data.session == held) | (data.condition != "normal")])
                    for held in normals]
        rot = pd.DataFrame(rotation)
        rows.append({
            "model": method,
            "split: normal alarm %": round(split["normal_alarm_%"], 1),
            "split: load": f"{split['load_caught']:.0%}",
            "split: loose": f"{split['loose_caught']:.0%}",
            "rotation: normal alarm % (avg)": round(rot["normal_alarm_%"].mean(), 1),
            "rotation: normal alarm % (worst)": round(rot["normal_alarm_%"].max(), 1),
            "rotation: load": f"{rot['load_caught'].mean():.0%}",
            "rotation: loose": f"{rot['loose_caught'].mean():.0%}",
            "load windows in alarm %": round(rot["load_alarm_%"].mean(), 0),
        })
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(table.to_string(index=False))
    table.to_csv("model_comparison.csv", index=False)
    print("\nSaved model_comparison.csv")


if __name__ == "__main__":
    main()
