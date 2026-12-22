"""Run ALL models, show every result in the terminal, save them, then pick one (Member 3).

What it does
1. Trains every model (7 single models + 4 combinations) on the normal sessions in train.csv.
2. Prints each model's full test report (test.csv) in the terminal.
3. Runs the rotation test (each normal session held out in turn) for every model.
4. Saves:
   models/<name>.joblib       every trained model
   results/all_models_report.md   full note: summary table + every report (open in any editor)
   results/summary.csv            the summary table (Excel / Sheets)
5. You choose: python run_all_models.py --use <name>
   copies models/<name>.joblib to anomaly_model.joblib (the file the dashboard loads).

Usage
  python run_all_models.py --train data/train.csv --test data/test.csv --data data/dataset.csv
  python run_all_models.py --use pca
"""
import argparse
import contextlib
import io
import shutil
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

from anomaly import COMBINED, METHODS, make_detector
from evaluate import evaluate_sessions, print_report
from features import load_feature_table
from quality import check_windows

warnings.filterwarnings("ignore")
MODELS_DIR, RESULTS_DIR = Path("models"), Path("results")

DESCRIPTIONS = {
    "isolation_forest": "random trees; how easily a window is isolated",
    "mahalanobis": "distance from normal using feature correlations",
    "lof": "local density compared with neighbours",
    "knn": "mean distance to the 10 nearest normal windows",
    "ocsvm": "smooth boundary around normal",
    "gmm": "likelihood under several normal clusters",
    "pca": "breaks the usual relations between features",
    "if_pca": "Isolation Forest OR PCA",
    "all_any": "all 7, alarm if any alarms",
    "all_vote": "all 7, alarm if the majority agrees",
    "all_average": "all 7, average health index above 50",
}


def short_results(per_session, summary):
    faults = per_session[per_session.condition != "normal"]
    load = faults[faults.condition == "fault_load"]
    loose = faults[faults.condition == "fault_loose_screw"]
    return {
        "normal_alarm_%": round(100 * summary["normal_alarm_share"], 1),
        "false_alarms_per_h": round(summary["false_alarms_per_hour"], 1),
        "load_caught": f"{int(load.detected.sum())}/{len(load)}",
        "loose_caught": f"{int(loose.detected.sum())}/{len(loose)}",
        "load_windows_in_alarm_%": round(100 * load.alarm_share.mean(), 0),
        "median_delay_s": summary["median_delay_s"],
    }


def rotation(method, data):
    normals = sorted(data.loc[data.condition == "normal", "session"].unique())
    rows = []
    for held in normals:
        train = data[data.session.isin([s for s in normals if s != held])]
        test = data[(data.session == held) | (data.condition != "normal")]
        per_session, summary, _ = evaluate_sessions(make_detector(method).fit(train).score(test))
        faults = per_session[per_session.condition != "normal"]
        rows.append({
            "normal": 100 * summary["normal_alarm_share"],
            "load": faults[faults.condition == "fault_load"].detected.mean(),
            "loose": faults[faults.condition == "fault_loose_screw"].detected.mean(),
        })
    r = pd.DataFrame(rows)
    return {
        "rot_normal_alarm_%_avg": round(r.normal.mean(), 1),
        "rot_normal_alarm_%_worst": round(r.normal.max(), 1),
        "rot_load_caught": f"{r.load.mean():.0%}",
        "rot_loose_caught": f"{r.loose.mean():.0%}",
    }


def run_all(args):
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    train, train_drop = check_windows(load_feature_table(args.train))
    test, test_drop = check_windows(load_feature_table(args.test))
    data = check_windows(load_feature_table(args.data))[0] if Path(args.data).exists() else None

    if (train.condition != "normal").any():
        raise SystemExit("ERROR: train has fault sessions. Are --train and --test swapped?")
    if (test.condition == "normal").all():
        raise SystemExit("ERROR: test has no fault sessions. Are --train and --test swapped?")

    header = (f"# All models – results\n\nRun: {datetime.now():%Y-%m-%d %H:%M}\n\n"
              f"Train: {args.train} – {len(train)} windows, {train.session.nunique()} normal sessions"
              f"{', dropped ' + str(train_drop) if train_drop else ''}\n\n"
              f"Test: {args.test} – {len(test)} windows, {test.session.nunique()} sessions"
              f"{', dropped ' + str(test_drop) if test_drop else ''}\n")
    print(header)

    summary_rows, reports = [], []
    for name in METHODS + list(COMBINED):
        detector = make_detector(name).fit(train)
        per_session, summary, by_condition = evaluate_sessions(detector.score(test))
        detector.save(MODELS_DIR / f"{name}.joblib")

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            print_report(f"{name} – {DESCRIPTIONS.get(name, '')}", summary, by_condition, per_session)
        report = buffer.getvalue()
        print(report)
        reports.append(report)

        row = {"model": name, **short_results(per_session, summary)}
        if data is not None:
            row.update(rotation(name, data))
        summary_rows.append(row)

    table = pd.DataFrame(summary_rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print("\n================ SUMMARY (all models) ================")
    print("Team split = test.csv. rot_ = each normal session held out in turn (fairer).")
    print(table.to_string(index=False))

    table.to_csv(RESULTS_DIR / "summary.csv", index=False)
    with open(RESULTS_DIR / "all_models_report.md", "w", encoding="utf-8") as note:
        note.write(header)
        note.write("\n## Summary\n\n")
        note.write("Team split = test.csv. `rot_` columns = each normal session held out in turn (fairer test).\n\n")
        note.write(table.to_markdown(index=False) if _has_tabulate() else "```\n" + table.to_string(index=False) + "\n```")
        note.write("\n\n## How to choose\n\n"
                   "1. Normal alarms first: avg <= 2 % and worst close to 2 % (no false alarms on another day).\n"
                   "2. Then the most faults caught (load and loose screw).\n"
                   "3. Then load windows in alarm % (how strongly and steadily it reacts).\n\n"
                   "Use it: `python run_all_models.py --use <model>`\n\n## My choice\n\n"
                   "Model: ______  Reason: ______________________\n\n## Full reports\n\n")
        for report in reports:
            note.write("```\n" + report.strip() + "\n```\n\n")
    print(f"\nSaved: {MODELS_DIR}/<model>.joblib, {RESULTS_DIR}/all_models_report.md, {RESULTS_DIR}/summary.csv")
    print("Choose one with:  python run_all_models.py --use <model>")


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def use(name):
    source = MODELS_DIR / f"{name}.joblib"
    if not source.exists():
        available = sorted(p.stem for p in MODELS_DIR.glob("*.joblib"))
        raise SystemExit(f"No saved model '{name}'. Run without --use first. Available: {available}")
    shutil.copy(source, "anomaly_model.joblib")
    print(f"anomaly_model.joblib is now the '{name}' model. The dashboard will load it.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="train.csv")
    parser.add_argument("--test", default="test.csv")
    parser.add_argument("--data", default="dataset.csv", help="all sessions, for the rotation test")
    parser.add_argument("--use", help="copy models/<name>.joblib to anomaly_model.joblib")
    args = parser.parse_args()
    if args.use:
        use(args.use)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
