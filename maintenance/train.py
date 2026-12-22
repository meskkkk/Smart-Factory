"""Train and test the maintenance anomaly model on the real feature tables (Member 3).

Uses the team's split: train.csv = normal training sessions, test.csv = held-out
normal session(s) + all fault sessions. Trains the chosen model, prints its test
report and saves it. To compare ALL models, run compare_models.py.

Usage
  python train.py --train train.csv --test test.csv              # default: if_pca
  python train.py --method isolation_forest                      # or any name in anomaly.METHODS
"""
import argparse

from anomaly import COMBINED, METHODS, make_detector
from evaluate import evaluate_sessions, print_report
from features import load_feature_table
from quality import check_sessions, check_windows


def load_clean(path, name):
    table, report = check_windows(load_feature_table(path))
    print(f"{name}: {len(table)} windows kept, {table.session.nunique()} sessions"
          + (f", dropped {report}" if report else ", nothing dropped"))
    short = check_sessions(table)
    if short:
        print(f"  sessions with under 20 usable windows: {short}")
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="train.csv")
    parser.add_argument("--test", default="test.csv")
    parser.add_argument("--method", default="if_pca", choices=METHODS + list(COMBINED))
    parser.add_argument("--model-out", default="anomaly_model.joblib")
    args = parser.parse_args()

    train = load_clean(args.train, "train")
    test = load_clean(args.test, "test")
    normal_train = train[train.condition == "normal"]
    if len(normal_train) < len(train):
        raise SystemExit(f"ERROR: train has {len(train) - len(normal_train)} fault windows. "
                         "Are --train and --test swapped?")

    if train.session.isin(test.session).any():
        raise SystemExit("ERROR: the same session is in train and test. Check the files.")
    if (test.condition != "normal").sum() == 0:
        raise SystemExit("ERROR: test has no fault sessions. Are --train and --test swapped?")

    detector = make_detector(args.method).fit(normal_train)
    per_session, summary, by_condition = evaluate_sessions(detector.score(test))
    print_report(args.method, summary, by_condition, per_session)
    detector.save(args.model_out)
    print(f"\nSaved {args.method} model to {args.model_out}")


if __name__ == "__main__":
    main()
