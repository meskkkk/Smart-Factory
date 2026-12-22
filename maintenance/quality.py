"""Quality check on the window feature table, before the model (Member 3).

The team's extractor already flags each window (valid_frac, keep, gravity_bad,
skipped). This file applies those flags plus a few checks of its own, and reports
what was dropped and why.

Rule: drop a window only when the DATA is wrong (missing samples, bad sensor,
missing values). Never drop it because the MACHINE looks unusual.
"""
import numpy as np

from features import MODEL_FEATURES

MIN_VALID_FRAC = 0.90       # at least 90 % of samples in the window were valid
MIN_ROWS = 450              # at least 450 raw rows (0.9 s at 500 Hz) in a 1 s window
RPM_RANGE = (50, 7000)      # outside = motor stopped or encoder error
CURRENT_MIN_A = 0.0         # negative current = calibration problem


def check_windows(table):
    """Return (clean_table, drop_report)."""
    reasons = {
        "extractor_not_kept": table.get("keep", 1) != 1,
        "gravity_bad": table.get("gravity_bad", 0) == 1,
        "skipped": table.get("skipped", 0) == 1,
        "low_valid_frac": table.get("valid_frac", 1.0) < MIN_VALID_FRAC,
        "too_few_rows": table.get("n_rows", MIN_ROWS) < MIN_ROWS,
        "missing_values": table[MODEL_FEATURES].isna().any(axis=1),
        "rpm_out_of_range": ~table["rpm_mean"].between(*RPM_RANGE),
        "negative_current": table["cur_mean_A"] < CURRENT_MIN_A,
    }
    drop = np.zeros(len(table), dtype=bool)
    report = {}
    for reason, mask in reasons.items():
        mask = np.asarray(mask, dtype=bool) & ~drop       # count each window once
        if mask.any():
            report[reason] = int(mask.sum())
        drop |= mask
    return table[~drop].reset_index(drop=True), report


def check_sessions(table, min_windows=20):
    """Sessions too short to judge (fewer than 20 usable windows)."""
    counts = table.groupby("session").size()
    return sorted(counts[counts < min_windows].index)
