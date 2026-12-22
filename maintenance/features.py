"""Feature table for the maintenance model (Member 3).

The team's extractor already turns raw readings into one row per 1-second window
(dataset.csv, train.csv, test.csv). This file loads that table and defines which
columns the model uses.

Column names are the team's names, used everywhere in this module:
  session, condition, label, window_id, t_start_us, rpm_mean, rpm_std,
  {x,y,z}_rms, _peak, _kurt, _crest, _1x, _2x, _mean,
  cur_mean_A, cur_std_A, motor_temp_C, g_mag, orient_dev_g,
  valid_frac, keep, gravity_bad, skipped
"""
import pandas as pd

WINDOW_SECONDS = 1.0
META_COLUMNS = ["session", "condition", "label", "window_id", "t_start_us"]

# Columns the anomaly model compares with normal (at the same rpm).
MODEL_FEATURES = [
    "x_rms", "y_rms", "z_rms",          # overall vibration per axis
    "x_kurt", "y_kurt", "z_kurt",       # spikiness per axis
    "x_1x", "y_1x", "z_1x",             # vibration at shaft speed (imbalance)
    "x_2x", "y_2x", "z_2x",             # vibration at 2x shaft speed (looseness / misalignment)
    "cur_mean_A", "cur_std_A",          # motor current (extra load / friction)
    "rpm_std",                          # speed steadiness
]

# Columns deliberately NOT used by the model:
NOT_USED = {
    "motor_temp_C": "follows room temperature and time of day; no room sensor to correct it yet",
    "x_mean": "sensor orientation, changes when the rig is re-mounted",
    "y_mean": "sensor orientation", "z_mean": "sensor orientation",
    "g_mag": "orientation / calibration check, not machine health",
    "orient_dev_g": "orientation check, not machine health",
    "x_peak": "repeats rms and kurtosis", "y_peak": "repeats rms and kurtosis", "z_peak": "repeats rms and kurtosis",
    "x_crest": "repeats rms and kurtosis", "y_crest": "repeats rms and kurtosis", "z_crest": "repeats rms and kurtosis",
}


def load_feature_table(path):
    """Read a window feature CSV and sort each session by time."""
    table = pd.read_csv(path)
    table = table.sort_values(["session", "t_start_us"]).reset_index(drop=True)
    table["block_index"] = table.groupby("session").cumcount()
    return table
