"""Test script for the maintenance anomaly model (Member 3).

Alarm rule (Visual Guide): ALARM when at least 3 of the last 5 windows are above
the alarm line, so one noisy window cannot raise an alarm.

Checks
- Normal test sessions: windows in alarm <= 2 %, false alarms per hour <= 1.
- Each fault session: detected (alarm raised) and how fast.
"""
import numpy as np
import pandas as pd

from features import WINDOW_SECONDS

ALARM_WINDOW = 5
ALARM_COUNT = 3
TARGET_NORMAL_ALARM_SHARE = 0.02
TARGET_FALSE_ALARMS_PER_HOUR = 1.0
TARGET_DETECTION_RATE = 0.90


def alarm_from_flags(above_line):
    counts = pd.Series(above_line, dtype=float).rolling(ALARM_WINDOW, min_periods=1).sum()
    return (counts >= ALARM_COUNT).to_numpy()


def count_alarm_starts(alarm):
    alarm = np.asarray(alarm, dtype=bool)
    return int(np.sum(alarm & ~np.concatenate([[False], alarm[:-1]])))


def evaluate_sessions(scored):
    rows = []
    for session, part in scored.sort_values("block_index").groupby("session"):
        alarm = alarm_from_flags(part["above_line"].to_numpy())
        first = int(np.argmax(alarm)) if alarm.any() else None
        rows.append({
            "session": session,
            "condition": part["condition"].iloc[0],
            "minutes": round(len(part) * WINDOW_SECONDS / 60, 1),
            "alarm_share": float(alarm.mean()),
            "alarm_starts": count_alarm_starts(alarm),
            "detected": bool(alarm.any()),
            "delay_s": first * WINDOW_SECONDS if first is not None else np.nan,
            "mean_health": round(float(part["health_index"].mean()), 1),
            "outside_speed_share": round(float(part["outside_trained_speed"].mean()), 2),
        })
    per_session = pd.DataFrame(rows)
    normal = per_session[per_session.condition == "normal"]
    faults = per_session[per_session.condition != "normal"]
    hours = normal.minutes.sum() / 60
    summary = {
        "normal_test_minutes": float(normal.minutes.sum()),
        "normal_alarm_share": float(np.average(normal.alarm_share, weights=normal.minutes)) if len(normal) else np.nan,
        "false_alarms_per_hour": float(normal.alarm_starts.sum() / hours) if hours else np.nan,
        "fault_detection_rate": float(faults.detected.mean()) if len(faults) else np.nan,
        "median_delay_s": float(faults.delay_s.median()) if len(faults) else np.nan,
    }
    by_condition = per_session.groupby("condition").agg(
        sessions=("session", "count"),
        detected=("detected", "mean"),
        alarm_share=("alarm_share", "mean"),
        median_delay_s=("delay_s", "median"),
        mean_health=("mean_health", "mean"),
    ).round(2)
    return per_session, summary, by_condition


def passes_targets(summary):
    return {
        "normal alarms <= 2 % of windows": summary["normal_alarm_share"] <= TARGET_NORMAL_ALARM_SHARE,
        "false alarms <= 1 per hour": summary["false_alarms_per_hour"] <= TARGET_FALSE_ALARMS_PER_HOUR,
        "faults detected >= 90 %": summary["fault_detection_rate"] >= TARGET_DETECTION_RATE,
    }


def print_report(name, summary, by_condition, per_session):
    print(f"\n===== {name} =====")
    print(f"Normal test data: {summary['normal_test_minutes']:.1f} min")
    print(f"  windows in alarm:    {summary['normal_alarm_share']:.2%}   (target <= 2 %)")
    print(f"  false alarms / hour: {summary['false_alarms_per_hour']:.1f}   (target <= 1)")
    print(f"Fault sessions detected: {summary['fault_detection_rate']:.0%}   (target >= 90 %)")
    print(f"Median detection time:   {summary['median_delay_s']:.0f} s")
    print(by_condition.to_string())
    print(per_session[["session", "condition", "minutes", "detected", "delay_s",
                       "alarm_share", "mean_health", "outside_speed_share"]].to_string(index=False))
    for check, ok in passes_targets(summary).items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {check}")
    if summary["normal_test_minutes"] < 60:
        print("  Note: under 1 hour of normal test data, so the per-hour figure is rough.")
