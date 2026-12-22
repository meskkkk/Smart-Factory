"""Diagnosis and live status for the interface (Member 3).

- diagnose(): likely cause from how features compare with normal AT THE SAME RPM:
  current high -> extra load or friction; 2x / shaft-axis vibration high -> looseness
  or misalignment; 1x radial high -> imbalance.
- evidence_line(): one line for the AI assistant, e.g.
  "health index 76/100 (developing); likely extra load or friction; motor current 1.5x normal"
  The assistant explains it and finds repair steps. It never decides the alarm.
- LiveMonitor: feed it one feature window per second; it returns a status dict.

The diagnosis is a HYPOTHESIS to check, not a proven cause.
"""
from collections import deque

import numpy as np
import pandas as pd

from anomaly import health_band
from evaluate import ALARM_COUNT, ALARM_WINDOW

SHAFT_AXIS = "z"                 # TBD: confirm which MPU6050 axis points along the shaft
RADIAL_AXES = [a for a in "xyz" if a != SHAFT_AXIS]

UNUSUAL_SPREADS = 3.0            # a feature counts as high when it is >= 3 normal spreads above normal
DIAGNOSIS_WINDOWS = 5            # diagnose from the average of the last 5 windows (less noise)
FRESH_SECONDS = 3.0              # no new window for longer than this -> "unknown"

RATIO_COLUMNS = ["cur_mean_A"] + [f"{a}_{f}" for a in "xyz" for f in ("rms", "1x", "2x")]


def diagnose(detector, window_row):
    """List of findings, strongest first: [{cause, evidence, strength}].

    A feature is "high" when it is at least 3 normal spreads above its normal value at the
    same rpm (strength = how many spreads). The evidence shows the plain ratio (e.g. 1.8x normal).
    Pass the AVERAGE of the last few windows: single windows of 1x/2x vibration are noisy.
    """
    table = pd.DataFrame([window_row])
    spreads = (detector.compare_with_normal(table) / detector.spread).iloc[0]
    ratios = detector.ratio_to_normal(table, RATIO_COLUMNS).iloc[0]

    def high(key):
        z = float(spreads.get(key, np.nan))
        return (z, float(ratios.get(key, np.nan))) if z >= UNUSUAL_SPREADS else None

    findings = []
    current = high("cur_mean_A")
    if current:
        findings.append({"cause": "extra load or friction",
                         "evidence": f"motor current {current[1]:.1f}x normal", "strength": current[0]})

    loose_parts = {f"{SHAFT_AXIS}-axis vibration": high(f"{SHAFT_AXIS}_rms")}
    loose_parts.update({f"2x vibration ({a})": high(f"{a}_2x") for a in "xyz"})
    loose_parts = {k: v for k, v in loose_parts.items() if v}
    if loose_parts:
        findings.append({"cause": "looseness or misalignment",
                         "evidence": ", ".join(f"{k} {v[1]:.1f}x normal" for k, v in loose_parts.items()),
                         "strength": max(v[0] for v in loose_parts.values())})

    imbalance_parts = {a: high(f"{a}_1x") for a in RADIAL_AXES}
    imbalance_parts = {k: v for k, v in imbalance_parts.items() if v}
    if imbalance_parts:
        z, ratio = max(imbalance_parts.values())
        findings.append({"cause": "imbalance", "evidence": f"1x vibration {ratio:.1f}x normal", "strength": z})

    if not findings:
        worst = max("xyz", key=lambda a: float(spreads.get(f"{a}_rms", -np.inf)))
        findings.append({"cause": "unusual behaviour, cause unclear",
                         "evidence": f"several small changes; {worst}-axis vibration "
                                     f"{float(ratios.get(f'{worst}_rms', np.nan)):.1f}x normal",
                         "strength": 0.0})
    return sorted(findings, key=lambda f: f["strength"], reverse=True)


def evidence_line(health_index, findings, outside_speed=False):
    top = findings[0]
    line = (f"health index {health_index:.0f}/100 ({health_band(health_index)}); "
            f"likely {top['cause']}; {top['evidence']}")
    if outside_speed:
        line += "; note: speed outside the trained range, less certain"
    return line


class LiveMonitor:
    """Keeps the last 5 windows and gives the interface one status per window."""

    def __init__(self, detector):
        self.detector = detector
        self.recent = deque(maxlen=ALARM_WINDOW)
        self.recent_rows = deque(maxlen=DIAGNOSIS_WINDOWS)
        self.last_time_s = None

    def update(self, window_row, now_s, window_ok=True):
        """window_row: one row of the feature table (dict). window_ok: passed quality.check_windows."""
        self.last_time_s = now_s
        if not window_ok:
            return {"state": "unknown", "reason": "sensor data failed the quality check"}
        scored = self.detector.score(pd.DataFrame([window_row])).iloc[0]
        self.recent.append(bool(scored["above_line"]))
        self.recent_rows.append(window_row)
        alarm = sum(self.recent) >= ALARM_COUNT
        status = {
            "state": "alarm" if alarm else "normal",
            "health_index": float(scored["health_index"]),
            "band": health_band(scored["health_index"]),
            "windows_above_line": f"{sum(self.recent)} of last {len(self.recent)}",
            "outside_trained_speed": bool(scored["outside_trained_speed"]),
        }
        if alarm:
            averaged = pd.DataFrame(list(self.recent_rows)).mean(numeric_only=True).to_dict()
            findings = diagnose(self.detector, averaged)
            status["diagnosis"] = findings
            status["evidence_line"] = evidence_line(status["health_index"], findings,
                                                    status["outside_trained_speed"])
        return status

    def check_fresh(self, now_s):
        """Call regularly: if windows stopped arriving, the status is unknown, never normal."""
        if self.last_time_s is None or now_s - self.last_time_s > FRESH_SECONDS:
            return {"state": "unknown", "reason": "no fresh sensor data"}
        return None
