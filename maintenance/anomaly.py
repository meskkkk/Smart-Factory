"""Anomaly detector for the maintenance module (Member 3).

Learns what NORMAL looks like and scores how far each 1-second window is from it.

1. Normal baseline at the same speed: the motor's speed changes a lot even in normal
   running (about 300-2000 rpm), and vibration and current change with speed. So for
   every feature we learn its normal value as a function of rpm (median of normal
   training windows in 200-rpm bins, joined by straight lines).
   "Compare with normal" = value minus the normal value at that rpm.
2. Score each window (higher = more unusual), with one of these models:
   - "isolation_forest": how easily random trees isolate the window
   - "mahalanobis":      distance from normal, using feature correlations (Ledoit-Wolf)
   - "lof":              Local Outlier Factor: is the window in a sparser area than its neighbours?
   - "knn":              mean distance to the 10 nearest normal windows
   - "ocsvm":            One-Class SVM: outside a smooth boundary drawn around normal
   - "gmm":              Gaussian mixture: low likelihood under several normal "clusters"
   - "pca":              PCA reconstruction error: breaks the usual relations between features
3. Alarm line = the 99.5th percentile of scores on normal training windows.
4. Health index 0-100 (Visual Guide): 0 = typical normal, 50 = alarm line,
   50-70 early fault, 70-90 developing, 90-100 severe.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM

from features import MODEL_FEATURES

METHODS = ["isolation_forest", "mahalanobis", "lof", "knn", "ocsvm", "gmm", "pca"]
RPM_BIN = 200
MIN_WINDOWS_PER_BIN = 15
ALARM_PERCENTILE = 99.5
SEVERITY_SCALE = 2.0      # index 70 at 1.85x the alarm line, 90 at 3.2x
HEALTH_BANDS = [(50, "normal"), (70, "early fault"), (90, "developing"), (101, "severe")]


def health_band(index):
    for upper, name in HEALTH_BANDS:
        if index < upper:
            return name
    return "severe"


class AnomalyDetector:
    def __init__(self, method="mahalanobis", features=None, random_state=0):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self.method = method
        self.features = list(features or MODEL_FEATURES)
        self.random_state = random_state

    # ---------- normal baseline as a function of rpm ----------
    def _fit_baseline(self, normal):
        bins = (normal["rpm_mean"] // RPM_BIN).astype(int)
        grouped = normal.groupby(bins)
        counts = grouped.size()
        good = counts[counts >= MIN_WINDOWS_PER_BIN].index
        medians = grouped[self.features].median().loc[good]
        self.rpm_points = ((good.to_numpy() + 0.5) * RPM_BIN).astype(float)
        self.baseline_points = medians.to_numpy()
        self.rpm_trained = (float(normal["rpm_mean"].quantile(0.01)), float(normal["rpm_mean"].quantile(0.99)))

    def normal_values(self, table):
        """Normal value of every feature at each row's rpm (flat beyond the trained range)."""
        rpm = table["rpm_mean"].to_numpy(dtype=float)
        columns = [np.interp(rpm, self.rpm_points, self.baseline_points[:, i])
                   for i in range(len(self.features))]
        return pd.DataFrame(np.column_stack(columns), columns=self.features, index=table.index)

    def compare_with_normal(self, table):
        """Feature minus its normal value at the same rpm."""
        return table[self.features] - self.normal_values(table)

    def ratio_to_normal(self, table, columns):
        """value / normal value at the same rpm (e.g. current is 1.5x normal)."""
        columns = [c for c in columns if c in self.features]
        base = self.normal_values(table)[columns].replace(0, np.nan)
        return table[columns] / base

    def outside_trained_speed(self, table):
        low, high = self.rpm_trained
        return ~table["rpm_mean"].between(low, high)

    # ---------- training ----------
    def fit(self, normal):
        """Train on NORMAL windows only."""
        self._fit_baseline(normal)
        residual = self.compare_with_normal(normal)
        self.spread = residual.std().replace(0, 1e-9)
        scaled = (residual / self.spread).to_numpy()
        self.model = self._make_model(scaled)
        train_scores = self._training_scores(scaled)
        self.score_median = float(np.median(train_scores))
        self.alarm_line = float(np.percentile(train_scores, ALARM_PERCENTILE))
        return self

    def _make_model(self, scaled):
        m, seed = self.method, self.random_state
        if m == "isolation_forest":
            return IsolationForest(n_estimators=300, random_state=seed).fit(scaled)
        if m == "mahalanobis":
            return LedoitWolf().fit(scaled)
        if m == "lof":
            return LocalOutlierFactor(n_neighbors=30, novelty=True).fit(scaled)
        if m == "knn":
            return NearestNeighbors(n_neighbors=10).fit(scaled)
        if m == "ocsvm":
            return OneClassSVM(kernel="rbf", gamma="scale", nu=0.01).fit(scaled)
        if m == "gmm":
            return GaussianMixture(n_components=3, covariance_type="full", reg_covar=1e-3,
                                   random_state=seed).fit(scaled)
        if m == "pca":
            pca = PCA(n_components=0.9, random_state=seed).fit(scaled)
            return pca

    def _training_scores(self, scaled):
        """Scores of the training windows; kNN must not count each window as its own neighbour."""
        if self.method == "knn":
            distances, _ = self.model.kneighbors(scaled, n_neighbors=11)
            return distances[:, 1:].mean(axis=1)
        return self._raw_score(scaled)

    def _raw_score(self, scaled):
        m, model = self.method, self.model
        if m == "isolation_forest":
            return -model.score_samples(scaled)
        if m == "mahalanobis":
            return np.sqrt(model.mahalanobis(scaled))
        if m == "lof":
            return -model.score_samples(scaled)
        if m == "knn":
            distances, _ = model.kneighbors(scaled)
            return distances.mean(axis=1)
        if m == "ocsvm":
            return -model.score_samples(scaled)
        if m == "gmm":
            return -model.score_samples(scaled)
        if m == "pca":
            rebuilt = model.inverse_transform(model.transform(scaled))
            return np.sqrt(((scaled - rebuilt) ** 2).sum(axis=1))

    # ---------- scoring ----------
    def score(self, table):
        """Copy of table with score, above_line, health_index and outside_trained_speed."""
        scaled = (self.compare_with_normal(table) / self.spread).to_numpy()
        scores = self._raw_score(scaled)
        result = table.copy()
        result["score"] = scores
        result["above_line"] = scores > self.alarm_line
        result["health_index"] = self.health_index(scores)
        result["outside_trained_speed"] = self.outside_trained_speed(table).to_numpy()
        return result

    def health_index(self, scores):
        """0 = typical normal, 50 = alarm line, then up to 100. Same meaning for every model."""
        width = max(self.alarm_line - self.score_median, 1e-12)
        relative = (np.asarray(scores, dtype=float) - self.score_median) / width
        below = 50 * np.clip(relative, 0, 1)
        above = 50 + 50 * np.tanh(np.maximum(relative - 1, 0) / SEVERITY_SCALE)
        return np.round(np.where(relative <= 1, below, above), 1)

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


class CombinedDetector:
    """Several models together. Each model is trained on the same normal data and has its
    own alarm line; the rule decides the combined alarm:

    - "any":      alarm when ANY model is above its line (catches most, most false alarms)
    - "vote":     alarm when at least `min_votes` models are above their lines (default: majority)
    - "average":  average the models' health indexes; alarm when the average is above 50

    Default = Isolation Forest + PCA with "any" (best result on the real data).
    Works anywhere an AnomalyDetector does (score, save/load, diagnose).
    """

    def __init__(self, methods=("isolation_forest", "pca"), rule="any", min_votes=None, random_state=0):
        if rule not in ("any", "vote", "average"):
            raise ValueError("rule must be 'any', 'vote' or 'average'")
        self.methods = list(methods)
        self.rule = rule
        self.min_votes = min_votes or (len(self.methods) // 2 + 1)
        self.method = f"{rule}({'+'.join(self.methods)})"
        self.members = [AnomalyDetector(m, random_state=random_state) for m in self.methods]

    def fit(self, normal):
        for member in self.members:
            member.fit(normal)
        first = self.members[0]
        self.features, self.spread = first.features, first.spread   # used by diagnose.py
        return self

    def compare_with_normal(self, table):
        return self.members[0].compare_with_normal(table)

    def ratio_to_normal(self, table, columns):
        return self.members[0].ratio_to_normal(table, columns)

    def score(self, table):
        scored = [member.score(table) for member in self.members]
        votes = np.sum([s["above_line"].to_numpy() for s in scored], axis=0)
        health = np.array([s["health_index"].to_numpy() for s in scored])
        result = scored[0].copy()
        result["votes"] = votes
        if self.rule == "any":
            result["above_line"] = votes >= 1
            result["health_index"] = health.max(axis=0)
        elif self.rule == "vote":
            result["above_line"] = votes >= self.min_votes
            result["health_index"] = np.sort(health, axis=0)[-self.min_votes]   # k-th highest
        else:
            result["health_index"] = health.mean(axis=0).round(1)
            result["above_line"] = result["health_index"] > 50
        result["score"] = np.nan          # each member has its own score scale
        return result

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


COMBINED = {
    "if_pca": dict(methods=("isolation_forest", "pca"), rule="any"),
    "all_any": dict(methods=METHODS, rule="any"),
    "all_vote": dict(methods=METHODS, rule="vote"),
    "all_average": dict(methods=METHODS, rule="average"),
}


def make_detector(method):
    """A name in COMBINED -> CombinedDetector; a name in METHODS -> AnomalyDetector."""
    if method in COMBINED:
        return CombinedDetector(**COMBINED[method])
    return AnomalyDetector(method)
