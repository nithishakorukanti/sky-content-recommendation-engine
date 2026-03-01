"""
Model monitoring module for drift detection and performance tracking.

Implements Population Stability Index (PSI) for feature drift detection,
latency tracking, and model accuracy monitoring. Critical for maintaining
recommendation quality in production at Sky's scale.
"""

import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np


@dataclass
class AlertConfig:
    """Thresholds for monitoring alerts."""
    psi_warning: float = 0.1
    psi_critical: float = 0.2
    latency_p99_warning_ms: float = 100.0
    latency_p99_critical_ms: float = 500.0
    accuracy_drop_threshold: float = 0.05


@dataclass
class Alert:
    """A monitoring alert."""
    severity: str  # "warning" or "critical"
    metric: str
    message: str
    value: float
    threshold: float
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict:
        return {
            "severity": self.severity,
            "metric": self.metric,
            "message": self.message,
            "value": round(self.value, 4),
            "threshold": self.threshold,
            "timestamp": self.timestamp.isoformat(),
        }


class ModelMonitor:
    """
    Production model monitoring for the recommendation engine.

    Tracks:
    - Feature distribution drift (PSI)
    - Prediction latency (p50, p95, p99)
    - Model accuracy over time
    - Cache performance
    - Alert generation for SLA violations
    """

    def __init__(self, alert_config: AlertConfig | None = None, window_size: int = 10_000):
        self.config = alert_config or AlertConfig()
        self.window_size = window_size

        # Rolling windows for online metrics
        self._latencies = deque(maxlen=window_size)
        self._predictions = deque(maxlen=window_size)
        self._actuals = deque(maxlen=window_size)
        self._cache_hits = deque(maxlen=window_size)
        self._alerts: list[Alert] = []

        # Baseline distributions for drift detection
        self._baseline_distributions: dict[str, np.ndarray] = {}
        self._current_distributions: dict[str, list[float]] = {}

    def set_baseline(self, feature_name: str, values: np.ndarray, n_bins: int = 10) -> None:
        """
        Set baseline distribution for a feature (from training data).

        Stores binned proportions for PSI calculation.
        """
        hist, _ = np.histogram(values, bins=n_bins)
        proportions = hist / hist.sum()
        # Avoid zero bins for PSI calculation
        proportions = np.clip(proportions, 1e-6, None)
        self._baseline_distributions[feature_name] = proportions
        self._current_distributions[feature_name] = []

    def record_feature_value(self, feature_name: str, value: float) -> None:
        """Record an observed feature value for drift tracking."""
        if feature_name in self._current_distributions:
            self._current_distributions[feature_name].append(value)

    def record_prediction(
        self,
        latency_ms: float,
        prediction: float | None = None,
        actual: float | None = None,
        cache_hit: bool = False,
    ) -> None:
        """Record a single prediction event."""
        self._latencies.append(latency_ms)
        self._cache_hits.append(cache_hit)

        if prediction is not None:
            self._predictions.append(prediction)
        if actual is not None:
            self._actuals.append(actual)

    def calculate_psi(self, feature_name: str, n_bins: int = 10) -> float | None:
        """
        Calculate Population Stability Index for a feature.

        PSI < 0.1: No significant drift
        PSI 0.1-0.2: Moderate drift (warning)
        PSI > 0.2: Significant drift (retrain needed)
        """
        if feature_name not in self._baseline_distributions:
            return None

        current_values = self._current_distributions.get(feature_name, [])
        if len(current_values) < 100:
            return None

        baseline = self._baseline_distributions[feature_name]
        n_bins = len(baseline)

        current_hist, _ = np.histogram(current_values, bins=n_bins)
        current_proportions = current_hist / current_hist.sum()
        current_proportions = np.clip(current_proportions, 1e-6, None)

        psi = np.sum(
            (current_proportions - baseline) * np.log(current_proportions / baseline)
        )

        # Generate alerts
        if psi > self.config.psi_critical:
            self._alerts.append(Alert(
                severity="critical",
                metric=f"psi_{feature_name}",
                message=f"Critical drift detected for {feature_name}",
                value=psi,
                threshold=self.config.psi_critical,
            ))
        elif psi > self.config.psi_warning:
            self._alerts.append(Alert(
                severity="warning",
                metric=f"psi_{feature_name}",
                message=f"Moderate drift detected for {feature_name}",
                value=psi,
                threshold=self.config.psi_warning,
            ))

        return float(psi)

    def get_latency_stats(self) -> dict:
        """Get latency percentiles from the rolling window."""
        if not self._latencies:
            return {"p50": 0, "p95": 0, "p99": 0, "mean": 0, "count": 0}

        latencies = np.array(self._latencies)
        stats = {
            "p50": round(np.percentile(latencies, 50), 2),
            "p95": round(np.percentile(latencies, 95), 2),
            "p99": round(np.percentile(latencies, 99), 2),
            "mean": round(np.mean(latencies), 2),
            "count": len(latencies),
        }

        # Check latency SLAs
        if stats["p99"] > self.config.latency_p99_critical_ms:
            self._alerts.append(Alert(
                severity="critical",
                metric="latency_p99",
                message=f"p99 latency {stats['p99']}ms exceeds critical threshold",
                value=stats["p99"],
                threshold=self.config.latency_p99_critical_ms,
            ))
        elif stats["p99"] > self.config.latency_p99_warning_ms:
            self._alerts.append(Alert(
                severity="warning",
                metric="latency_p99",
                message=f"p99 latency {stats['p99']}ms exceeds warning threshold",
                value=stats["p99"],
                threshold=self.config.latency_p99_warning_ms,
            ))

        return stats

    def get_accuracy_metrics(self) -> dict:
        """Calculate accuracy metrics from predictions vs actuals."""
        if not self._predictions or not self._actuals:
            return {"mae": None, "rmse": None, "count": 0}

        preds = np.array(list(self._predictions)[:len(self._actuals)])
        acts = np.array(list(self._actuals)[:len(preds)])

        mae = float(np.mean(np.abs(preds - acts)))
        rmse = float(np.sqrt(np.mean((preds - acts) ** 2)))

        return {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "count": len(preds),
        }

    def get_cache_metrics(self) -> dict:
        """Get cache hit rate from the rolling window."""
        if not self._cache_hits:
            return {"hit_rate": 0.0, "total_requests": 0}

        hits = sum(self._cache_hits)
        total = len(self._cache_hits)
        return {
            "hit_rate": round(hits / total, 4),
            "total_requests": total,
        }

    def get_alerts(self, severity: str | None = None) -> list[dict]:
        """Get recent alerts, optionally filtered by severity."""
        alerts = self._alerts
        if severity:
            alerts = [a for a in alerts if a.severity == severity]
        return [a.to_dict() for a in alerts]

    def clear_alerts(self) -> int:
        """Clear all alerts. Returns count of cleared alerts."""
        count = len(self._alerts)
        self._alerts.clear()
        return count

    def get_dashboard(self) -> dict:
        """Get a complete monitoring dashboard snapshot."""
        drift_scores = {}
        for feature_name in self._baseline_distributions:
            psi = self.calculate_psi(feature_name)
            if psi is not None:
                drift_scores[feature_name] = round(psi, 4)

        return {
            "latency": self.get_latency_stats(),
            "accuracy": self.get_accuracy_metrics(),
            "cache": self.get_cache_metrics(),
            "drift": drift_scores,
            "alerts": self.get_alerts(),
            "timestamp": datetime.now().isoformat(),
        }
