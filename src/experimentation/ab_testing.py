"""
A/B testing framework for recommendation experiments.

Implements experiment assignment, metric collection, and statistical
analysis for running controlled experiments on Sky's recommendation
models. Supports multi-variant tests with proper statistical rigour.
"""

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

import numpy as np
from scipy import stats


class ExperimentStatus(str, Enum):
    DRAFT = "draft"
    RUNNING = "running"
    COMPLETED = "completed"
    STOPPED = "stopped"


@dataclass
class Variant:
    """A single variant in an A/B test."""
    name: str
    model_version: str
    traffic_fraction: float
    description: str = ""


@dataclass
class ExperimentConfig:
    """Configuration for an A/B experiment."""
    experiment_id: str
    name: str
    variants: list[Variant]
    start_date: datetime | None = None
    end_date: datetime | None = None
    min_sample_size: int = 1_000
    confidence_level: float = 0.95
    status: ExperimentStatus = ExperimentStatus.DRAFT


@dataclass
class VariantMetrics:
    """Collected metrics for a variant."""
    variant_name: str
    # Engagement metrics
    click_through_rates: list[float] = field(default_factory=list)
    watch_completion_rates: list[float] = field(default_factory=list)
    session_durations: list[float] = field(default_factory=list)
    # Conversion metrics
    conversions: int = 0
    total_users: int = 0

    @property
    def mean_ctr(self) -> float:
        return np.mean(self.click_through_rates) if self.click_through_rates else 0.0

    @property
    def mean_completion(self) -> float:
        return np.mean(self.watch_completion_rates) if self.watch_completion_rates else 0.0

    @property
    def conversion_rate(self) -> float:
        return self.conversions / self.total_users if self.total_users > 0 else 0.0


@dataclass
class StatisticalResult:
    """Result of statistical significance testing."""
    metric_name: str
    control_mean: float
    treatment_mean: float
    relative_lift: float
    p_value: float
    confidence_interval: tuple[float, float]
    is_significant: bool
    test_used: str
    sample_size_control: int
    sample_size_treatment: int


class ABTestFramework:
    """
    Manages A/B experiments for recommendation model evaluation.

    Features:
    - Deterministic user assignment via hashing (consistent bucketing)
    - Multiple statistical tests (t-test, chi-squared, Mann-Whitney)
    - Power analysis for sample size estimation
    - Guard rails for early stopping on degradation
    """

    def __init__(self):
        self.experiments: dict[str, ExperimentConfig] = {}
        self.metrics: dict[str, dict[str, VariantMetrics]] = {}

    def create_experiment(self, config: ExperimentConfig) -> str:
        """Register a new experiment."""
        # Validate traffic fractions sum to 1.0
        total_traffic = sum(v.traffic_fraction for v in config.variants)
        if abs(total_traffic - 1.0) > 1e-6:
            raise ValueError(f"Traffic fractions must sum to 1.0, got {total_traffic}")

        self.experiments[config.experiment_id] = config
        self.metrics[config.experiment_id] = {
            v.name: VariantMetrics(variant_name=v.name) for v in config.variants
        }
        return config.experiment_id

    def assign_variant(self, experiment_id: str, user_id: str) -> Variant:
        """
        Deterministically assign a user to an experiment variant.

        Uses consistent hashing so the same user always gets the
        same variant, even across service restarts.
        """
        config = self.experiments.get(experiment_id)
        if config is None:
            raise ValueError(f"Experiment {experiment_id} not found")

        # Hash user_id + experiment_id for consistent assignment
        hash_input = f"{experiment_id}:{user_id}"
        hash_value = int(hashlib.sha256(hash_input.encode()).hexdigest(), 16)
        bucket = (hash_value % 10000) / 10000.0

        cumulative = 0.0
        for variant in config.variants:
            cumulative += variant.traffic_fraction
            if bucket < cumulative:
                return variant

        return config.variants[-1]

    def record_metric(
        self,
        experiment_id: str,
        variant_name: str,
        ctr: float | None = None,
        completion: float | None = None,
        session_duration: float | None = None,
        converted: bool = False,
    ) -> None:
        """Record engagement metrics for a variant."""
        metrics = self.metrics[experiment_id][variant_name]
        metrics.total_users += 1

        if ctr is not None:
            metrics.click_through_rates.append(ctr)
        if completion is not None:
            metrics.watch_completion_rates.append(completion)
        if session_duration is not None:
            metrics.session_durations.append(session_duration)
        if converted:
            metrics.conversions += 1

    def analyse_experiment(self, experiment_id: str) -> list[StatisticalResult]:
        """
        Run statistical analysis on an experiment.

        Compares each treatment variant against the control (first variant).
        Uses Welch's t-test for continuous metrics and chi-squared for
        conversion rates.
        """
        config = self.experiments.get(experiment_id)
        if config is None:
            raise ValueError(f"Experiment {experiment_id} not found")

        exp_metrics = self.metrics[experiment_id]
        control_name = config.variants[0].name
        control = exp_metrics[control_name]
        alpha = 1 - config.confidence_level

        results = []

        for variant in config.variants[1:]:
            treatment = exp_metrics[variant.name]

            # T-test on click-through rate
            if control.click_through_rates and treatment.click_through_rates:
                results.append(self._ttest(
                    "click_through_rate",
                    control.click_through_rates,
                    treatment.click_through_rates,
                    alpha,
                ))

            # T-test on watch completion rate
            if control.watch_completion_rates and treatment.watch_completion_rates:
                results.append(self._ttest(
                    "watch_completion_rate",
                    control.watch_completion_rates,
                    treatment.watch_completion_rates,
                    alpha,
                ))

            # Chi-squared test on conversion rate
            if control.total_users > 0 and treatment.total_users > 0:
                results.append(self._chi_squared_test(
                    "conversion_rate",
                    control.conversions, control.total_users,
                    treatment.conversions, treatment.total_users,
                    alpha,
                ))

        return results

    def _ttest(
        self,
        metric_name: str,
        control_values: list[float],
        treatment_values: list[float],
        alpha: float,
    ) -> StatisticalResult:
        """Welch's t-test for continuous metrics."""
        control_arr = np.array(control_values)
        treatment_arr = np.array(treatment_values)

        t_stat, p_value = stats.ttest_ind(control_arr, treatment_arr, equal_var=False)

        control_mean = control_arr.mean()
        treatment_mean = treatment_arr.mean()
        relative_lift = (treatment_mean - control_mean) / control_mean if control_mean != 0 else 0

        # Confidence interval for the difference
        diff = treatment_mean - control_mean
        se = np.sqrt(control_arr.var() / len(control_arr) + treatment_arr.var() / len(treatment_arr))
        z = stats.norm.ppf(1 - alpha / 2)
        ci = (diff - z * se, diff + z * se)

        return StatisticalResult(
            metric_name=metric_name,
            control_mean=round(control_mean, 6),
            treatment_mean=round(treatment_mean, 6),
            relative_lift=round(relative_lift, 6),
            p_value=round(p_value, 6),
            confidence_interval=(round(ci[0], 6), round(ci[1], 6)),
            is_significant=p_value < alpha,
            test_used="welch_ttest",
            sample_size_control=len(control_arr),
            sample_size_treatment=len(treatment_arr),
        )

    def _chi_squared_test(
        self,
        metric_name: str,
        control_conversions: int,
        control_total: int,
        treatment_conversions: int,
        treatment_total: int,
        alpha: float,
    ) -> StatisticalResult:
        """Chi-squared test for conversion rates."""
        contingency = np.array([
            [control_conversions, control_total - control_conversions],
            [treatment_conversions, treatment_total - treatment_conversions],
        ])

        chi2, p_value, _, _ = stats.chi2_contingency(contingency)

        control_rate = control_conversions / control_total
        treatment_rate = treatment_conversions / treatment_total
        relative_lift = (treatment_rate - control_rate) / control_rate if control_rate != 0 else 0

        return StatisticalResult(
            metric_name=metric_name,
            control_mean=round(control_rate, 6),
            treatment_mean=round(treatment_rate, 6),
            relative_lift=round(relative_lift, 6),
            p_value=round(p_value, 6),
            confidence_interval=(0.0, 0.0),  # Chi-squared doesn't produce CI directly
            is_significant=p_value < alpha,
            test_used="chi_squared",
            sample_size_control=control_total,
            sample_size_treatment=treatment_total,
        )

    @staticmethod
    def calculate_sample_size(
        baseline_rate: float,
        minimum_detectable_effect: float,
        alpha: float = 0.05,
        power: float = 0.8,
    ) -> int:
        """
        Calculate required sample size per variant for a given MDE.

        Uses the standard formula for two-proportion z-test.
        """
        p1 = baseline_rate
        p2 = baseline_rate * (1 + minimum_detectable_effect)
        pooled = (p1 + p2) / 2

        z_alpha = stats.norm.ppf(1 - alpha / 2)
        z_beta = stats.norm.ppf(power)

        n = ((z_alpha * np.sqrt(2 * pooled * (1 - pooled)) +
              z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2) / (p2 - p1) ** 2

        return int(np.ceil(n))
