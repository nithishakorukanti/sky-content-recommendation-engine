"""Tests for serving layer and A/B testing."""

import time
import pytest
import numpy as np

from src.serving.cache_layer import RecommendationCache
from src.experimentation.ab_testing import (
    ABTestFramework, ExperimentConfig, Variant, ExperimentStatus,
)
from src.monitoring.model_monitor import ModelMonitor, AlertConfig


class TestRecommendationCache:

    def test_put_and_get(self):
        cache = RecommendationCache(max_size=100, default_ttl=60)
        cache.put("user_1", ["rec1", "rec2"])
        result = cache.get("user_1")
        assert result == ["rec1", "rec2"]

    def test_cache_miss(self):
        cache = RecommendationCache()
        assert cache.get("nonexistent") is None

    def test_ttl_expiry(self):
        cache = RecommendationCache(default_ttl=1)
        cache.put("user_1", ["rec1"], ttl=1)
        time.sleep(1.1)
        assert cache.get("user_1") is None

    def test_lru_eviction(self):
        cache = RecommendationCache(max_size=2)
        cache.put("u1", "a")
        cache.put("u2", "b")
        cache.put("u3", "c")  # should evict u1
        assert cache.get("u1") is None
        assert cache.get("u2") == "b"

    def test_invalidate(self):
        cache = RecommendationCache()
        cache.put("user_1", "data")
        assert cache.invalidate("user_1") is True
        assert cache.get("user_1") is None

    def test_stats(self):
        cache = RecommendationCache()
        cache.put("u1", "a")
        cache.get("u1")  # hit
        cache.get("u2")  # miss
        stats = cache.get_stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 1


class TestABTestFramework:

    @pytest.fixture
    def framework(self):
        return ABTestFramework()

    @pytest.fixture
    def experiment(self, framework):
        config = ExperimentConfig(
            experiment_id="exp_001",
            name="New Ranker Test",
            variants=[
                Variant("control", "v1", 0.5, "Baseline model"),
                Variant("treatment", "v2", 0.5, "New neural ranker"),
            ],
        )
        framework.create_experiment(config)
        return framework

    def test_create_experiment(self, experiment):
        assert "exp_001" in experiment.experiments

    def test_invalid_traffic(self, framework):
        config = ExperimentConfig(
            experiment_id="bad",
            name="Bad",
            variants=[Variant("a", "v1", 0.3), Variant("b", "v2", 0.3)],
        )
        with pytest.raises(ValueError):
            framework.create_experiment(config)

    def test_deterministic_assignment(self, experiment):
        v1 = experiment.assign_variant("exp_001", "user_123")
        v2 = experiment.assign_variant("exp_001", "user_123")
        assert v1.name == v2.name  # Same user always gets same variant

    def test_analyse_experiment(self, experiment):
        rng = np.random.default_rng(42)
        for _ in range(500):
            experiment.record_metric("exp_001", "control", ctr=rng.normal(0.05, 0.01))
            experiment.record_metric("exp_001", "treatment", ctr=rng.normal(0.06, 0.01))
            experiment.record_metric("exp_001", "control", converted=rng.random() < 0.1)
            experiment.record_metric("exp_001", "treatment", converted=rng.random() < 0.12)

        results = experiment.analyse_experiment("exp_001")
        assert len(results) > 0
        assert all(hasattr(r, "p_value") for r in results)

    def test_sample_size_calculation(self):
        n = ABTestFramework.calculate_sample_size(
            baseline_rate=0.05, minimum_detectable_effect=0.1,
        )
        assert n > 0
        assert isinstance(n, int)


class TestModelMonitor:

    def test_latency_tracking(self):
        monitor = ModelMonitor()
        for _ in range(100):
            monitor.record_prediction(latency_ms=np.random.exponential(10))
        stats = monitor.get_latency_stats()
        assert stats["count"] == 100
        assert stats["p50"] > 0
        assert stats["p99"] >= stats["p50"]

    def test_psi_calculation(self):
        monitor = ModelMonitor()
        baseline = np.random.normal(0, 1, 1000)
        monitor.set_baseline("feature_1", baseline)

        # Record similar distribution (low drift)
        for v in np.random.normal(0, 1, 500):
            monitor.record_feature_value("feature_1", v)
        psi = monitor.calculate_psi("feature_1")
        assert psi is not None
        assert psi < 0.2  # Should be low drift

    def test_psi_drift_detection(self):
        monitor = ModelMonitor()
        baseline = np.random.normal(0, 1, 1000)
        monitor.set_baseline("feature_1", baseline)

        # Record shifted distribution (high drift)
        for v in np.random.normal(5, 2, 500):
            monitor.record_feature_value("feature_1", v)
        psi = monitor.calculate_psi("feature_1")
        assert psi is not None
        assert psi > 0.2  # Should detect significant drift

    def test_dashboard(self):
        monitor = ModelMonitor()
        monitor.record_prediction(latency_ms=15.0, cache_hit=True)
        dashboard = monitor.get_dashboard()
        assert "latency" in dashboard
        assert "cache" in dashboard
        assert "alerts" in dashboard
