"""Tests for ML models."""

import pytest
import numpy as np
import pandas as pd

from src.models.collaborative_filter import MatrixFactorisation
from src.models.content_ranker import TwoTowerRanker
from src.models.user_segmentation import UserSegmentation


class TestMatrixFactorisation:

    def test_fit_and_recommend(self):
        user_ids = np.array(["u1"] * 5 + ["u2"] * 5 + ["u3"] * 5)
        content_ids = np.array(["c1", "c2", "c3", "c4", "c5"] * 3)
        ratings = np.random.rand(15).astype(np.float32)

        model = MatrixFactorisation(embedding_dim=16, epochs=5, batch_size=8)
        history = model.fit(user_ids, content_ids, ratings)

        assert "loss" in history
        assert len(history["loss"]) == 5
        assert all(isinstance(l, float) for l in history["loss"])

        recs = model.recommend("u1", top_k=3)
        assert len(recs) <= 3
        assert all(isinstance(r, tuple) and len(r) == 2 for r in recs)

    def test_similar_content(self):
        user_ids = np.array(["u1", "u1", "u2", "u2", "u3"])
        content_ids = np.array(["c1", "c2", "c1", "c3", "c2"])
        ratings = np.array([0.9, 0.8, 0.7, 0.6, 0.5])

        model = MatrixFactorisation(embedding_dim=8, epochs=3, batch_size=4)
        model.fit(user_ids, content_ids, ratings)

        similar = model.get_similar_content("c1", top_k=2)
        assert len(similar) == 2

    def test_unknown_user(self):
        model = MatrixFactorisation(embedding_dim=8, epochs=2)
        model.fit(np.array(["u1"]), np.array(["c1"]), np.array([0.5]))
        recs = model.recommend("unknown_user", top_k=5)
        assert recs == []

    def test_not_trained_raises(self):
        model = MatrixFactorisation()
        with pytest.raises(RuntimeError):
            model.recommend("u1")


class TestTwoTowerRanker:

    def test_fit_and_predict(self):
        n = 100
        user_features = np.random.rand(n, 10).astype(np.float32)
        content_features = np.random.rand(n, 8).astype(np.float32)
        labels = np.random.rand(n).astype(np.float32)

        ranker = TwoTowerRanker(embedding_dim=16, epochs=3, batch_size=32)
        history = ranker.fit(user_features, content_features, labels)

        assert len(history["loss"]) == 3

        scores = ranker.predict(user_features[:5], content_features[:5])
        assert scores.shape == (5,)
        assert all(0 <= s <= 1 for s in scores)

    def test_rank_candidates(self):
        n = 50
        user_features = np.random.rand(n, 6).astype(np.float32)
        content_features = np.random.rand(n, 4).astype(np.float32)
        labels = np.random.rand(n).astype(np.float32)

        ranker = TwoTowerRanker(embedding_dim=8, epochs=2, batch_size=16)
        ranker.fit(user_features, content_features, labels)

        candidates = np.random.rand(10, 4).astype(np.float32)
        candidate_ids = [f"c{i}" for i in range(10)]
        ranked = ranker.rank_candidates(
            user_features[:1], candidates, candidate_ids, top_k=5,
        )
        assert len(ranked) == 5
        # Verify sorted descending
        scores = [s for _, s in ranked]
        assert scores == sorted(scores, reverse=True)


class TestUserSegmentation:

    @pytest.fixture
    def user_features(self):
        np.random.seed(42)
        n = 200
        return pd.DataFrame({
            "user_id": [f"u{i}" for i in range(n)],
            "total_views": np.random.randint(1, 100, n),
            "avg_watch_ratio": np.random.rand(n),
            "unique_genres": np.random.randint(1, 15, n),
            "unique_content": np.random.randint(1, 50, n),
            "total_watch_seconds": np.random.randint(1000, 100000, n),
            "completion_rate": np.random.rand(n),
            "recency_days": np.random.randint(0, 90, n),
            "binge_score": np.random.rand(n),
        })

    def test_fit_and_predict(self, user_features):
        seg = UserSegmentation(n_clusters=3)
        result = seg.fit(user_features)

        assert "silhouette_score" in result
        assert result["n_clusters"] == 3

        assignments = seg.predict(user_features)
        assert "segment_id" in assignments.columns
        assert "segment_name" in assignments.columns
        assert len(assignments) == len(user_features)

    def test_segment_profiles(self, user_features):
        seg = UserSegmentation(n_clusters=3)
        seg.fit(user_features)
        profiles = seg.get_segment_profiles(user_features)
        assert len(profiles) == 3

    def test_optimal_k(self, user_features):
        seg = UserSegmentation()
        results = seg.find_optimal_k(user_features, k_range=range(2, 5))
        assert len(results) == 3
        assert all(isinstance(v, float) for v in results.values())
