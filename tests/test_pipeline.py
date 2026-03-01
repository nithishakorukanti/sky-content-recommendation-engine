"""Tests for the data pipeline modules."""

import pytest
import pandas as pd
import numpy as np

from src.data_pipeline.data_loader import StreamingDataLoader
from src.data_pipeline.feature_engineering import FeatureEngineer


@pytest.fixture
def loader():
    return StreamingDataLoader(n_users=100, n_content=50, seed=42)


@pytest.fixture
def events_df(loader):
    return loader.generate_viewing_events(n_events=2_000, days_back=30)


@pytest.fixture
def catalogue_df(loader):
    return loader.get_catalogue_df()


class TestStreamingDataLoader:

    def test_catalogue_generation(self, loader):
        assert len(loader.catalogue) == 50
        assert all(c.content_id.startswith("content_") for c in loader.catalogue)

    def test_viewing_events_shape(self, events_df):
        assert len(events_df) == 2_000
        expected_cols = {"event_id", "user_id", "content_id", "timestamp",
                         "watch_duration_seconds", "total_duration_seconds",
                         "device", "completed", "rating"}
        assert expected_cols.issubset(set(events_df.columns))

    def test_viewing_events_values(self, events_df):
        assert events_df["watch_duration_seconds"].min() >= 0
        assert events_df["total_duration_seconds"].min() > 0
        assert events_df["completed"].dtype == bool

    def test_micro_batches(self, loader):
        batches = list(loader.generate_micro_batches(batch_size=100, n_batches=3))
        assert len(batches) == 3
        assert all(len(b) == 100 for b in batches)

    def test_user_content_matrix(self, loader, events_df):
        matrix = loader.get_user_content_matrix(events_df)
        assert isinstance(matrix, pd.DataFrame)
        assert matrix.min().min() >= 0
        assert matrix.max().max() <= 1.0

    def test_catalogue_df(self, catalogue_df):
        assert len(catalogue_df) == 50
        assert "genre" in catalogue_df.columns
        assert "content_type" in catalogue_df.columns


class TestFeatureEngineer:

    def test_user_features(self, events_df, catalogue_df):
        fe = FeatureEngineer(catalogue_df)
        user_features = fe.build_user_features(events_df)
        assert "user_id" in user_features.columns
        assert "total_views" in user_features.columns
        assert "avg_watch_ratio" in user_features.columns
        assert "binge_score" in user_features.columns
        assert user_features["avg_watch_ratio"].between(0, 1).all()

    def test_content_features(self, events_df, catalogue_df):
        fe = FeatureEngineer(catalogue_df)
        content_features = fe.build_content_features(events_df)
        assert "content_id" in content_features.columns
        assert "view_count" in content_features.columns
        assert "popularity_rank" in content_features.columns

    def test_full_pipeline(self, events_df, catalogue_df):
        fe = FeatureEngineer(catalogue_df)
        features = fe.get_feature_matrix(events_df)
        assert "user_features" in features
        assert "content_features" in features
        assert "interaction_features" in features
        assert len(features["user_features"]) > 0
