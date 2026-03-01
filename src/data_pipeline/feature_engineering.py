"""
Feature engineering pipeline for recommendation models.

Extracts user-level and content-level features from raw viewing
data, producing feature vectors suitable for collaborative filtering,
neural ranking, and user segmentation models.
"""

from datetime import datetime

import numpy as np
import pandas as pd


class FeatureEngineer:
    """
    Transforms raw viewing events into ML-ready features.

    Produces three feature sets:
    - User features: viewing patterns, genre affinity, engagement metrics
    - Content features: popularity, completion rates, recency signals
    - Interaction features: user-content cross features for ranking
    """

    def __init__(self, catalogue_df: pd.DataFrame):
        self.catalogue_df = catalogue_df
        self._genre_encoder = None

    def build_user_features(self, events_df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract user-level features from viewing history.

        Features:
        - total_views: number of viewing events
        - avg_watch_ratio: mean completion ratio across all views
        - unique_genres: genre diversity score
        - genre_affinity_*: normalised watch time per genre
        - avg_rating: mean rating given (if any)
        - recency_days: days since last view
        - preferred_device: most-used device
        - binge_score: ratio of back-to-back views (same series)
        """
        df = events_df.copy()
        df["watch_ratio"] = (
            df["watch_duration_seconds"] / df["total_duration_seconds"]
        ).clip(0, 1)

        # Merge genre info from catalogue
        df = df.merge(
            self.catalogue_df[["content_id", "genre", "content_type"]],
            on="content_id",
            how="left",
        )

        now = pd.Timestamp(datetime.now())

        # Base user aggregations
        user_agg = df.groupby("user_id").agg(
            total_views=("event_id", "count"),
            avg_watch_ratio=("watch_ratio", "mean"),
            unique_genres=("genre", "nunique"),
            unique_content=("content_id", "nunique"),
            avg_rating=("rating", "mean"),
            total_watch_seconds=("watch_duration_seconds", "sum"),
            last_view=("timestamp", "max"),
            completed_views=("completed", "sum"),
        ).reset_index()

        user_agg["recency_days"] = (now - user_agg["last_view"]).dt.days
        user_agg["completion_rate"] = user_agg["completed_views"] / user_agg["total_views"]
        user_agg.drop(columns=["last_view", "completed_views"], inplace=True)

        # Genre affinity: normalised watch time per genre
        genre_time = df.groupby(["user_id", "genre"])["watch_duration_seconds"].sum().unstack(fill_value=0)
        genre_totals = genre_time.sum(axis=1)
        genre_affinity = genre_time.div(genre_totals, axis=0).add_prefix("genre_affinity_")
        genre_affinity = genre_affinity.reset_index()

        # Preferred device
        device_mode = (
            df.groupby("user_id")["device"]
            .agg(lambda x: x.mode().iloc[0])
            .reset_index()
            .rename(columns={"device": "preferred_device"})
        )

        # Binge score: same content watched multiple times in a day
        df["view_date"] = df["timestamp"].dt.date
        daily_counts = df.groupby(["user_id", "content_id", "view_date"]).size().reset_index(name="daily_views")
        binge = daily_counts[daily_counts["daily_views"] > 1].groupby("user_id").size().reset_index(name="binge_sessions")
        total_sessions = daily_counts.groupby("user_id").size().reset_index(name="total_sessions")
        binge_df = total_sessions.merge(binge, on="user_id", how="left")
        binge_df["binge_sessions"] = binge_df["binge_sessions"].fillna(0)
        binge_df["binge_score"] = binge_df["binge_sessions"] / binge_df["total_sessions"]
        binge_df = binge_df[["user_id", "binge_score"]]

        # Merge all user features
        features = user_agg.merge(genre_affinity, on="user_id", how="left")
        features = features.merge(device_mode, on="user_id", how="left")
        features = features.merge(binge_df, on="user_id", how="left")
        features["binge_score"] = features["binge_score"].fillna(0)

        return features

    def build_content_features(self, events_df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract content-level features.

        Features:
        - view_count: total views
        - avg_completion: mean watch ratio
        - avg_rating: mean user rating
        - unique_viewers: distinct users
        - popularity_rank: rank by view count
        """
        df = events_df.copy()
        df["watch_ratio"] = (
            df["watch_duration_seconds"] / df["total_duration_seconds"]
        ).clip(0, 1)

        content_agg = df.groupby("content_id").agg(
            view_count=("event_id", "count"),
            avg_completion=("watch_ratio", "mean"),
            avg_rating=("rating", "mean"),
            unique_viewers=("user_id", "nunique"),
        ).reset_index()

        # Merge catalogue metadata
        content_features = content_agg.merge(
            self.catalogue_df[["content_id", "genre", "content_type", "duration_minutes", "release_year", "popularity_score"]],
            on="content_id",
            how="left",
        )

        content_features["popularity_rank"] = content_features["view_count"].rank(ascending=False, method="min")
        content_features["freshness"] = 2026 - content_features["release_year"]

        return content_features

    def build_interaction_features(
        self,
        events_df: pd.DataFrame,
        user_features: pd.DataFrame,
        content_features: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Build user-content interaction features for the ranking model.

        Creates cross-features that capture how well a user matches
        a piece of content, used as input to the neural ranker.
        """
        df = events_df.copy()
        df["watch_ratio"] = (
            df["watch_duration_seconds"] / df["total_duration_seconds"]
        ).clip(0, 1)

        # Aggregate per user-content pair
        interactions = df.groupby(["user_id", "content_id"]).agg(
            interaction_count=("event_id", "count"),
            max_watch_ratio=("watch_ratio", "max"),
            last_interaction=("timestamp", "max"),
        ).reset_index()

        # Merge user and content features
        user_cols = ["user_id", "total_views", "avg_watch_ratio", "unique_genres", "binge_score"]
        content_cols = ["content_id", "view_count", "avg_completion", "popularity_rank", "freshness"]

        available_user_cols = [c for c in user_cols if c in user_features.columns]
        available_content_cols = [c for c in content_cols if c in content_features.columns]

        interactions = interactions.merge(user_features[available_user_cols], on="user_id", how="left")
        interactions = interactions.merge(content_features[available_content_cols], on="content_id", how="left")

        # Cross features
        interactions["user_content_view_ratio"] = (
            interactions["interaction_count"] / interactions["total_views"]
        ).clip(0, 1)

        return interactions

    def get_feature_matrix(self, events_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Run the full feature engineering pipeline and return all feature sets."""
        user_features = self.build_user_features(events_df)
        content_features = self.build_content_features(events_df)
        interaction_features = self.build_interaction_features(
            events_df, user_features, content_features
        )

        return {
            "user_features": user_features,
            "content_features": content_features,
            "interaction_features": interaction_features,
        }
