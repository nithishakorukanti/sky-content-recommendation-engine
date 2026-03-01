"""
User segmentation model for personalisation cohorts.

Clusters users into behavioural segments using K-Means on
engineered features. Segments drive personalisation strategies:
cold-start handling, content curation, and A/B test stratification.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


class UserSegmentation:
    """
    Segments users into behavioural cohorts for personalised
    recommendation strategies.

    Segments map to distinct viewing patterns:
    - Heavy bingers: high completion, high frequency
    - Casual browsers: low completion, moderate frequency
    - Genre specialists: low genre diversity, high completion in niche
    - New/cold users: few views, recent signup
    """

    SEGMENT_LABELS = {
        0: "heavy_binger",
        1: "casual_browser",
        2: "genre_specialist",
        3: "new_user",
        4: "weekend_warrior",
    }

    FEATURE_COLUMNS = [
        "total_views",
        "avg_watch_ratio",
        "unique_genres",
        "unique_content",
        "total_watch_seconds",
        "completion_rate",
        "recency_days",
        "binge_score",
    ]

    def __init__(self, n_clusters: int = 5, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init=10,
            max_iter=300,
        )
        self._fitted = False

    def fit(self, user_features: pd.DataFrame) -> dict:
        """
        Fit segmentation model on user features.

        Returns:
            Dictionary with cluster centres, sizes, and silhouette score
        """
        features = self._prepare_features(user_features)
        scaled = self.scaler.fit_transform(features)

        self.model.fit(scaled)
        self._fitted = True

        labels = self.model.labels_
        sil_score = silhouette_score(scaled, labels, sample_size=min(5000, len(scaled)))

        segment_sizes = pd.Series(labels).value_counts().sort_index().to_dict()

        return {
            "n_clusters": self.n_clusters,
            "silhouette_score": round(sil_score, 4),
            "segment_sizes": segment_sizes,
            "inertia": round(self.model.inertia_, 2),
        }

    def predict(self, user_features: pd.DataFrame) -> pd.DataFrame:
        """Assign users to segments."""
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        features = self._prepare_features(user_features)
        scaled = self.scaler.transform(features)
        labels = self.model.predict(scaled)

        result = user_features[["user_id"]].copy()
        result["segment_id"] = labels
        result["segment_name"] = result["segment_id"].map(
            lambda x: self.SEGMENT_LABELS.get(x, f"segment_{x}")
        )
        return result

    def get_segment_profiles(self, user_features: pd.DataFrame) -> pd.DataFrame:
        """
        Generate descriptive profiles for each segment.

        Returns mean feature values per segment, useful for
        understanding what characterises each cohort.
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        features = self._prepare_features(user_features)
        labels = self.model.predict(self.scaler.transform(features))

        features = features.copy()
        features["segment_id"] = labels
        features["segment_name"] = features["segment_id"].map(
            lambda x: self.SEGMENT_LABELS.get(x, f"segment_{x}")
        )

        profiles = features.groupby("segment_name")[self.FEATURE_COLUMNS].mean().round(2)
        return profiles

    def find_optimal_k(self, user_features: pd.DataFrame, k_range: range = range(3, 10)) -> dict:
        """
        Find optimal number of clusters using silhouette analysis.

        Returns:
            Dictionary mapping k -> silhouette score
        """
        features = self._prepare_features(user_features)
        scaled = self.scaler.fit_transform(features)

        results = {}
        for k in k_range:
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            labels = km.fit_predict(scaled)
            score = silhouette_score(scaled, labels, sample_size=min(5000, len(scaled)))
            results[k] = round(score, 4)

        return results

    def _prepare_features(self, user_features: pd.DataFrame) -> pd.DataFrame:
        """Select and clean features for clustering."""
        available = [c for c in self.FEATURE_COLUMNS if c in user_features.columns]
        features = user_features[available].copy()
        features = features.fillna(0)
        return features
