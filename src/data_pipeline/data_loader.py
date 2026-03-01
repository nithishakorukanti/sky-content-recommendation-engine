"""
Scalable data ingestion module for streaming viewing data.

Simulates ingesting viewing events from Sky's 50M+ user base,
supporting batch and micro-batch processing patterns used in
production recommendation systems.
"""

import random
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Generator

import numpy as np
import pandas as pd

# Content catalogue matching Sky's genre taxonomy
GENRES = [
    "Drama", "Comedy", "Action", "Thriller", "Sci-Fi",
    "Documentary", "Horror", "Romance", "Animation", "Sport",
    "News", "Reality", "Kids", "Crime", "Fantasy",
]

CONTENT_TYPES = ["movie", "series", "live_sport", "documentary", "short"]

DEVICES = ["smart_tv", "mobile", "tablet", "web", "set_top_box"]


@dataclass
class ContentItem:
    """Represents a piece of content in Sky's catalogue."""
    content_id: str
    title: str
    genre: str
    sub_genre: str
    content_type: str
    duration_minutes: int
    release_year: int
    popularity_score: float
    tags: list = field(default_factory=list)


@dataclass
class ViewingEvent:
    """A single viewing event from a user session."""
    event_id: str
    user_id: str
    content_id: str
    timestamp: datetime
    watch_duration_seconds: int
    total_duration_seconds: int
    device: str
    completed: bool
    rating: float | None = None


class StreamingDataLoader:
    """
    Simulates scalable data ingestion for Sky's viewing data.

    In production, this would connect to Kafka/Kinesis streams
    and process events via Spark Structured Streaming. Here we
    simulate the data generation to demonstrate the pipeline
    architecture.
    """

    def __init__(
        self,
        n_users: int = 10_000,
        n_content: int = 5_000,
        seed: int = 42,
    ):
        self.n_users = n_users
        self.n_content = n_content
        self.rng = np.random.default_rng(seed)
        random.seed(seed)

        self.user_ids = [f"user_{i:06d}" for i in range(n_users)]
        self.catalogue = self._generate_catalogue()

    def _generate_catalogue(self) -> list[ContentItem]:
        """Generate a synthetic content catalogue."""
        catalogue = []
        for i in range(self.n_content):
            genre = random.choice(GENRES)
            content_type = random.choice(CONTENT_TYPES)
            duration = {
                "movie": random.randint(80, 180),
                "series": random.randint(25, 60),
                "live_sport": random.randint(90, 240),
                "documentary": random.randint(45, 120),
                "short": random.randint(5, 20),
            }[content_type]

            catalogue.append(ContentItem(
                content_id=f"content_{i:05d}",
                title=f"{genre} Title {i}",
                genre=genre,
                sub_genre=f"{genre}_sub_{random.randint(1, 5)}",
                content_type=content_type,
                duration_minutes=duration,
                release_year=random.randint(2015, 2026),
                popularity_score=round(self.rng.beta(2, 5) * 10, 2),
                tags=[genre.lower(), content_type, f"year_{random.randint(2015, 2026)}"],
            ))
        return catalogue

    def generate_viewing_events(
        self,
        n_events: int = 100_000,
        days_back: int = 90,
    ) -> pd.DataFrame:
        """
        Generate synthetic viewing events simulating Sky user behaviour.

        Uses power-law distributions for content popularity and
        user activity levels to match real-world streaming patterns.
        """
        # Power-law distribution: some content is watched much more
        content_weights = self.rng.pareto(a=1.5, size=self.n_content)
        content_weights /= content_weights.sum()

        # User activity: most users watch occasionally, some are heavy
        user_weights = self.rng.pareto(a=2.0, size=self.n_users)
        user_weights /= user_weights.sum()

        now = datetime.now()
        events = []

        for _ in range(n_events):
            user_id = self.rng.choice(self.user_ids, p=user_weights)
            content_idx = self.rng.choice(self.n_content, p=content_weights)
            content = self.catalogue[content_idx]

            total_seconds = content.duration_minutes * 60
            # Simulate completion patterns: ~40% complete, rest partial
            if random.random() < 0.4:
                watch_seconds = total_seconds
                completed = True
            else:
                watch_seconds = int(total_seconds * self.rng.beta(2, 3))
                completed = False

            # Optional rating (30% of completed views get rated)
            rating = None
            if completed and random.random() < 0.3:
                rating = round(float(np.clip(self.rng.normal(3.5, 1.0), 1, 5)), 1)

            timestamp = now - timedelta(
                days=random.randint(0, days_back),
                hours=random.randint(0, 23),
                minutes=random.randint(0, 59),
            )

            events.append(ViewingEvent(
                event_id=str(uuid.uuid4()),
                user_id=user_id,
                content_id=content.content_id,
                timestamp=timestamp,
                watch_duration_seconds=watch_seconds,
                total_duration_seconds=total_seconds,
                device=random.choice(DEVICES),
                completed=completed,
                rating=rating,
            ))

        df = pd.DataFrame([vars(e) for e in events])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df.sort_values("timestamp").reset_index(drop=True)

    def generate_micro_batches(
        self,
        batch_size: int = 1_000,
        n_batches: int = 10,
    ) -> Generator[pd.DataFrame, None, None]:
        """
        Yield micro-batches of viewing events, simulating
        a streaming ingestion pipeline (e.g., Kafka consumer).
        """
        for _ in range(n_batches):
            yield self.generate_viewing_events(n_events=batch_size, days_back=1)

    def get_catalogue_df(self) -> pd.DataFrame:
        """Return content catalogue as a DataFrame."""
        return pd.DataFrame([vars(c) for c in self.catalogue])

    def get_user_content_matrix(self, events_df: pd.DataFrame) -> pd.DataFrame:
        """
        Build a user-content interaction matrix from viewing events.
        Values represent normalised watch completion ratios.
        """
        events_df = events_df.copy()
        events_df["completion_ratio"] = (
            events_df["watch_duration_seconds"] / events_df["total_duration_seconds"]
        ).clip(0, 1)

        matrix = events_df.pivot_table(
            index="user_id",
            columns="content_id",
            values="completion_ratio",
            aggfunc="max",
            fill_value=0.0,
        )
        return matrix
