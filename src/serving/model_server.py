"""
FastAPI model serving endpoint for Sky Content Recommendations.

Provides production-grade REST API for real-time recommendations
with caching, health checks, and Prometheus-compatible metrics.
Designed for deployment behind a load balancer serving 50M+ users.
"""

import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.data_pipeline.data_loader import StreamingDataLoader
from src.data_pipeline.feature_engineering import FeatureEngineer
from src.models.collaborative_filter import MatrixFactorisation
from src.models.user_segmentation import UserSegmentation
from src.serving.cache_layer import RecommendationCache
from src.monitoring.model_monitor import ModelMonitor


# --- Request/Response schemas ---

class RecommendationRequest(BaseModel):
    user_id: str = Field(..., description="Sky user identifier")
    top_k: int = Field(default=10, ge=1, le=50, description="Number of recommendations")
    exclude_content: list[str] = Field(default_factory=list, description="Content IDs to exclude")
    model_version: str = Field(default="v1", description="Model version for A/B testing")


class RecommendationItem(BaseModel):
    content_id: str
    score: float
    rank: int


class RecommendationResponse(BaseModel):
    user_id: str
    recommendations: list[RecommendationItem]
    model_version: str
    cached: bool
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    cache_stats: dict
    uptime_seconds: float


class MetricsResponse(BaseModel):
    request_count: int
    avg_latency_ms: float
    p99_latency_ms: float
    cache_hit_rate: float
    model_version: str


# --- Global state ---

class AppState:
    def __init__(self):
        self.cf_model: MatrixFactorisation | None = None
        self.segmentation: UserSegmentation | None = None
        self.cache = RecommendationCache(max_size=50_000, default_ttl=300)
        self.monitor = ModelMonitor()
        self.start_time = time.time()
        self.request_count = 0
        self.latencies: list[float] = []

    @property
    def model_loaded(self) -> bool:
        return self.cf_model is not None


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup."""
    _load_models()
    yield


def _load_models():
    """Train and load models with synthetic data for demo."""
    loader = StreamingDataLoader(n_users=1_000, n_content=500, seed=42)
    events_df = loader.generate_viewing_events(n_events=20_000, days_back=30)
    catalogue_df = loader.get_catalogue_df()

    # Train collaborative filter
    interaction_matrix = loader.get_user_content_matrix(events_df)
    user_ids_arr = []
    content_ids_arr = []
    ratings_arr = []

    for user_id in interaction_matrix.index:
        for content_id in interaction_matrix.columns:
            val = interaction_matrix.loc[user_id, content_id]
            if val > 0:
                user_ids_arr.append(user_id)
                content_ids_arr.append(content_id)
                ratings_arr.append(val)

    state.cf_model = MatrixFactorisation(embedding_dim=32, epochs=5, batch_size=512)
    state.cf_model.fit(
        np.array(user_ids_arr),
        np.array(content_ids_arr),
        np.array(ratings_arr),
    )

    # Train user segmentation
    fe = FeatureEngineer(catalogue_df)
    user_features = fe.build_user_features(events_df)
    state.segmentation = UserSegmentation(n_clusters=5)
    state.segmentation.fit(user_features)


app = FastAPI(
    title="Sky Content Recommendation Engine",
    description="Production ML serving API for personalised content recommendations",
    version="1.0.0",
    lifespan=lifespan,
)


@app.post("/recommend", response_model=RecommendationResponse)
async def recommend(request: RecommendationRequest):
    """
    Generate personalised content recommendations for a user.

    Checks cache first, falls back to model inference.
    Results are cached for subsequent requests.
    """
    start = time.time()
    state.request_count += 1

    if not state.model_loaded:
        raise HTTPException(status_code=503, detail="Models not loaded")

    # Check cache
    cached_result = state.cache.get(
        request.user_id,
        model_version=request.model_version,
        top_k=request.top_k,
    )

    if cached_result is not None:
        latency = (time.time() - start) * 1000
        state.latencies.append(latency)
        state.monitor.record_prediction(latency_ms=latency, cache_hit=True)
        return RecommendationResponse(
            user_id=request.user_id,
            recommendations=cached_result,
            model_version=request.model_version,
            cached=True,
            latency_ms=round(latency, 2),
        )

    # Model inference
    exclude = set(request.exclude_content)
    raw_recs = state.cf_model.recommend(
        request.user_id, top_k=request.top_k, exclude=exclude,
    )

    if not raw_recs:
        raise HTTPException(status_code=404, detail=f"No recommendations for user {request.user_id}")

    recommendations = [
        RecommendationItem(content_id=cid, score=round(score, 4), rank=i + 1)
        for i, (cid, score) in enumerate(raw_recs)
    ]

    # Cache results
    state.cache.put(
        request.user_id,
        recommendations,
        model_version=request.model_version,
        top_k=request.top_k,
    )

    latency = (time.time() - start) * 1000
    state.latencies.append(latency)
    state.monitor.record_prediction(latency_ms=latency, cache_hit=False)

    return RecommendationResponse(
        user_id=request.user_id,
        recommendations=recommendations,
        model_version=request.model_version,
        cached=False,
        latency_ms=round(latency, 2),
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint for Kubernetes liveness/readiness probes."""
    return HealthResponse(
        status="healthy" if state.model_loaded else "degraded",
        model_loaded=state.model_loaded,
        cache_stats=state.cache.get_stats(),
        uptime_seconds=round(time.time() - state.start_time, 1),
    )


@app.get("/metrics", response_model=MetricsResponse)
async def metrics():
    """Prometheus-compatible metrics endpoint."""
    latencies = state.latencies or [0]
    return MetricsResponse(
        request_count=state.request_count,
        avg_latency_ms=round(np.mean(latencies), 2),
        p99_latency_ms=round(np.percentile(latencies, 99), 2) if len(latencies) > 1 else 0,
        cache_hit_rate=state.cache.get_stats()["hit_rate"],
        model_version="v1",
    )


@app.post("/cache/invalidate")
async def invalidate_cache(user_id: str | None = None):
    """Invalidate cache for a specific user or all users."""
    if user_id:
        removed = state.cache.invalidate(user_id)
        return {"invalidated": removed, "user_id": user_id}
    else:
        count = state.cache.invalidate_all()
        return {"invalidated_count": count}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
