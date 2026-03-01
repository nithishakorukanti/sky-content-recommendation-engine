# Sky Content Recommendation Engine

A production-grade ML recommendation system designed for Sky's 50M+ streaming user base. Demonstrates end-to-end ML engineering: from data pipelines and model training through real-time serving with caching, A/B experimentation, and model monitoring.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     API Gateway / LB                         │
└─────────────────┬───────────────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────┐
│              FastAPI Model Server (/recommend)                │
│  ┌──────────┐  ┌──────────────┐  ┌───────────────────────┐  │
│  │ LRU Cache│  │ Collaborative │  │  Two-Tower Neural     │  │
│  │ (Redis-  │──│ Filter       │──│  Ranker               │  │
│  │  style)  │  │ (Candidate   │  │  (Re-ranking)         │  │
│  └──────────┘  │  Generation) │  └───────────────────────┘  │
│                └──────────────┘                              │
└─────────────────────────────────────────────────────────────┘
                  │                           │
┌─────────────────▼──────────┐  ┌─────────────▼───────────────┐
│  A/B Testing Framework     │  │  Model Monitor              │
│  - Consistent bucketing    │  │  - PSI drift detection      │
│  - Statistical analysis    │  │  - Latency tracking         │
│  - Power analysis          │  │  - Alert generation         │
└────────────────────────────┘  └─────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────┐
│              Data Pipeline                                   │
│  ┌──────────────┐  ┌───────────────────────────────────┐    │
│  │ Data Loader   │  │ Feature Engineering               │    │
│  │ (Streaming    │──│ - User features (genre affinity)  │    │
│  │  ingestion)   │  │ - Content features (popularity)   │    │
│  └──────────────┘  │ - Interaction cross-features       │    │
│                    └───────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

## Key Components

### 1. Data Pipeline (`src/data_pipeline/`)
- **`data_loader.py`** - Simulates streaming ingestion of viewing events with realistic power-law distributions for content popularity and user activity
- **`feature_engineering.py`** - Extracts user features (genre affinity, binge score, recency), content features (popularity, freshness), and interaction cross-features

### 2. ML Models (`src/models/`)
- **`collaborative_filter.py`** - Matrix factorisation with PyTorch embeddings, bias terms, and Xavier initialisation for candidate generation
- **`content_ranker.py`** - Two-tower neural architecture with separate user/content encoders, enabling pre-computation for low-latency serving
- **`user_segmentation.py`** - K-Means clustering with silhouette analysis for behavioural cohorts (heavy bingers, casual browsers, genre specialists)

### 3. Model Serving (`src/serving/`)
- **`model_server.py`** - FastAPI with `/recommend`, `/health`, `/metrics` endpoints, async request handling, and Pydantic validation
- **`cache_layer.py`** - Thread-safe LRU cache with TTL, model-version-aware keys, and performance tracking

### 4. Experimentation (`src/experimentation/`)
- **`ab_testing.py`** - A/B test framework with consistent hashing for user assignment, Welch's t-test, chi-squared tests, and power analysis for sample size estimation

### 5. Monitoring (`src/monitoring/`)
- **`model_monitor.py`** - PSI-based drift detection, latency percentile tracking (p50/p95/p99), accuracy monitoring, and configurable alerting

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Run the API server
python -m uvicorn src.serving.model_server:app --reload

# Run tests
pytest tests/ -v

# Docker
docker-compose up --build
```

## API Usage

```bash
# Get recommendations
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user_000001", "top_k": 5}'

# Health check
curl http://localhost:8000/health

# Metrics
curl http://localhost:8000/metrics
```

## Design Decisions

1. **Two-stage recommendation** - Collaborative filter generates candidates (fast, broad recall), neural ranker re-scores (precise, personalised). This mirrors production systems at Netflix/Spotify.

2. **Embedding-based CF over SVD** - PyTorch embeddings allow end-to-end training with implicit feedback, bias terms handle popularity effects.

3. **Two-tower architecture** - Separate encoding towers enable pre-computation of content embeddings. Only the user tower runs at serving time, reducing p99 latency.

4. **Consistent hashing for A/B tests** - SHA-256 hashing ensures deterministic variant assignment across service restarts without maintaining state.

5. **PSI for drift monitoring** - Population Stability Index is industry-standard for detecting distribution shifts. Thresholds (0.1 warning, 0.2 critical) follow best practice.

## Tech Stack

- **ML**: PyTorch, scikit-learn, NumPy, Pandas
- **Serving**: FastAPI, Uvicorn, Pydantic
- **Infrastructure**: Docker, Kubernetes, Prometheus-compatible metrics
- **Testing**: pytest, scipy (statistical tests)
