<div align="center">

<img src="./.github/hero.svg" alt="AutoLab — from tabular data to a deployed prediction API" width="900" />

<br />

[![Backend CI](https://github.com/Ankan-07/Auto-Lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Ankan-07/Auto-Lab/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=flat-square&logo=react&logoColor=61DAFB)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=flat-square&logo=typescript&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=flat-square)

**Upload a dataset. Compare models. Ship predictions.**

AutoLab turns tabular data into a deployed prediction API, with a dashboard for training, model comparison, explanations, and input drift monitoring.

[How it works](#how-it-works) · [Features](#features) · [Architecture](#architecture) · [Local setup](#local-development) · [API usage](#api-usage)

</div>

## How it works

<p align="center">
  <img src="./.github/workflow.svg" alt="Upload a CSV, train candidate models, compare runs, deploy a REST API, and monitor input drift. Comparison bars are illustrative; retraining is manual." width="900" />
</p>

Choose a target column and let the training workflow build and compare candidate models. Deploy your selected model from the dashboard, call it with an API key, and track changes in incoming data over time.

## Features

1. **Train from a tabular upload.** AutoLab detects classification or regression and builds a candidate pool of 8–11 algorithms, depending on problem type and dataset size. LangGraph can retry feature engineering up to twice when the best initial score is below 0.60.
2. **Compare runs.** The Experiments page lists dataset names, scores, and training times and plots the top 10 by score. The tuner uses three-fold randomized search with a budget of 3, 8, or 20 trials per eligible candidate.
3. **Deploy and explain predictions.** Deploy a selected model as a REST endpoint with a hashed API key and a Redis-backed rate limit. Pandera validates supported raw inputs. The prediction response includes SHAP contributions when available and a plain-English explanation, with optional OpenAI generation and a rule-based fallback.
4. **Monitor input drift.** The daily worker compares seven days of successful public predictions against the training baseline. It flags a numeric feature when PSI exceeds 0.2 and at least 30 usable values are available. Models and APIs display the warning. Retraining is manual.
5. **Reuse artifacts and share deployments.** The API can restore trained model packages from S3-compatible object storage when configured. The marketplace lets users obtain their own API key for a published model.

## Architecture

<p align="center">
  <img src="./.github/architecture.svg" alt="React dashboard connects to FastAPI; Redis queues Celery tasks for LangGraph training. The API and workers use PostgreSQL and model artifact storage." width="900" />
</p>

The API handles uploads, deployments, and predictions. Celery workers run training and scheduled drift checks, with Redis delivering background tasks.

<details>
<summary><b>View the detailed architecture</b></summary>

```mermaid
flowchart LR
    UI[React dashboard] <-->|Upload, deploy, results and drift status| API[FastAPI]
    Client[API client] <-->|Prediction with API key| API
    API -->|Queue training and rate-limit predictions| Redis[(Redis)]
    Beat[Celery Beat] -->|Queue daily drift check| Redis
    Redis -->|Deliver tasks| Worker[Celery worker]
    Worker -->|Train and compare models| Graph[LangGraph AutoML]
    API <-->|Users, datasets, deployments and prediction logs| DB[(PostgreSQL)]
    Worker <-->|Job results, training baselines and drift reports| DB
    Worker -->|Store trained model packages| Artifacts[(Artifact storage)]
    API -->|Load packages for inference| Artifacts
```

The API and worker use a local cache and can store model packages in an S3-compatible bucket. The database can supply legacy artifacts and packages from runs without object storage configured.

</details>

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | React, Vite, TypeScript, Tailwind CSS |
| Backend | FastAPI, Python 3.11 |
| Database | PostgreSQL |
| Cache / Queue | Redis |
| Background Jobs | Celery and Celery Beat |
| Model Artifacts | Local cache, PostgreSQL fallback, optional S3-compatible storage |
| ML Engine | scikit-learn, XGBoost, LightGBM, SHAP |
| Agent Workflow | LangGraph, LangChain |
| Payments | Razorpay |
| Deployment | Docker, Render, Cloudflare Pages |

---

## Local Development

### Prerequisites

- Docker Desktop with the Linux engine running
- Node.js 22.12 or later
- Git

### Start backend, database, Redis, and Celery

Create `backend/.env` using the settings below, then run from the repository root.

```bash
docker compose up --build -d
curl --fail --retry 15 --retry-delay 2 --retry-all-errors http://localhost:8001/ready
docker compose exec backend python -m alembic upgrade head
```

Compose starts one Celery Beat scheduler. At 00:00 UTC each day, it queues a check of the past seven days of successful public prediction inputs. Models and APIs show drift warnings, and retraining stays manual.

For a deployment outside Compose, run one scheduler alongside the existing Celery worker with the same application environment and Redis broker.

```bash
celery -A app.workers.celery_app beat --loglevel=info
```

The API provides `/health` for liveness and `/ready` for PostgreSQL and Redis readiness. [Local API docs](http://localhost:8001/docs)

### Start frontend

```bash
cd frontend
npm install
npm run dev
```

Open the dashboard, register a test account, upload a CSV, select its target column, and deploy a completed training run from Models. [Local dashboard](http://localhost:5173)

To check drift immediately after sending public predictions, run the scheduled task directly.

```bash
docker compose exec celery_worker python -c "from app.workers.drift import check_drift_for_all_models; print(check_drift_for_all_models())"
```

In an isolated local smoke test, 40 public predictions with inputs concentrated at one end of a synthetic training range produced a PSI of 12.4338 for `age`. Both dashboard pages displayed the warning.

---

## Environment Variables

Create `backend/.env` for Docker Compose.

```env
DATABASE_URL=postgresql://omniml_user:omniml_pass@db:5432/omniml_db
REDIS_URL=redis://redis:6379/0
SECRET_KEY=your-secret-key-here
ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=15
REFRESH_TOKEN_EXPIRE_DAYS=7
OPENAI_API_KEY=
```

Configure the API and Celery worker with the same private S3-compatible bucket settings.

```env
MODEL_S3_BUCKET=autolab-models
MODEL_S3_REGION=us-east-1
MODEL_S3_ENDPOINT_URL=
MODEL_S3_ACCESS_KEY_ID=
MODEL_S3_SECRET_ACCESS_KEY=
```

For AWS S3, leave the endpoint blank and use the bucket's region. Blank credentials use the AWS SDK credential chain. For R2, MinIO, or Supabase Storage, set the provider's endpoint and region and supply its S3 credentials. Keep the bucket private and restrict writes to AutoLab because inference loads stored pickle files.

For a separately hosted frontend, set `VITE_API_URL` to the public API URL and set the API's `CORS_ORIGINS` to the frontend's origin. Multiple origins can be comma-separated. The default allows `http://localhost:5173` for local development.

```env
VITE_API_URL=http://localhost:8001
```

### Free-tier demo with a local training worker

- Deploy the `backend` directory as a Docker web service on Render. Use the Dockerfile's default start command and `/health` as the health check path.
- Deploy the `frontend` directory as a Cloudflare Pages project with the Git integration. Choose the deployment branch, set the root directory to `frontend`, build with `npm run build`, and publish `dist`. Set `NODE_VERSION` to `24` and `VITE_API_URL` to the Render HTTPS URL. Set `CORS_ORIGINS` on Render to the Cloudflare Pages HTTPS origin. Pages serves the root `index.html` for client-side routes by default.
- Configure the backend and local workers with the same Supabase PostgreSQL, Supabase Storage, Redis, and LLM settings. Enter credentials as hosting secrets rather than uploading `.env` to Git.
- Keep Docker Desktop running on the training machine. From the repository root, start only the training worker and daily drift scheduler so they use the external database and Redis from `backend/.env`.

```bash
docker compose up -d --build --no-deps celery_worker celery_beat
docker compose logs -f celery_worker
```

The dashboard and API remain hosted independently. Training waits in the Redis queue when the local worker is offline. Render's free API is subject to idle sleep and memory limits, so use small datasets and models for demos.

---

## API Usage

After deploying a model, the app creates an API key. New keys are shown once, then stored hashed.

Use the deployed model's feature names and supply values that match its input schema.

```bash
curl -X POST "http://localhost:8001/deploy/v1/predict?api_key=YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"data":{"age":30,"city":"Delhi","income":50000}}'
```

Marketplace users should click `Use API` on a marketplace model to generate their own key for that model.

## Database migration

Run the prediction log migration against an initialized AutoLab database. For a fresh database, start the API once to initialize the base schema. The migration also registers databases where API startup already created the log table.

```bash
cd backend
python -m alembic upgrade head
```

Each successful UI or API prediction records the submitted inputs, output, probability when available, and inference latency in `prediction_logs`.
Downgrading this Alembic revision preserves the table and its prediction history so earlier API versions can continue using it.

---

## Notes

- With `MODEL_S3_BUCKET` configured, newly trained and deployed models store an object key and leave the artifact blob empty. Inference downloads missing artifacts into its local cache. Existing deployments still resolve legacy paths and database blobs. Runs without S3 configuration retain the existing artifact fallback.
- Older datasets/models created before artifact persistence may still require re-upload/retrain.
- Raw API keys cannot be recovered after creation because new keys are hashed.
- Public prediction is rate-limited per API key.
