# Warehouse Management System (WMS-ML)

Cloud-native Warehouse Management System prototype built during my Cloud & Data Engineering internship at **Sandvik Rock Tools** (May–Jul 2025).

It combines a FastAPI backend, PostgreSQL/SQLAlchemy persistence, Redis caching/rate-limiting support, Streamlit operations & ML dashboards, NFC gate-entry processing, FIFO/FEFO batch rotation, demand forecasting, and Isolation Forest anomaly detection.

> **Data & Scope Note:** This public repository contains only application code and a synthetic data generator (`src/wms/data_ingestion/data_generator.py`) — **no proprietary or company data is included**. Hardware NFC readers (PN532 / ACR122U) and external monitoring stacks are supported via abstractions alongside a simulated reader mode for local testing.

## Implemented Prototype Features

- **Core Inventory & REST API (`src/wms/api/`, `src/wms/inventory/`)** — FastAPI v1 CRUD endpoints for products, storage locations, suppliers, inventory batches, transactions, purchase orders, quality checks, and anomalies backed by SQLAlchemy ORM models and Pydantic v2 schemas.
- **FIFO / FEFO Batch Rotation (`src/wms/inventory/fifo.py`)** — Transaction-safe batch consumption ordering with audit-trail transactions and stock availability validation.
- **NFC Automated Gate Entry (`src/wms/gate_entry/nfc_processor.py`)** — Gate-entry workflow supporting PN532, ACR122U, and `SIMULATED` NFC reader modes.
- **Anomaly Detection (`src/wms/models/Anomaly.py`)** — Hybrid statistical, Isolation Forest, Local Outlier Factor, and forecast-residual anomaly scoring over inventory and movement data.
- **Demand Forecasting & Replenishment (`src/wms/models/forecasting.py`, `src/wms/replenishment/auto_replenish.py`)** — Time-series forecasting pipeline (Linear Regression and Random Forest via scikit-learn out of the box, with optional Prophet / XGBoost / SARIMAX fallbacks) feeding automated reorder logic.
  - For the standalone, rebuilt demand-forecasting benchmarks (Prophet / 0.73 RMSSE evaluation), see [**inventory-demand-forecasting**](https://github.com/ShawSAM37/inventory-demand-forecasting).
- **Security (`src/wms/auth/`)** — JWT token authentication, bcrypt password hashing, Role-Based Access Control (Admin, Manager, Worker, Viewer), OWASP security headers, and rate-limiting middleware.
- **Live KPI Dashboards (`src/wms/dashboard/`, `src/wms/reporting/`)** — Streamlit operations and ML dashboards tracking 20+ warehouse KPIs (stock levels, turnover, expiry alerts, supplier performance, storage utilization, FIFO efficiency).
- **Containerized Deployment & CI** — Multi-stage non-root `Dockerfile`, `docker-compose.yml` (PostgreSQL, Redis, FastAPI backend, Streamlit frontend, ML scheduler worker), and GitHub Actions CI.

## Architecture

```text
FastAPI (src/wms/main.py)
├── api/             REST CRUD endpoints + ML endpoints
├── auth/            JWT authentication, RBAC permissions, security middleware
├── inventory/       SQLAlchemy ORM models, Pydantic schemas, FIFO consumption
├── gate_entry/      NFC (PN532 / ACR122U / simulated) check-in processor
├── replenishment/   Reorder point & forecast-driven replenishment engine
├── reporting/       KPI calculations and reporting endpoints
├── models/          Demand forecasting, Isolation Forest anomaly detection, scheduler
├── data_ingestion/  Synthetic warehouse data generator
├── dashboard/       Streamlit operations & ML dashboards
└── PostgreSQL · Redis
```

## Repository Layout

```text
src/wms/
├── api/             REST API endpoints (endpoints.py, ml_endpoints.py)
├── auth/            JWT auth, RBAC authorization, security middleware
├── dashboard/       Streamlit dashboards, charts, API client, Dockerfile.dashboard
├── data_ingestion/  Synthetic data generator
├── gate_entry/      NFC gate entry processor
├── inventory/       ORM models, schemas, FIFO logic
├── models/          Anomaly.py, forecasting.py, scheduler.py
├── replenishment/   Automated replenishment engine
├── reporting/       KPI calculations, schemas, reporting router
├── shared/          Shared domain enums (StorageType, TransactionType, UserRole, ...)
└── utils/           Database session management, config, in-memory cache
scripts/             PostgreSQL init script (init-db.sql)
tests/               Unit and integration test suites (pytest)
```

## Running Locally

### Python (offline with SQLite)

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt -r src/wms/dashboard/requirements-dashboard.txt

export PYTHONPATH=src
export JWT_SECRET_KEY="replace-with-a-random-local-secret"
uvicorn wms.main:app --reload --port 8000
```

Run the Streamlit dashboard in a second terminal:

```bash
streamlit run src/wms/dashboard/dashboard.py --server.port 8501
```

### Docker Compose

```bash
cp .env.example .env       # set JWT_SECRET_KEY and local passwords
docker compose up --build  # API on :8000, Streamlit dashboard on :8501
```

Optional Prometheus/Grafana services are gated behind `--profile monitoring` and require supplying your own `./monitoring/` config files.

## Verification & Tests

All tests run offline against an in-memory SQLite database with no external services required:

```bash
python -m compileall -q src tests
pytest
```

Verified locally and in GitHub Actions CI: **94 tests passing** covering FIFO batch consumption, FastAPI CRUD & validation endpoints, JWT/RBAC/middleware, Isolation Forest anomaly detection, and dashboard components.

## Known Limitations

- Prototype built during an internship; not hardened for unassisted production deployment without environment-specific secrets management, TLS termination, and database migrations (Alembic).
- `Prophet`, `XGBoost`, and `statsmodels` are optional dependencies; the core `requirements.txt` installs scikit-learn models by default.
- Placeholder directories (`configs/`, `data/`, `docs/`, `k8s/`, `notebooks/`) contain README notes only; production manifests and datasets are intentionally excluded.

## Links

- Portfolio: [shawsam37.github.io](https://shawsam37.github.io/)
- Rebuilt forecasting benchmarks: [ShawSAM37/inventory-demand-forecasting](https://github.com/ShawSAM37/inventory-demand-forecasting)
- Follow-up Sandvik project: [ShawSAM37/Sandevistan-MultiAgentic](https://github.com/ShawSAM37/Sandevistan-MultiAgentic)

## License

MIT — see [LICENSE](LICENSE).
