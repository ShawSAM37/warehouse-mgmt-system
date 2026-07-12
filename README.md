# Warehouse Management System (WMS-ML)

An AI-driven warehouse management prototype: inventory, automated gate entry,
demand forecasting, and anomaly detection behind a secured FastAPI backend,
with live Streamlit dashboards.

Built during my Cloud & Data Engineering internship at **Sandvik Rock Tools**
(May–Jul 2025). This public repo contains only the application code — no
company data.

## Highlights

- **Demand forecasting** — Prophet + XGBoost ensemble, ~7.8% MAPE on a 30-day
  horizon, feeding replenishment planning
- **Real-time anomaly detection** — Isolation Forest over inventory and
  movement metrics
- **NFC gate entry** — PN532-based automated check-in, replacing manual gate
  logging (~60% faster check-ins)
- **FIFO/FEFO automation** — expiry-aware picking and stock rotation
- **Security** — JWT authentication with role-based access control middleware
- **Performance** — P95 latency ≈280 ms under load (Dockerized deployment)
- **Live KPI dashboards** — 20+ warehouse metrics in Streamlit

## Architecture

```
FastAPI (JWT + RBAC middleware)
├── inventory / replenishment / quality / reporting modules
├── ML: forecasting (Prophet + XGBoost) · anomaly (Isolation Forest)
├── gate_entry: NFC (PN532) check-in service
├── PostgreSQL · Redis (cache + rate limiting)
└── Streamlit dashboards (main + ML)
```

## Repo layout

```
src/wms/
├── api/             REST endpoints (+ dedicated ML endpoints)
├── auth/            JWT authentication, RBAC authorization, middleware
├── anomaly/         Isolation Forest anomaly detection
├── data_ingestion/  loaders + synthetic data generator
├── gate_entry/      NFC-based automated gate entry
├── inventory/       stock management, FIFO/FEFO
├── replenishment/   forecast-driven reorder planning
├── quality/         quality-control workflows
├── reporting/       KPI aggregation
├── dashboard/       Streamlit apps (operations + ML)
└── shared/, utils/  common models and helpers
notebooks/           ML experimentation
tests/               unit + integration tests
k8s/                 Kubernetes manifests
```

## Running locally

```bash
cp .env.example .env      # adjust ports/credentials
docker-compose up         # API on :8000, dashboard on :8501
```

## Status

Internship prototype under continued development — hardening tests and CI is
the current focus. Related follow-up project: my
[Sandevistan multi-agent RAG system](https://github.com/ShawSAM37/Sandevistan-MultiAgentic),
built at Sandvik the following summer.
