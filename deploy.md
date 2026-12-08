# Deployment Guide (`ASC–DGSI` Backend & Frontend)

This guide covers deploying both the **FastAPI backend** (`src/api/main.py`) and the **React/Vite frontend** (`frontend/`) cleanly in production or on a cloud VM / PaaS.

---

## Architecture Overview

- **Backend (`Python 3.11`, `FastAPI` + `uvicorn`):**
  - Entry point: `src.api.main:app`
  - Endpoints:
    - `GET /api/health` (readiness check — startup includes a ~5s numba/pandapower warmup via FastAPI lifespan)
    - `GET /api/defaults`
    - `POST /api/assess`, `POST /api/screen`, `POST /api/plan`
    - `GET /api/results/{table_id}` & `GET /api/figures/{filename}`
    - `WS /ws/monitor` (live synthetic PMU stream + interactive fault/trip events)
- **Frontend (`React 18` + `TypeScript` + `Vite` + `Tailwind`):**
  - Builds static assets into `frontend/dist/` via `npm run build`
  - Uses `VITE_API_BASE_URL` (optional). When unset, calls same-origin `/api/*` and `/ws/monitor`. When set (e.g. `https://api.example.com`), REST calls go to `https://api.example.com/api/*` and WebSockets connect to `wss://api.example.com/ws/monitor`.

---

## Important Note on Generated Data & Results

In `.gitignore`, generated artifacts (`data/processed/*.parquet`, `reports/tables/*`, `reports/figures/*.png`) are excluded from Git to keep the repository lightweight.

Before starting the backend in a fresh environment (required for the **Results & Reproduction** tab `/api/results/all`):

```bash
# Fast ~2-minute build (500 stratified scenarios + tables + figures)
python -m src.data_gen.scenarios --fast --n-scenarios 500
python -m src.evaluation.tables
python -m src.evaluation.figures
python -m src.calibration.report
```

*(For the full paper-scale 5,000-scenario dataset, run `python -m src.data_gen.scenarios --n-scenarios 5000` instead of `--fast` — takes ~15 minutes on multi-core CPUs.)*

`config/calibrated.yaml` is already committed in the repository, so live assessment (`/api/assess`), screening (`/api/screen`), planning (`/api/plan`), and PMU monitoring (`/ws/monitor`) work immediately even before dataset generation finishes.

---

## Option A: Split PaaS Deployment (Render / Railway for Backend + Vercel / Netlify for Frontend)

### 1. Deploy the Backend (Render or Railway)

Create a Web Service pointing to your GitHub repository (`https://github.com/Ravirajm07/<repo-name>`):

- **Runtime:** Python `3.11`
- **Build Command:**
  ```bash
  pip install --upgrade pip && pip install .
  python -m src.data_gen.scenarios --fast --n-scenarios 500
  python -m src.evaluation.tables
  python -m src.evaluation.figures
  ```
- **Start Command:**
  ```bash
  uvicorn src.api.main:app --host 0.0.0.0 --port $PORT
  ```
- **Health Check Path:** `/api/health`
- **Resources:** Recommend at least **1–2 vCPU / 2 GB RAM** (`scipy`, `pandapower`, `numba`, `numpy`, and `matplotlib` are installed).
- **WebSockets:** Render and Railway both support `wss://` on standard web services automatically; verify your platform timeout allows idle WebSockets on `/ws/monitor`.

Note the deployed backend HTTPS URL, e.g. `https://asc-dgsi-api.onrender.com`.

*(CORS security note: [src/api/main.py](src/api/main.py) currently sets `allow_origins=["*"]` for convenience; restrict `allow_origins` to your deployed frontend URL before exposing publicly if needed.)*

### 2. Deploy the Frontend (Vercel or Netlify)

Import the same GitHub repository and set the root directory to **`frontend`**:

- **Framework Preset:** Vite
- **Root Directory:** `frontend`
- **Build Command:** `npm install && npm run build`
- **Output Directory:** `dist`
- **Environment Variable:**
  - `VITE_API_BASE_URL` = `https://asc-dgsi-api.onrender.com` *(no trailing slash)*

Deploy and open the assigned `https://...vercel.app` or `https://...netlify.app` URL.

---

## Option B: Single VPS / Docker + Nginx Reverse Proxy (Ubuntu / AWS EC2 / Azure VM)

When serving both frontend static files and the FastAPI backend behind Nginx on one domain, leave `VITE_API_BASE_URL` unset so all API and WebSocket requests stay same-origin over HTTPS/WSS.

### 1. Server Setup & Backend Service

```bash
git clone https://github.com/Ravirajm07/<repo-name>.git
cd <repo-name>

python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip && pip install .

# Generate evaluation tables & figures for the Results tab
python -m src.data_gen.scenarios --fast --n-scenarios 500
python -m src.evaluation.tables
python -m src.evaluation.figures
python -m src.calibration.report
```

Build the frontend bundle:

```bash
cd frontend
npm ci
npm run build
cd ..
```

Run FastAPI with `systemd` (save as `/etc/systemd/system/asc-dgsi.service`):

```ini
[Unit]
Description=ASC-DGSI FastAPI Backend
After=network.target

[Service]
User=www-data
WorkingDirectory=/opt/asc-dgsi
ExecStart=/opt/asc-dgsi/.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1
Restart=always

[Install]
WantedBy=multi-user.target
```

*(Keep `--workers 1` if `/ws/monitor` clients need shared in-process state, or scale horizontally for stateless `/api/assess` calls.)*

### 2. Nginx Configuration (Static Frontend + `/api` & `/ws` Proxy)

```nginx
server {
    listen 80;
    server_name your-domain.com;

    root /opt/asc-dgsi/frontend/dist;
    index index.html;

    location / {
        try_files $uri $uri/ /index.html;
    }

    location /api/ {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 120s;
    }

    location /ws/ {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_read_timeout 3600s;
    }
}
```

Enable HTTPS with Certbot:

```bash
sudo certbot --nginx -d your-domain.com
```

---

## Option C: Containerized Run (`Dockerfile` Reference)

If deploying via Docker (e.g., Cloud Run, Fly.io, ECS):

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml config/ src/ docs/ ./
# Copy full tree in practice: COPY . .
COPY . .

RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir . \
    && python -m src.data_gen.scenarios --fast --n-scenarios 500 \
    && python -m src.evaluation.tables \
    && python -m src.evaluation.figures

EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

*(For Cloud Run, allow ~15s startup probe timeout so the FastAPI lifespan warmup in [src/api/main.py](src/api/main.py) completes before health checks fail.)*

---

## Pre-Deploy Verification Checklist

```bash
# Backend lint + full pytest suite (unit, integrity, API, pipeline)
.venv/Scripts/ruff.exe check src tests
.venv/Scripts/pytest.exe -m "not e2e" -q

# Frontend TypeScript & production bundle check
cd frontend && npm run build
```
