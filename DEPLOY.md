# GeoVision AI (`Project_1`) — Global Cloud Deployment Guide (GitHub + Render + PostgreSQL)

A battle-tested, step-by-step deployment guide based on the **actual verified live deployment** of `Project_1` on **Render** (`https://xyz-nlo1.onrender.com`) with **Cloud PostgreSQL 18** and **GitHub CI/CD Auto-Deploy**.

> **Security Note:** Never commit `.env` or paste real `DATABASE_URL` passwords into GitHub, chat, screenshots, or projector slides.

---

## Live Production URLs (Same URL Serves Website + API!)

| Resource | URL |
|---|---|
| **Live Website (Image + Video Player + DB Analytics)** | `https://xyz-nlo1.onrender.com` |
| **Swagger OpenAPI Docs** | `https://xyz-nlo1.onrender.com/docs` |
| **Health Check (Verify Model + PostgreSQL)** | `https://xyz-nlo1.onrender.com/health` |
| **Image Predictions History (API → DB)** | `https://xyz-nlo1.onrender.com/predictions` |
| **Video Analysis History (API → DB)** | `https://xyz-nlo1.onrender.com/videos` |
| **Live Analytics Stats (API → DB)** | `https://xyz-nlo1.onrender.com/stats` |

*(No separate frontend deploy needed — FastAPI serves `frontend/index.html` directly at `/`!)*

---

## Step 1: Pre-Deploy Checks (Local Project)

1. Confirm your trained model exists inside `artifacts/`:
   - `artifacts/geovision_resnet18.pt` (**42.73 MB** — safely under GitHub's 100 MB limit)
   - `artifacts/model_metadata.json`
2. Ensure `.gitignore` **tracks `artifacts/`** (already configured):
   ```gitignore
   # artifacts/*
   # !artifacts/.gitkeep
   ```
   While keeping `.env`, `*.db`, `.venv/`, and `data/*` **excluded**.
3. Ensure `app/database.py` rewrites `postgres://` and `postgresql://` → **`postgresql+psycopg2://`** (already configured — **critical fix for SQLAlchemy 2.1+**!).

---

## Step 2: Push Code & Trained Model to GitHub

Create an empty public repo on **[github.com/new](https://github.com/new)** (do NOT check README / `.gitignore` / license), then run:

```bat
cd /d "E:\Project Demo\Project_1"
git init
git add .
git status
```
Check `git status`: confirm `artifacts/geovision_resnet18.pt` and `artifacts/model_metadata.json` **ARE staged**, and `.env`, `geovision.db`, `.venv/`, and `data/` are **NOT staged**.

Then commit & push:
```bat
git commit -m "Deploy GeoVision AI: Image + Video + Grad-CAM + FastAPI + SQLAlchemy"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<REPO_NAME>.git
git push -u origin main
```
*(Note: Always run `git commit` BEFORE `git push`, otherwise Git throws `error: src refspec main does not match any`!)*

---

## Step 3: Create Free Cloud PostgreSQL Database on Render

1. Open **[render.com](https://render.com)** → Sign in with **GitHub**.
2. Click **New + → PostgreSQL**.
3. Fill in:
   - **Name:** `geovision-db` *(or `xyz-db`)*
   - **Region:** **Oregon (US West)** *(must match your Web Service region!)*
   - **Compute:** Click **`$0 / month — Free`** (`0.1 CPU | 256 MB RAM`) — *do NOT leave the paid `$6/month` plan selected!*
   - **PostgreSQL Version:** `18` (default)
4. Click **Create Database** and wait for status **`available`**.
5. Under **Connections**, click the **Copy** icon next to **`Internal Database URL`** (starts with **`postgresql://`**, NOT `https://dashboard.render.com/...`!).

> **Note:** Render Free PostgreSQL databases expire after **30 days**.

---

## Step 4: Deploy FastAPI Web Service on Render

1. Click **New + → Web Service** → select your GitHub repo.
2. Fill in these exact values:

| Field | Exact Value |
|---|---|
| **Region** | **Oregon (US West)** *(same as your database!)* |
| **Branch** | `main` |
| **Language / Runtime** | **`Python 3`** *(Switch from `Docker`! Saves 2+ GB CUDA download & RAM)* |
| **Build Command** | `pip install --upgrade pip && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt psycopg2-binary` |
| **Start Command** | `uvicorn app.main:app --host 0.0.0.0 --port $PORT` |
| **Compute / Instance Type** | **`Free` ($0 / month, 512 MB RAM)** |

3. Add these **4 Environment Variables**:

| Key | Value |
|---|---|
| `PYTHON_VERSION` | `3.11.9` |
| `DATABASE_URL` | `<PASTE_INTERNAL_DATABASE_URL>` *(starts with `postgresql://`)* |
| `CONFIDENCE_REVIEW_THRESHOLD` | `0.70` |
| `CORS_ORIGINS` | `*` |

4. Confirm total shows **`$0 / month`** → click **Deploy Web Service**.

---

## Step 5: Verify Live Deployment

1. Open `https://<YOUR_URL>.onrender.com/health` and confirm:
   ```json
   {
     "status": "healthy",
     "model_loaded": true,
     "database_connected": true,
     "database_backend": "postgresql"
   }
   ```
2. Open `https://<YOUR_URL>.onrender.com` in any browser (laptop or phone on 5G!) and test **Image Analysis**, **Grad-CAM**, and **Submit Feedback**.
3. Test from **any student's terminal** (`curl.exe` on Windows PowerShell):
   ```bat
   curl.exe -X POST "https://<YOUR_URL>.onrender.com/predict?top_k=3&include_gradcam=false" -F "file=@D:\Image\River_53.jpg"
   ```
4. Or update **line 19** in [scripts/call_api_demo.py](scripts/call_api_demo.py):
   ```python
   API_URL = "https://<YOUR_URL>.onrender.com"
   ```
   and run `python scripts/call_api_demo.py`!

---

## Step 6: CI/CD Auto-Deploy (Every Future Update!)

Any time you edit code locally:
```bat
git add .
git commit -m "Describe your change"
git push
```
Render automatically detects the push, rebuilds, and redeploys your live site in ~2–3 minutes!

---

## Common Issues & Exact Fixes We Solved

| Error / Gotcha | Cause | Exact Fix |
|---|---|---|
| `error: src refspec main does not match any` | `git commit` was skipped | Run `git commit -m "..."` first, then `git push -u origin main` |
| Render autofills **Docker** | Detects `Dockerfile` in repo root | Switch **Language** dropdown to **`Python 3`** and use CPU-only PyTorch Build Command |
| `$10.50 / month` shown on DB page | Paid compute/storage selected by default | Click **`$0 / month — Free`** compute plan before clicking Create Database |
| `ModuleNotFoundError: No module named 'psycopg'` | **SQLAlchemy 2.1+** defaults bare `postgresql://` to `psycopg` v3 | Rewrite `postgres://` and `postgresql://` → **`postgresql+psycopg2://`** in `app/database.py` |
| `dashboard.render.com/...` shared with students | Wrong URL (private admin page!) | Copy the public **`https://<name>.onrender.com`** link under the Web Service title |
| First request takes ~30–50s | Free tier sleeps after 15 min idle | Normal free-tier cold start — open `/health` once right before class starts! |
| Out-of-memory during heavy **video** annotation | Render Free has **512 MB RAM** | Use **Image** demo on Render Free, OR deploy to **Hugging Face Spaces (Docker, 16 GB free RAM)** |

---

## Security Reminder After Class
- If a `DATABASE_URL` or password is ever shown on a projector, screenshot, or chat:
  1. Open your Postgres DB on Render → **Credential Rotation** → create a new password / delete the old one.
  2. Paste the new **Internal Database URL** into your Web Service's `DATABASE_URL` environment variable → Render restarts cleanly.
- **Note on `Project_2` & `Project_3`:** Both run effortlessly on Render Free (no heavy PyTorch!), and just need the same `postgresql+psycopg2://` rewrite in their `app/database.py` before deploying.
