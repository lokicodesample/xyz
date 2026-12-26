# GeoVision AI (`Project_1`) — Complete Classroom Teaching Guide
**KCT AI/ML Teaching Series | Session 1 (Local + LAN + SQLite) & Session 2 (Global Cloud Deployment on Render + PostgreSQL)**

> Keep this file open during class and run every command **one by one** from top to bottom.

---

# PART A — SESSION 1 (End-to-End Build, Notebook, API, Video & Wi-Fi LAN)

## Step 1: Go to Project Folder & Create Conda Environment
```bat
cd /d "E:\Project Demo\Project_1"
conda create -n geovision python=3.11 -y
conda activate geovision
conda env list
```
**Tell students:**
- Never install all projects inside `(base)` — different AI projects need different package versions.
- Prompt changes from `(base)` → `(geovision)`.

---

## Step 2: Install Packages & Connect Environment to Jupyter Notebook
```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name=geovision --display-name="GeoVision AI (geovision)"
jupyter kernelspec list
```
**Tell students:**
- `ipykernel install` registers this Conda environment inside Jupyter Notebook's **Kernel** dropdown.

---

## Step 3: Run the Complete Jupyter Notebook
```bat
jupyter notebook notebooks/01_geovision_end_to_en.ipynb
```
1. Select Kernel: **Kernel → Change Kernel → `GeoVision AI (geovision)`**
2. Walk through **Steps 1 → 12**:
   - **Steps 1–2:** Reproducibility (`SEED=42`), CPU/GPU check, download **EuroSAT** (27,000 images, 10 classes)
   - **Steps 3–4:** EDA, RGB channel stats, class distribution charts, 10×3 satellite grid, **Spectral RGB Reflectance**
   - **Step 5:** Stratified 70/15/15 split **before** transforms (**no data leakage!**)
   - **Step 6:** **Two-Phase ResNet-18 Transfer Learning** (frozen probe → unfreeze `layer3`+`layer4`, `FAST_DEMO_MODE=True` → **93.07% val acc** in ~4.7 min on CPU!)
   - **Step 7:** Test metrics (**90.93% acc**, **91.00% Macro-F1**, **98.67% Top-2**, **0.9947 ROC-AUC**), Confusion Matrix, **Error Analysis (`River` ↔ `Highway`!)**
   - **Step 8:** **Grad-CAM Explainability** using shared `app/gradcam.py` (**zero train-serve skew!**)
   - **Steps 9–10:** Save `artifacts/geovision_resnet18.pt` (42.73 MB) + `artifacts/model_metadata.json`, reload from disk & test samples
   - **Step 12:** **Video / Flyover Analysis** + **Playable Live AI Video Player** (`data/output_sample.mp4`)

---

## Step 4: Start the Real-Time FastAPI Server (Localhost + Same Wi-Fi LAN)
```bat
conda activate geovision
cd /d "E:\Project Demo\Project_1"
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
*(Keep this terminal running!)*

### Find Your Real Wi-Fi IP Address
Open a **second Anaconda Prompt**:
```bat
ipconfig
```
Look under **`Wireless LAN adapter WiFi:` → `IPv4 Address`** (example from class: `192.168.0.196`).

### Allow Port `8000` in Windows Firewall (Run ONCE as Administrator)
```bat
netsh advfirewall firewall add rule name="KCT GeoVision API 8000" dir=in action=allow protocol=TCP localport=8000
```

### URLs to Open Live in Class
| Purpose | Your Laptop (Localhost) | Students on Same Wi-Fi |
|---|---|---|
| **Web UI (Image + Video Player)** | `http://127.0.0.1:8000` | `http://192.168.0.196:8000` |
| **Swagger API Docs** | `http://127.0.0.1:8000/docs` | `http://192.168.0.196:8000/docs` |
| **Health Check** | `http://127.0.0.1:8000/health` | `http://192.168.0.196:8000/health` |
| **SQL Image Logs (via API)** | `http://127.0.0.1:8000/predictions` | `http://192.168.0.196:8000/predictions` |
| **SQL Video Logs (via API)** | `http://127.0.0.1:8000/videos` | `http://192.168.0.196:8000/videos` |
| **Live DB Stats (via API)** | `http://127.0.0.1:8000/stats` | `http://192.168.0.196:8000/stats` |

*(Always tell students: use **`http://`**, NOT `https://` on local Wi-Fi IPs!)*

---

## Step 5: Call the API From Terminal (Upload Image + Video) & Inspect SQL DB
In a **second Anaconda Prompt**:
```bat
conda activate geovision
cd /d "E:\Project Demo\Project_1"

:: Create optional 12-second multi-terrain demo video (if not created yet)
python scripts/create_demo_video.py

:: Clean student-friendly API client (Image + Video + Downloads Annotated MP4 + Stats)
python scripts/call_api_demo.py

:: Full API test suite (Health + Predict + Human Feedback + Stats)
python scripts/test_api.py

:: Inspect SQLite database tables directly (Admin only!)
python scripts/view_database.py
```

### One-Line `curl.exe` Commands (Students on Same Wi-Fi)
*(Always use **`curl.exe`** on Windows PowerShell!)*
```bat
:: Upload Image (clean readable JSON without base64 Grad-CAM string)
curl.exe -X POST "http://192.168.0.196:8000/predict?top_k=3&include_gradcam=false" -F "file=@D:\Image\River_53.jpg"

:: Upload Video
curl.exe -X POST "http://192.168.0.196:8000/predict/video?sample_every_sec=1.0&max_frames=12" -F "file=@C:\path\to\video.mp4"
```

**Architecture Lesson to Teach:**
```text
Student Laptop / Phone  ──HTTP──►  FastAPI Server  ──SQLAlchemy──►  SQLite / PostgreSQL
                                   (Gatekeeper!)                    (Private — NEVER exposed directly!)
```
- Students access database records **through the API** (`/predictions`, `/videos`, `/stats`) — never by directly opening `geovision.db`!
- Ask students: *"How do we protect `DELETE /predictions/{id}` in production?"* → **API Keys / JWT Authentication!**

---

# PART B — SESSION 2 (Global Cloud Deployment: GitHub + Render + Cloud PostgreSQL!)

**Goal:** Turn `http://192.168.0.196:8000` (same Wi-Fi only) into a **REAL permanent global HTTPS URL** like:
```text
https://geovision-ai-kct.onrender.com
```
backed by a **REAL Cloud PostgreSQL Database** — so **any student anywhere in the world** (mobile 5G, hostel Wi-Fi, home laptop) can call it 24×7!

---

## Step 1: Prepare Project for GitHub & Cloud Build (CRITICAL!)

### 1A. Make sure trained model files exist in `artifacts\`
```bat
dir "E:\Project Demo\Project_1\artifacts"
```
You MUST see:
- `geovision_resnet18.pt` (~42.73 MB — safely under GitHub's 100 MB limit!)
- `model_metadata.json`

### 1B. Edit `.gitignore` so `artifacts/` IS pushed to GitHub
Open **`E:\Project Demo\Project_1\.gitignore`** and comment out these 2 lines with `#`:
```gitignore
# artifacts/*
# !artifacts/.gitkeep
```
**Tell students:**
- We **DO** push: `app/`, `frontend/`, `scripts/`, `artifacts/`, `requirements.txt`, `Dockerfile`, `.env.example`
- We **DO NOT** push: `.venv/`, `.env` (secrets!), `geovision.db` (local DB), `data/` (94 MB raw dataset!)

### 1C. Verify Git is installed
```bat
git --version
```
*(If not installed: `winget install --id Git.Git -e`)*

---

## Step 2: Create a GitHub Repository & Push Your Code
1. Open **[github.com/new](https://github.com/new)**
2. Repository name: **`geovision-ai-kct`**
3. Visibility: **Public** *(easiest for free Render + students to read your code!)*
4. Leave README / `.gitignore` unchecked → click **Create repository**

Now run in Anaconda Prompt (inside `E:\Project Demo\Project_1`):
```bat
cd /d "E:\Project Demo\Project_1"
git init
git add .
git status
```
**Check `git status` before committing!** Confirm:
- `artifacts/geovision_resnet18.pt` **IS listed**
- `artifacts/model_metadata.json` **IS listed**
- `.env`, `geovision.db`, `.venv/`, `data/` are **NOT listed**

Then commit & push:
```bat
git commit -m "Deploy GeoVision AI: Image + Video + Grad-CAM + FastAPI + SQLAlchemy"
git branch -M main
git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/geovision-ai-kct.git
git push -u origin main
```
*(Refresh your GitHub repo page — all files + `artifacts/` should appear!)*

---

## Step 3: Create a Real Cloud PostgreSQL Database on Render
1. Open **[render.com](https://render.com)** → Sign in with **GitHub**
2. Click **New + → PostgreSQL**
3. Fill in:
   - **Name:** `geovision-db`
   - **Region:** Singapore *(closest to KCT / India!)*
   - **Instance Type:** **Free**
4. Click **Create Database**
5. Once status says **Available**, copy two values:
   - **Internal Database URL** → used by your Render Web Service (`DATABASE_URL`)
   - **External Database URL** → *optional demo:* open in **pgAdmin / DBeaver** to show students live cloud SQL rows!

**Tell students:**
- Look at `app/database.py` — **ZERO code changes** are needed to switch from SQLite to PostgreSQL because we used **SQLAlchemy ORM**!

---

## Step 4: Deploy FastAPI Web Service on Render
1. On Render, click **New + → Web Service**
2. Select your GitHub repo: **`geovision-ai-kct`**
3. Fill in:
   - **Name:** `geovision-ai-kct`
   - **Region:** Singapore *(same region as your DB!)*
   - **Branch:** `main`
   - **Runtime:** `Python 3`
   - **Build Command** *(uses CPU-only PyTorch so it builds much faster & uses less RAM!)*:
     ```bash
     pip install --upgrade pip && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt psycopg2-binary
     ```
   - **Start Command:**
     ```bash
     uvicorn app.main:app --host 0.0.0.0 --port $PORT
     ```
   - **Instance Type:** **Free**
4. Click **Advanced → Environment Variables** and add:
   | Key | Value |
   |---|---|
   | `PYTHON_VERSION` | `3.11.9` |
   | `DATABASE_URL` | *(Paste Render PostgreSQL **Internal Database URL**)* |
   | `CONFIDENCE_REVIEW_THRESHOLD` | `0.70` |
   | `CORS_ORIGINS` | `*` |
5. Click **Create Web Service** and watch the live build logs!
   - When you see `Initializing database tables...` → `Loaded GeoVision model (1.0.0) on cpu with 10 classes.` → `Your service is live 🎉`, you're done!

---

## Step 5: Verify Your Live Global URL (And Watch Students Call It From Anywhere!)
Your permanent global URL will look like:
```text
https://geovision-ai-kct.onrender.com
```
1. **Check Health (prove PostgreSQL is live!):**
   Open `https://geovision-ai-kct.onrender.com/health`
   Look for:
   ```json
   "status": "healthy",
   "model_loaded": true,
   "database_connected": true,
   "database_backend": "postgresql"
   ```
   *(Point out **`"database_backend": "postgresql"`** to your students!)*
2. **Share in the class WhatsApp / Teams group:**
   - **Global Web UI:** `https://geovision-ai-kct.onrender.com`
   - **Global Swagger Docs:** `https://geovision-ai-kct.onrender.com/docs`
3. **Students test from ANY laptop / phone / 5G network:**
   ```bat
   curl.exe -X POST "https://geovision-ai-kct.onrender.com/predict?top_k=3&include_gradcam=false" -F "file=@sample.jpg"
   ```
   Or in **[scripts/call_api_demo.py](file:///E:/Project%20Demo/Project_1/scripts/call_api_demo.py)**, change **ONLY line 19**:
   ```python
   API_URL = "https://geovision-ai-kct.onrender.com"
   ```
   and run `python scripts/call_api_demo.py`!
4. **Live Projector Moment:** Have 10–30 students upload satellite screenshots (try **KCT Campus Coimbatore** from Google Maps!) → click **Refresh DB** → every student's prediction flows live into **Cloud PostgreSQL**!

---

## Step 6: Show Auto-Deploy (CI/CD Bonus — 2 Mins!)
Make any tiny text edit in `frontend/index.html` (e.g., add `"KCT Live Demo"` to subtitle), then:
```bat
git add frontend/index.html
git commit -m "Update subtitle for KCT live demo"
git push
```
Render **automatically detects the push, rebuilds, and redeploys** with zero manual clicks!

---

## Important Free-Tier Notes & Heavy-RAM Backup
- **Render Free Tier (512 MB RAM):**
  - Services sleep after 15 min idle (first request takes ~30–50s to wake up).
  - PyTorch + ResNet-18 + Grad-CAM + OpenCV video annotation is close to 512 MB RAM — **image predictions** work best on free tier!
  - *(Note: `Project_2` NLP and `Project_3` MaintAI are tiny and run effortlessly on Render free tier!)*
- **If `Project_1` ever shows `Out of Memory (512 MB)` on Render:**
  - **Best FREE alternative for PyTorch:** **[Hugging Face Spaces](https://huggingface.co/spaces)** (SDK: **Docker**, **16 GB RAM & 2 vCPU FREE!**)
  - Steps: Create Docker Space → upload `Project_1` files (include `artifacts/`, `app/`, `frontend/`, `requirements.txt`, `Dockerfile`) → set `PORT=7860` and `DATABASE_URL=<Render/Neon PostgreSQL URL>` in **Space Settings → Variables & Secrets** → live URL: `https://<username>-geovision-ai.hf.space`!
- **Instant Zero-Signup Live Backup (if internet/Render build is slow during class):**
  ```bat
  winget install --id Cloudflare.cloudflared
  cloudflared tunnel --url http://127.0.0.1:8000
  ```
  Gives a temporary global HTTPS URL (`https://xxxx.trycloudflare.com`) forwarding straight to your laptop!

---

## After-Class Cleanup
1. Remove temporary LAN firewall rule (Admin prompt):
   ```bat
   netsh advfirewall firewall delete rule name="KCT GeoVision API 8000"
   ```
2. Remember: Render **Free PostgreSQL** databases expire after **30 days** — recreate or upgrade if teaching another batch later!
