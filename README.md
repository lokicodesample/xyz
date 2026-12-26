# Project 1: GeoVision AI — Satellite Land-Use Classification (Computer Vision)

An end-to-end **Computer Vision & MLOps** teaching project built for intelligent engineering students at **KCT**. Covers every stage from virtual environment setup and real satellite image ingestion to **ResNet-18 Transfer Learning**, **Grad-CAM visual explainability**, **model versioning**, **FastAPI real-time deployment**, **SQL database logging**, **human-in-the-loop feedback**, and an **interactive Web UI**.

## Dataset
- **EuroSAT (Sentinel-2 Satellite RGB)** — **27,000 real satellite images**, 10 land-use classes (`AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, `SeaLake`), downloaded automatically via `torchvision.datasets.EuroSAT` (~90 MB, no API key required!).

## Architecture
```text
[Jupyter Notebook]                          [Production Stack]
  1. Env Setup & Device Check                 FastAPI Server (app/main.py)
  2. Download EuroSAT & Export Samples          ├── GET  /               (Interactive Web UI)
  3. EDA & RGB Channel Statistics               ├── GET  /health         (Model + DB Status)
  4. Visualizations (Grid, Class Dist, Color)   ├── GET  /model/info     (Registry Metadata)
  5. Data Augmentation & Stratified Split       ├── POST /predict        (Image + Grad-CAM)
  6. ResNet-18 Transfer Learning                ├── POST /predict/batch  (Multi-Image API)
  7. Eval: CM, Per-Class F1, Top-k, Errors      ├── GET  /predictions    (Paginated SQL Logs)
  8. Grad-CAM Visual Explainability             ├── POST /predictions/{id}/feedback
  9. Save Checkpoint + Metadata JSON            ├── DEL  /predictions/{id}
 10. Reload Artifact & Sample Inference         └── GET  /stats          (Live Analytics)
                  │                                        │
                  └──► artifacts/geovision_resnet18.pt ────┤
                  └──► artifacts/model_metadata.json   ────┤
                                                           ▼
                                          SQLAlchemy ORM (SQLite default)
                                          Tables: model_registry,
                                                  prediction_logs,
                                                  feedback_logs
                                          (1-line .env switch → PostgreSQL / MySQL)
```

## Quick Start (Windows PowerShell)

### Step 1: Create Virtual Environment & Install Packages
```powershell
cd "E:\Project Demo\Project_1"
.\setup_env.ps1
.\.venv\Scripts\Activate.ps1
```
*(Or manually: `py -m venv .venv`, `.\.venv\Scripts\Activate.ps1`, `pip install -r requirements.txt`, `copy .env.example .env`)*

### Step 2: Run the Full Jupyter Notebook
```powershell
jupyter notebook notebooks/01_geovision_end_to_end.ipynb
```
- **CPU classroom mode:** leave `FAST_DEMO_MODE = True` (uses a balanced subset & trains in ~2–4 minutes on laptop CPU).
- **Full GPU / Colab mode:** set `FAST_DEMO_MODE = False` (all 27,000 images, ~96–98% test accuracy!).
- Executing all cells saves:
  - `artifacts/geovision_resnet18.pt`
  - `artifacts/model_metadata.json`
  - `data/sample_images/*.png` (1 sample per class for live API testing!)

### Step 3: Start the Real-Time API Server & Web UI
```powershell
uvicorn app.main:app --reload --port 8000
```
- Interactive Web UI: `http://127.0.0.1:8000`
- Swagger OpenAPI Docs: `http://127.0.0.1:8000/docs`

### Step 4: Call the API & Inspect the SQL Database
In a **second terminal** (with `.venv` activated):
```powershell
python scripts/test_api.py
python scripts/view_database.py
```
Or with `curl`:
```powershell
curl -X POST "http://127.0.0.1:8000/predict?top_k=5&include_gradcam=true" ^
     -F "file=@data/sample_images/Forest.png"
```

### Step 5: Connect PostgreSQL or MySQL (Optional Production Upgrade)
1. `pip install psycopg2-binary` (PostgreSQL) or `pip install pymysql` (MySQL)
2. Edit `.env`:
   ```env
   DATABASE_URL=postgresql://postgres:yourpassword@localhost:5432/geovision_db
   ```
3. Restart `uvicorn` — SQLAlchemy automatically creates all 3 relational tables!

### Docker Deployment (Bonus)
```bash
docker build -t geovision-ai .
docker run -p 8000:8000 geovision-ai
```

## Key Engineering Lessons for Top Students
1. **Preventing Train-Serve Skew:** `app/gradcam.py` is imported identically by both the notebook and the API.
2. **Transfer Learning Strategy:** Two-phase training — linear probe (frozen backbone) first, then differential learning rates for fine-tuning `layer3`/`layer4`.
3. **Explainable Vision AI:** Grad-CAM reveals *why* the CNN misclassified `HerbaceousVegetation` vs `Pasture` or `AnnualCrop` vs `PermanentCrop`.
4. **Human-in-the-Loop (HITL) MLOps:** Low-confidence predictions (`< 0.70`) are auto-flagged in the DB, and expert corrections compute **live production accuracy**.

## Viva Questions & Extension Challenges
- **Why does `model.eval()` matter during inference and Grad-CAM?** (Freezes BatchNorm running stats & disables Dropout.)
- **Why use CosineAnnealingLR and label smoothing?**
- **Challenge 1:** Swap `ResNet18` for `EfficientNet-B0` or `ViT-Tiny` and benchmark latency vs macro-F1.
- **Challenge 2:** Export the checkpoint to **ONNX** (`torch.onnx.export`) and compare CPU inference speed using `onnxruntime`.
- **Challenge 3:** Build a **scheduled retraining pipeline** triggered when `live_accuracy` in `/stats` drops below 90%.
