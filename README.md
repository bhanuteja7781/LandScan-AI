# LandScan AI — Automated Drone Land & Cadastral Mapping

**LandScan AI** is a browser-based Web-GIS platform that turns aerial drone orthophotos (`.tif` / `.tiff`) into clean, georeferenced property maps—automatically extracting **Buildings**, **Roads**, and **Land Plots** with interactive corner editing and one-click **GeoJSON** / **Shapefile (`.zip`)** exports.

---

## Key Features

* **Two-Stage Cadastral AI Engine (`ai_worker/cadastral_engine.py`):**
  * **Strict Nodata Removal:** Flood-fills border-connected padding (`R,G,B < 25`), erodes edges by `4px`, and generates a transparent 4-channel **RGBA PNG** overlay.
  * **Domain Semantic Segmentation:** Tiled `512×512` sliding-window inference (`25%` overlap) using a fine-tuned `UnetPlusPlus (resnet34)` checkpoint (`CUSTOM_CADASTRAL_WEIGHTS`) or pretrained `nvidia/segformer-b2-finetuned-ade-512-512` + radiometric cues and SAM 2.1 nadir isolation.
  * **Prompted SAM 2.1 Refinement:** Refines detected roof footprints using `SAM("sam2.1_t.pt")` bounding-box + center-point prompts.
  * **CAD Orthogonal Regularization & Topological Subdivision:** Squares building corners in local UTM (`#BLD-0001`), extracts road corridors (`#RD-0001`), and subdivides remaining valid land into non-overlapping **Land Plots** (`#PLT-0001`, `>= 80 m²`).
* **Interactive Web-GIS Workspace (`/workspace/`):**
  * Full-bleed Leaflet map with Esri Satellite / OpenStreetMap toggle, live cursor coordinates, and drone photo **Opacity Slider (`0%–100%`)**.
  * Layer toggles (`Land Plots`, `Buildings`, `Roads`), **Leaflet-Geoman** vertex corner editing, live UTM area (`m²`) & perimeter (`m`) recalculation, and **GeoJSON / Shapefile `.ZIP`** export.
* **Persistent MongoDB Atlas Storage & Auth:**
  * Stores users (`db.users`), surveys (`db.surveys`), `2dsphere`-indexed GeoJSON parcels (`db.parcels`), and dynamic worker URLs (`db.system_config`) in **MongoDB Atlas**, paired with signed-cookie sessions.

---

## Architecture

```
Browser (Leaflet + Geoman + Tailwind)
   │  HTTPS (REST APIs / GeoJSON)
   ▼
Django Web App (Render / Local) ──► SQLite (Local User/Profile Cache)
   │                                  ▲
   │  MongoDB Atlas (db.users,        │ Signed-Cookie Sessions
   │  db.surveys, db.parcels,         │
   │  db.system_config) ◄─────────────┴──────────────────┐
   │                                                     │
   │  POST /process-survey (.tif + survey_id)            │
   ▼                                                     │
AI Inference Worker (Google Colab T4 GPU / Local) ───────┘
  (FastAPI + SegFormer / UNet++ + SAM 2.1 + Shapely)
```

---

## Local Setup (Windows PowerShell)

1. **Clone the repository & create a virtual environment:**
   ```powershell
   git clone https://github.com/bhanuteja7781/LandScan-AI.git
   cd LandScan-AI
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and set your `SECRET_KEY`, `MONGODB_URI`, and `MONGODB_DB_NAME=landscan_ai` (leave `AI_WORKER_URL=` empty for local inference).

3. **Run migrations & start the server:**
   ```powershell
   .\.venv\Scripts\python.exe manage.py migrate
   .\.venv\Scripts\python.exe manage.py runserver
   ```
   Open `http://127.0.0.1:8000/` in your browser.

---

## Cloud Deployment (Render + Google Colab Free GPU)

1. **Web App on Render (`render.yaml`):**
   * Connect this GitHub repository to Render (uses `requirements-render.txt` and `runtime.txt` pinned to `python-3.11.11`—zero PyTorch/GDAL bloat).
   * Set `MONGODB_URI`, `MONGODB_DB_NAME`, and `WORKER_SECRET_KEY` in Render Environment Variables.
2. **GPU Worker on Google Colab (`LandScan_Colab_Worker.ipynb`):**
   * Open `LandScan_Colab_Worker.ipynb` in Google Colab with a **T4 GPU** runtime.
   * Run **Cell 1**, fill in **Cell 2** (`MONGODB_URI`, `WORKER_SECRET_KEY`, `RENDER_APP_URL`), and run **Cell 3** to launch the FastAPI worker + Cloudflare Tunnel and auto-register with Render.

---

## Fine-Tuning Your Own Model (`Train_Cadastral_Colab.ipynb`)

* Open `Train_Cadastral_Colab.ipynb` on a Colab T4 GPU to train a 4-class (`Background`, `Building`, `Road`, `Land Plot`) `UnetPlusPlus (resnet34)` model on Hugging Face aerial datasets and/or your own exported `.tif` + `.geojson` pairs (`training/finetune_cadastral.py`).
* Plug the resulting `landscan_cadastral_best.pt` path into `CUSTOM_MODEL_REPO_OR_PATH` in `LandScan_Colab_Worker.ipynb`.

---

## Project Structure

```
├── ai_worker/                  # FastAPI GPU worker & cadastral AI engine
│   ├── app.py
│   ├── cadastral_engine.py
│   └── requirements.txt
├── cadastral_ai/               # Django project settings & root URLs
├── mapper/                     # Core web app, MongoDB backend, views & UI
│   ├── ai_pipeline/runner.py   # Remote Colab/Render dispatcher + local fallback
│   ├── auth_backend.py         # Permanent MongoDB authentication backend
│   ├── mongo.py                # PyMongo client singleton
│   ├── static/mapper/js/       # Leaflet + Geoman interactive GIS editor
│   └── templates/mapper/       # Landing, Auth, Workspace & Account Hub templates
├── training/                   # 4-class boundary-aware fine-tuning suite
│   └── finetune_cadastral.py
├── LandScan_Colab_Worker.ipynb # One-click Colab GPU inference worker
├── Train_Cadastral_Colab.ipynb # One-click Colab GPU fine-tuning notebook
├── render.yaml                 # Render web service blueprint
├── requirements.txt            # Full local dependencies
└── requirements-render.txt     # Lightweight Render web dependencies
```
