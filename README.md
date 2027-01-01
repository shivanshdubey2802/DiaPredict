# DiaPredict – Explainable Diabetes Risk Prediction & Health Analytics Platform

**Developer:** Shivansh Dubey – B.Tech, Electronics and Computer Science, Bhilai Institute of Technology, Durg, Chhattisgarh

> **Educational research tool only.** Model outputs are not clinically validated and must not be used for diagnosis or treatment decisions. Consult a qualified healthcare professional.

---

## 1. Architecture

```text
Tabular CSV (data/diabetes.csv or user-uploaded CSV)
  └──► src/preprocessing.py (schema validation, stratified 80/20 split, ZeroToNaN -> median -> StandardScaler)
         └──► src/train.py (5-fold stratified CV on TRAIN only) ──► models/*.joblib + training_report.json
                └──► src/ (evaluate, analytics, predict, explainability, research, robustness, efficiency, drift, experiments)
                       └──► src/agent/ (6 specialized agents, TF-IDF RAG, permission & audit log)

APTOS 2019 Fundus Images (independent Computer Vision pipeline)
  └──► src/vision/ (dataset validation, EfficientNet-B0 transfer learning, Grad-CAM, quality/perturbation lab)

Backend: FastAPI REST API (backend/main.py, routes.py, vision_routes.py, agent_routes.py)
Frontend: React 18 + TypeScript + Vite + Tailwind CSS + Recharts + Lucide React
```

---

## 2. Core Capabilities

### Advanced AI Modules
- **Agentic AI Research Assistant (`src/agent/`, `AgentAssistantPage.tsx`):**
  - 6 specialized agents: **Dataset Analysis**, **Model Evaluation**, **Explainability**, **Research Experiment**, **Computer Vision Research**, and **Research Reporting**.
  - Controlled sequential task decomposition (`execution_timeline`), grounded TF-IDF RAG (`rag_sources`), tool timeout handling, structured report preview, and persistent audit log (`agent_audit_log.json`).
  - Strict safety separation: read-only vs. state-changing (`log_isolated_experiment` requires explicit confirmation + authorization token) and permanent blocking of destructive requests.
- **Computer Vision Research Lab (`src/vision/`, `VisionLabPage.tsx`):**
  - Independent PyTorch **EfficientNet-B0** pipeline for 5-class diabetic retinopathy severity grading (0: No DR to 4: Proliferative DR) on APTOS 2019.
  - Dataset validator (CSV schema, image readability, corrupt/duplicate detection), training-only augmentation, class-weighted loss, early stopping, **Grad-CAM** overlays, per-class OvR ROC-AUC, training/validation loss curves, and experiment comparison.
  - Honest pending-state gating: never fabricates predictions, metrics, or Grad-CAM heatmaps when the dataset or checkpoint is absent.

### Dynamic Tabular ML & Reliability Labs
- **Dynamic Dataset & Overview Integration:** Upload any valid binary numeric CSV in **Dataset Explorer** (or load the sample Pima dataset). Automatically invalidates stale models until retrained.
- **Model Comparison & Explainable AI:** Logistic Regression, Random Forest, and Platt-calibrated RBF SVM with ROC-AUC, **PR-AUC**, confusion matrices, interactive threshold slider, Brier calibration curves, permutation importance, exact 256-coalition interventional Shapley values, and what-if curves.
- **Robustness, Efficiency, Drift & Experiments:** Controlled Gaussian noise & missingness stress tests, measured latency/size/memory benchmarks, PSI + KS covariate drift monitoring, and reproducible experiment verification (`experiments.json`).
- **Model Card, Research Profile & Exports:** Synchronized with live experiment metadata with CSV, JSON, and PDF exports (`reportlab`).

---

## 3. Running Locally (Windows PowerShell)

### Backend (FastAPI)
```powershell
cd Shivansh_diapredict
pip install -r requirements.txt
python -m src.train            # optional: models/ already included; retrains automatically if sklearn version differs
python -m pytest -q            # run full backend, vision, and agent test suite
uvicorn backend.main:app --reload --port 8000
```

### Frontend (React + Vite)
In a second terminal:
```powershell
cd Shivansh_diapredict\frontend
npm install
copy .env.example .env         # sets VITE_API_URL=http://localhost:8000
npm run dev                    # opens http://localhost:5173
```

### Portfolio Screenshots
With both backend (`:8000`) and frontend (`:5173`) running, you can capture clean full-page screenshots for LinkedIn/GitHub using:
```powershell
python scripts/capture_screenshots.py
```

---

## 4. Deployment

### Backend on Render
1. Create a Web Service pointing to `Shivansh_diapredict` (or use `render.yaml`).
2. **Build command:** `pip install -r requirements.txt`
3. **Start command:** `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
4. Set `CORS_ORIGINS` to your deployed frontend URL.

### Frontend on Vercel / Netlify
1. Set root directory to `frontend`.
2. **Build command:** `npm run build` | **Output directory:** `dist`
3. Set `VITE_API_URL` to your deployed FastAPI URL. `frontend/vercel.json` is included for SPA routing.

---

## 5. Dataset Attribution & Limitations
- **Pima Indians Diabetes Database** (NIDDK; Smith et al., 1988) – 768 records, 8 numeric features, 1 binary target (`Outcome`), single demographic cohort (women aged 21+ of Pima Indian heritage).
- **APTOS 2019 Blindness Detection** (Kaggle / Aravind Eye Hospital) – non-commercial educational/research use under Kaggle competition rules; raw dataset files are not redistributed in this repository.
- Models are research prototypes without external clinical validation; predicted probabilities are model scores, not clinical risk percentages.
