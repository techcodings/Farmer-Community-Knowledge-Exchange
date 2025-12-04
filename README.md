
---
title: Farmer Community Knowledge Exchange
emoji: 🌱
colorFrom: green
colorTo: blue
sdk: docker
app_file: app.py
pinned: false
license: mit
---

# Farmer Community Knowledge Exchange — Feature 13 (Prototype)

This is a Flask prototype for a **Farmer Community Knowledge Exchange** platform. It demonstrates:
- Farmer-submitted observations (text + image upload)
- Community alerts, comments, and collaborative threads
- Interactive map of community-reported events (synthetic NDVI/overlay)
- Simple moderation & alert aggregation
- Model stubs for multimodal fusion, GNN, and RL-driven dissemination (placeholders)
- Endpoints for submitting observations, fetching events, and posting comments

**Notes:** This prototype uses synthetic data and file-based storage for simplicity. Replace with a proper database, cloud storage, and real ML models for production.

## Quick start (local)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
# App runs on http://127.0.0.1:5001
```

## File layout
```
├─ app.py
├─ requirements.txt
├─ Dockerfile
├─ README.md
├─ templates/
│  └─ index.html
├─ static/
│  ├─ main.js
│  └─ style.css
├─ data/
│  └─ synthetic_community.py
├─ uploads/    # images uploaded via the web UI
└─ models/
   ├─ multimodal_transformer.py
   ├─ gnn_knowledge.py
   └─ rl_connectx.py
```

## Deploy to Hugging Face Spaces
This repo includes a metadata block at the top of README (required by HF Spaces). Use the Dockerfile included if you choose a Docker-based Space.

