---
title: LandScan AI Worker
emoji: 🛰️
colorFrom: emerald
colorTo: slate
sdk: docker
app_port: 7860
---

# LandScan AI Worker

FastAPI inference worker running **SAM 2.1 Tiny** segmentation, spectral crosswalk/road filtering, and Voronoi urban parcel regularization, persisting GeoJSON results directly to **MongoDB Atlas**.

## Required Space Secrets
* `MONGODB_URI`: MongoDB Atlas connection string
* `MONGODB_DB_NAME`: `landscan_ai`
* `WORKER_SECRET_KEY`: Shared secret matching `X-Worker-Secret` from the Render web app
