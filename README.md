---
title: Student Feedback Analytics API
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: docker
---

# Student Feedback Analytics API

FastAPI backend for the Student Feedback Analytics static frontend.

## Deploy on Render

1. Upload this folder to a GitHub repository.
2. In Render, choose **New + → Web Service**, then connect the repository.
3. Use these settings:
   - Runtime: Python
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - Instance type: Free
4. In **Environment**, add `HF_TOKEN` with a Hugging Face access token that has permission to call Inference Providers.
5. Deploy. Check `https://YOUR-SERVICE.onrender.com/health`.

## API

- `GET /health`
- `POST /api/analyze` with JSON `{"text":"..."}`.
- `POST /api/analyze-csv` with a CSV file. The CSV should have a text column such as `feedback`, `comment`, `text`, or `content`.

The backend uses Hugging Face Inference Providers. Availability, model support, and usage limits depend on the Hugging Face account and provider.
