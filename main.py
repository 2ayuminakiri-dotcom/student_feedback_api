import os
import csv
import io
from typing import List, Dict, Any

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from huggingface_hub import InferenceClient

HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
SENTIMENT_MODEL = os.getenv(
    "SENTIMENT_MODEL", "wonrax/phobert-base-vietnamese-sentiment"
)
TOPIC_MODEL = os.getenv(
    "TOPIC_MODEL", "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
)

app = FastAPI(title="Student Feedback Analytics API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)

def get_client():
    if not HF_TOKEN:
        raise HTTPException(
            status_code=503,
            detail="Backend chưa được cấu hình HF_TOKEN. Hãy thêm token trong Render Environment."
        )
    return InferenceClient(token=HF_TOKEN)

def normalize_label(label: str) -> str:
    value = label.lower().strip()
    if any(x in value for x in ["positive", "tích cực", "pos"]):
        return "Tích cực"
    if any(x in value for x in ["negative", "tiêu cực", "neg"]):
        return "Tiêu cực"
    if any(x in value for x in ["neutral", "trung tính", "neu"]):
        return "Trung tính"
    return label

def analyze_text(text: str) -> Dict[str, Any]:
    client = get_client()
    try:
        sentiment_items = client.text_classification(
            text, model=SENTIMENT_MODEL
        )
        best = max(sentiment_items, key=lambda item: item.score)
        sentiment = normalize_label(best.label)
        confidence = round(float(best.score), 4)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Không thể phân tích cảm xúc từ Hugging Face: {str(exc)[:350]}"
        )

    topics = [
        "Chất lượng giảng dạy",
        "Bài tập và khối lượng học tập",
        "Cơ sở vật chất",
        "Nội dung môn học",
        "Lịch học và thời gian",
        "Khác",
    ]
    try:
        topic_result = client.zero_shot_classification(
            text, candidate_labels=topics, model=TOPIC_MODEL
        )
        topic = topic_result.labels[0] if topic_result.labels else "Khác"
        topic_score = round(float(topic_result.scores[0]), 4) if topic_result.scores else None
    except Exception:
        topic = "Chưa xác định"
        topic_score = None

    return {
        "text": text,
        "sentiment": sentiment,
        "confidence": confidence,
        "topic": topic,
        "topic_confidence": topic_score,
    }

@app.get("/")
def root():
    return {"message": "Student Feedback Analytics API is running"}

@app.get("/health")
def health():
    return {"status": "ok", "hf_token_configured": bool(HF_TOKEN)}

@app.post("/api/analyze")
def analyze(request: AnalyzeRequest):
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Vui lòng nhập nội dung bình luận.")
    return analyze_text(text)

@app.post("/api/analyze-csv")
async def analyze_csv(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Vui lòng tải lên file CSV.")
    raw = await file.read()
    try:
        decoded = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        decoded = raw.decode("utf-8", errors="replace")

    try:
        reader = csv.DictReader(io.StringIO(decoded))
        if not reader.fieldnames:
            raise ValueError("CSV không có hàng tiêu đề.")
        candidates = ["feedback", "comment", "text", "content", "phan_hoi", "binh_luan", "nội dung", "phản hồi"]
        field_lookup = {name.strip().lower(): name for name in reader.fieldnames}
        text_field = next((field_lookup[k] for k in candidates if k in field_lookup), None)
        if text_field is None:
            text_field = reader.fieldnames[0]
        rows = [row.get(text_field, "").strip() for row in reader]
        rows = [value for value in rows if value]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Không đọc được CSV: {exc}")

    if not rows:
        raise HTTPException(status_code=400, detail="Không tìm thấy bình luận trong file CSV.")
    if len(rows) > 100:
        raise HTTPException(status_code=400, detail="Bản miễn phí giới hạn 100 bình luận mỗi lần tải lên.")

    results = []
    for index, value in enumerate(rows, start=1):
        try:
            result = analyze_text(value)
            result["row"] = index
            results.append(result)
        except HTTPException as exc:
            raise HTTPException(status_code=exc.status_code, detail=f"Dòng {index}: {exc.detail}")
    return {"total": len(results), "results": results}
