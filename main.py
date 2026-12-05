import csv
import io
import json
import os
import re
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

APP_VERSION = "3.0.0"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

app = FastAPI(title="Student Feedback AI API", version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)

SENTIMENTS = ["Tích cực", "Tiêu cực", "Trung tính"]
TOPICS = [
    "Chất lượng giảng dạy",
    "Bài tập và khối lượng học tập",
    "Cơ sở vật chất",
    "Nội dung môn học",
    "Lịch học và thời gian",
    "Khác",
]

SYSTEM_INSTRUCTION = f"""
Bạn là hệ thống phân tích phản hồi sinh viên bằng tiếng Việt.
Phân tích đúng nội dung, không suy diễn quá mức.
Chỉ trả về một JSON object hợp lệ, không markdown, không giải thích bên ngoài JSON.
Các trường bắt buộc:
- sentiment: một trong {SENTIMENTS}
- topic: một trong {TOPICS}
- confidence: số từ 0 đến 1 thể hiện độ tin cậy của cảm xúc
- topic_confidence: số từ 0 đến 1 thể hiện độ tin cậy của chủ đề
- reason: giải thích ngắn bằng tiếng Việt (1 câu).
Nếu phản hồi không rõ cảm xúc, chọn Trung tính.
"""

def get_client():
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Backend chưa được cấu hình GEMINI_API_KEY trong Environment của Render."
        )
    return genai.Client(api_key=GEMINI_API_KEY)

def parse_json_response(raw: str) -> dict[str, Any]:
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            raise ValueError("Model không trả về JSON hợp lệ.")
        data = json.loads(match.group(0))

    sentiment = data.get("sentiment", "Trung tính")
    topic = data.get("topic", "Khác")
    if sentiment not in SENTIMENTS:
        sentiment = "Trung tính"
    if topic not in TOPICS:
        topic = "Khác"

    def clamp(value):
        try:
            return max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return 0.5

    return {
        "sentiment": sentiment,
        "confidence": clamp(data.get("confidence")),
        "topic": topic,
        "topic_confidence": clamp(data.get("topic_confidence")),
        "reason": str(data.get("reason", "Đã phân tích nội dung phản hồi."))[:500],
    }

def analyze_text(text: str) -> dict[str, Any]:
    client = get_client()
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=f"Phân tích phản hồi sinh viên sau:\n\n{text}",
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                temperature=0.1,
                max_output_tokens=300,
            ),
        )
        result = parse_json_response(response.text or "")
        return {"text": text, **result}
    except HTTPException:
        raise
    except Exception as exc:
        message = str(exc)
        lower = message.lower()
        if "api key" in lower or "unauthenticated" in lower or "permission denied" in lower or "403" in lower or "401" in lower:
            detail = "Gemini từ chối API key. Hãy kiểm tra GEMINI_API_KEY và quyền truy cập trong Google AI Studio."
        elif "429" in lower or "quota" in lower or "resource_exhausted" in lower:
            detail = "Gemini API đã chạm giới hạn sử dụng hoặc hạn mức yêu cầu. Hãy kiểm tra Rate limits trong Google AI Studio."
        elif "404" in lower or "not found" in lower:
            detail = f"Không tìm thấy model Gemini '{GEMINI_MODEL}'. Hãy kiểm tra lại biến GEMINI_MODEL."
        else:
            detail = f"Lỗi khi gọi Gemini API: {message[:700]}"
        raise HTTPException(status_code=502, detail=detail)

@app.get("/")
def root():
    return {"message": "Student Feedback AI API", "version": APP_VERSION}

@app.get("/health")
def health():
    return {
        "status": "ok",
        "gemini_api_key_configured": bool(GEMINI_API_KEY),
        "model": GEMINI_MODEL,
        "version": APP_VERSION,
    }

@app.post("/api/analyze")
def analyze(request: AnalyzeRequest):
    return analyze_text(request.text.strip())

@app.post("/api/analyze-csv")
async def analyze_csv(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Vui lòng tải lên tệp CSV.")
    raw = await file.read()
    if len(raw) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Tệp CSV vượt quá giới hạn 5 MB.")
    decoded = None
    for encoding in ("utf-8-sig", "utf-8", "cp1258"):
        try:
            decoded = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if decoded is None:
        raise HTTPException(status_code=400, detail="Không đọc được mã hóa tệp CSV. Hãy lưu tệp dưới dạng UTF-8.")
    try:
        reader = csv.DictReader(io.StringIO(decoded))
        if not reader.fieldnames:
            raise ValueError("CSV không có tiêu đề cột.")
        aliases = {"feedback", "comment", "text", "content", "phan_hoi", "binh_luan", "nội dung", "phản hồi"}
        fieldnames = list(reader.fieldnames)
        selected = next((name for name in fieldnames if name.strip().lower() in aliases), fieldnames[0])
        rows = [row for row in reader if (row.get(selected) or "").strip()]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"CSV không hợp lệ: {exc}")
    if not rows:
        raise HTTPException(status_code=400, detail="CSV không có phản hồi để phân tích.")
    if len(rows) > 30:
        raise HTTPException(status_code=400, detail="Bản miễn phí hiện giới hạn 30 phản hồi mỗi lần tải lên.")
    results = []
    for index, row in enumerate(rows, start=1):
        text = (row.get(selected) or "").strip()
        try:
            result = analyze_text(text)
            result["row"] = index
            results.append(result)
        except HTTPException as exc:
            raise HTTPException(status_code=exc.status_code, detail=f"Lỗi tại dòng dữ liệu {index}: {exc.detail}")
    return {"total": len(results), "results": results}
