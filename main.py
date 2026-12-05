import os, csv, io, json, re
from typing import Any, Dict, List
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import InferenceClient
from pydantic import BaseModel, Field

HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
HF_CHAT_MODEL = os.getenv("HF_CHAT_MODEL", "openai/gpt-oss-20b:cheapest")

app = FastAPI(title="Student Feedback Analytics API", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])

class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)

SYSTEM_PROMPT = """
Bạn là hệ thống phân tích phản hồi sinh viên bằng tiếng Việt.
Phân loại cảm xúc vào đúng một nhãn: Tích cực, Tiêu cực, Trung tính.
Phân loại chủ đề vào đúng một nhãn: Chất lượng giảng dạy; Bài tập và khối lượng học tập;
Cơ sở vật chất; Nội dung môn học; Lịch học và thời gian; Khác.
Chú ý phủ định, mỉa mai và ngữ cảnh. Không suy diễn.
Chỉ trả về JSON hợp lệ, không Markdown:
{"sentiment":"Tích cực|Tiêu cực|Trung tính","confidence":0.0,
"topic":"một chủ đề đã cho","topic_confidence":0.0,"reason":"giải thích ngắn bằng tiếng Việt"}
Điểm confidence nằm trong khoảng 0 đến 1.
"""

def get_client():
    if not HF_TOKEN:
        raise HTTPException(503, "Backend chưa được cấu hình HF_TOKEN trong Render Environment.")
    return InferenceClient(token=HF_TOKEN, timeout=90)

def normalize_result(text: str, item: Dict[str, Any]) -> Dict[str, Any]:
    sentiments = {"Tích cực", "Tiêu cực", "Trung tính"}
    topics = {"Chất lượng giảng dạy", "Bài tập và khối lượng học tập",
              "Cơ sở vật chất", "Nội dung môn học", "Lịch học và thời gian", "Khác"}
    sentiment = str(item.get("sentiment", "Trung tính")).strip()
    topic = str(item.get("topic", "Khác")).strip()
    if sentiment not in sentiments: sentiment = "Trung tính"
    if topic not in topics: topic = "Khác"
    def score(v):
        try: return round(max(0.0, min(1.0, float(v))), 4)
        except (TypeError, ValueError): return 0.0
    return {"text": text, "sentiment": sentiment, "confidence": score(item.get("confidence")),
            "topic": topic, "topic_confidence": score(item.get("topic_confidence")),
            "reason": str(item.get("reason", "")).strip()[:500]}

def analyze_batch(texts: List[str]) -> List[Dict[str, Any]]:
    indexed = [{"id": i + 1, "text": t} for i, t in enumerate(texts)]
    prompt = ("Phân tích từng bình luận độc lập, giữ nguyên id và thứ tự. "
              "Chỉ trả về JSON array gồm id, sentiment, confidence, topic, "
              "topic_confidence, reason.\n" + json.dumps(indexed, ensure_ascii=False))
    try:
        response = get_client().chat_completion(
            model=HF_CHAT_MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": prompt}],
            max_tokens=min(2500, 220 * len(texts) + 300), temperature=0.1)
        content = (response.choices[0].message.content or "").strip()
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I)
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"\[.*\]", content, flags=re.S)
            if not match: raise ValueError("Mô hình không trả về JSON array hợp lệ.")
            data = json.loads(match.group(0))
        if not isinstance(data, list): raise ValueError("Kết quả mô hình không phải JSON array.")
        by_id = {int(x["id"]): x for x in data if isinstance(x, dict) and str(x.get("id", "")).isdigit()}
        return [normalize_result(t, by_id[i]) for i, t in enumerate(texts, 1)]
    except Exception as exc:
        msg = str(exc)
        if "401" in msg or "403" in msg:
            detail = "Hugging Face từ chối token. Kiểm tra HF_TOKEN có quyền Make calls to Inference Providers."
        elif "402" in msg or "payment" in msg.lower() or "credit" in msg.lower():
            detail = "Tài khoản Hugging Face đã hết hạn mức hoặc cần bật thanh toán cho Inference Providers."
        elif "No Inference Provider" in msg or "not supported" in msg.lower():
            detail = f"Model {HF_CHAT_MODEL} chưa có provider phù hợp. Kiểm tra biến HF_CHAT_MODEL trên Render."
        else:
            detail = f"Lỗi khi gọi mô hình Hugging Face: {msg[:450]}"
        raise HTTPException(502, detail)

@app.get("/")
def root():
    return {"message": "Student Feedback Analytics API is running",
            "version": "2.0.0", "model": HF_CHAT_MODEL}

@app.get("/health")
def health():
    return {"status": "ok", "hf_token_configured": bool(HF_TOKEN), "model": HF_CHAT_MODEL}

@app.post("/api/analyze")
def analyze(request: AnalyzeRequest):
    text = request.text.strip()
    if not text: raise HTTPException(400, "Vui lòng nhập nội dung bình luận.")
    return analyze_batch([text])[0]

@app.post("/api/analyze-csv")
async def analyze_csv(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Vui lòng tải lên file CSV.")
    raw = await file.read()
    decoded = raw.decode("utf-8-sig", errors="replace")
    try:
        reader = csv.DictReader(io.StringIO(decoded))
        if not reader.fieldnames: raise ValueError("CSV không có hàng tiêu đề.")
        candidates = ["feedback", "comment", "text", "content", "phan_hoi",
                      "binh_luan", "nội dung", "phản hồi"]
        lookup = {n.strip().lower(): n for n in reader.fieldnames}
        field = next((lookup[k] for k in candidates if k in lookup), reader.fieldnames[0])
        rows = [r.get(field, "").strip() for r in reader if r.get(field, "").strip()]
    except Exception as exc:
        raise HTTPException(400, f"Không đọc được CSV: {exc}")
    if not rows: raise HTTPException(400, "Không tìm thấy bình luận trong file CSV.")
    if len(rows) > 30: raise HTTPException(400, "Giới hạn 30 bình luận mỗi lần để tránh vượt thời gian hoặc hạn mức API.")
    results = analyze_batch(rows)
    for i, result in enumerate(results, 1): result["row"] = i
    return {"total": len(results), "results": results}
