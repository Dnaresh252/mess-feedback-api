import os
import logging
from datetime import datetime
from typing import Optional, List

import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModel
from huggingface_hub import hf_hub_download

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────────────────────
HF_REPO_ID     = os.getenv("HF_REPO_ID", "Naresh252/mess-feedback-model")
MODEL_FILENAME = os.getenv("MODEL_FILENAME", "model_weights.pt")
BASE_MODEL     = "distilbert-base-uncased"
NUM_CLASSES    = 3
DEVICE         = torch.device("cpu")  # CPU only for Render

# ── Model Architecture (must match training exactly) ─────────────────────────
class MessSentimentModelV2(nn.Module):
    def __init__(self, model_name="distilbert-base-uncased", num_classes=3, dropout=0.2):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        hidden_size = self.bert.config.hidden_size
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        cls = self.dropout(cls)
        return self.classifier(cls)


# ── Globals ──────────────────────────────────────────────────────────────────
model: Optional[MessSentimentModelV2] = None
tokenizer = None
model_loaded = False

# ── Detection Keywords ───────────────────────────────────────────────────────
ISSUE_KEYWORDS = {
    "temperature": ["cold", "lukewarm", "not hot", "ice cold"],
    "taste":       ["bland", "tasteless", "salty", "spicy", "sour", "no taste"],
    "quality":     ["stale", "spoiled", "raw", "burnt", "hard", "rubbery", "undercooked"],
    "quantity":    ["less", "small", "hungry", "not enough", "portion"],
    "hygiene":     ["hair", "insect", "dirt", "unhygienic", "dirty", "plastic", "stone"],
    "service":     ["late", "slow", "rude", "staff", "queue", "waiting"],
}

DISH_KEYWORDS = [
    "rice", "dal", "paneer", "roti", "chapati", "curry", "sabzi",
    "rajma", "chole", "biryani", "sambar", "idli", "dosa", "paratha",
]

SENTIMENT_MAP   = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}
SENTIMENT_EMOJI = {"POSITIVE": "🟢", "NEUTRAL": "🟡", "NEGATIVE": "🔴"}

# ── FastAPI App ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Campus Mess Feedback AI",
    description="Enterprise-level mess feedback sentiment analysis — Aditya University",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Startup: Download & Load Model ───────────────────────────────────────────
@app.on_event("startup")
async def load_model():
    global model, tokenizer, model_loaded
    try:
        logger.info(f"Downloading {MODEL_FILENAME} from {HF_REPO_ID}...")
        model_path = hf_hub_download(repo_id=HF_REPO_ID, filename=MODEL_FILENAME)

        logger.info("Loading tokenizer from distilbert-base-uncased...")
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

        logger.info("Initialising model architecture...")
        model = MessSentimentModelV2(model_name=BASE_MODEL, num_classes=NUM_CLASSES)

        logger.info("Loading model weights...")
        state_dict = torch.load(model_path, map_location=DEVICE)
        model.load_state_dict(state_dict)
        model.to(DEVICE)
        model.eval()

        model_loaded = True
        logger.info("Model loaded and ready on CPU")
    except Exception as e:
        logger.error(f"Model load failed: {e}")
        model_loaded = False


# ── Helpers ──────────────────────────────────────────────────────────────────
def detect_issues(text: str) -> List[str]:
    t = text.lower()
    return [cat for cat, kws in ISSUE_KEYWORDS.items() if any(kw in t for kw in kws)]


def detect_dishes(text: str) -> List[str]:
    t = text.lower()
    return [d for d in DISH_KEYWORDS if d in t]


def score_from_sentiment(sentiment: str, confidence: float) -> float:
    base = {"POSITIVE": 4.0, "NEUTRAL": 3.0, "NEGATIVE": 2.0}[sentiment]
    adj  = (confidence / 100) * 0.8
    if sentiment == "POSITIVE":
        return round(min(base + adj, 5.0), 1)
    if sentiment == "NEGATIVE":
        return round(max(base - adj, 1.0), 1)
    return round(base, 1)


def get_urgency(sentiment: str, score: float, issues: List[str]) -> str:
    if "hygiene" in issues or score <= 1.5:
        return "CRITICAL"
    if score <= 2.0 or len(issues) >= 3:
        return "HIGH"
    if score <= 2.5 or len(issues) >= 2:
        return "MEDIUM"
    if sentiment == "NEGATIVE":
        return "LOW"
    return "NONE"


def get_action(urgency: str, issues: List[str]) -> str:
    if urgency == "CRITICAL":
        return "Immediate inspection required. Escalate to mess supervisor now."
    if urgency == "HIGH":
        return f"Address {', '.join(issues)} issues before next meal service."
    if urgency == "MEDIUM":
        return f"Review {', '.join(issues)} issues and plan improvements."
    if urgency == "LOW":
        return "Monitor feedback trend for recurring complaints."
    return "No action needed. Maintain current quality."


def run_inference(comment: str):
    inputs = tokenizer(
        comment,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding=True,
    )
    with torch.no_grad():
        logits = model(
            input_ids=inputs["input_ids"].to(DEVICE),
            attention_mask=inputs["attention_mask"].to(DEVICE),
        )
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred  = int(np.argmax(probs))
    conf  = round(float(probs[pred]) * 100, 1)
    return SENTIMENT_MAP[pred], conf


def build_analysis(comment: str, student_id=None, meal_type=None) -> dict:
    sentiment, confidence = run_inference(comment)
    issues  = detect_issues(comment)
    dishes  = detect_dishes(comment)
    score   = score_from_sentiment(sentiment, confidence)
    urgency = get_urgency(sentiment, score, issues)

    return {
        "comment":          comment,
        "sentiment":        sentiment,
        "sentiment_emoji":  SENTIMENT_EMOJI[sentiment],
        "score":            score,
        "confidence":       confidence,
        "issues":           issues,
        "dishes_mentioned": dishes,
        "urgency":          urgency,
        "suggested_action": get_action(urgency, issues),
        "student_id":       student_id,
        "meal_type":        meal_type,
        "timestamp":        datetime.utcnow().isoformat() + "Z",
    }


# ── Schemas ──────────────────────────────────────────────────────────────────
class AnalyzeRequest(BaseModel):
    comment:    str           = Field(..., min_length=1, max_length=1000)
    student_id: Optional[str] = None
    meal_type:  Optional[str] = None

class BatchRequest(BaseModel):
    comments: List[AnalyzeRequest] = Field(..., max_length=100)


# ── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "name":        "Campus Mess Feedback AI",
        "version":     "1.0.0",
        "status":      "ready" if model_loaded else "loading",
        "model":       HF_REPO_ID,
        "device":      str(DEVICE),
        "endpoints": {
            "GET  /":               "API info",
            "GET  /health":         "Health check",
            "POST /analyze":        "Analyze single comment",
            "POST /analyze/batch":  "Analyze multiple (max 100)",
            "GET  /analyze/test":   "Test with sample comments",
        },
    }


@app.get("/health")
def health():
    return {
        "success":      True,
        "status":       "healthy" if model_loaded else "loading",
        "model_loaded": model_loaded,
        "device":       str(DEVICE),
        "timestamp":    datetime.utcnow().isoformat() + "Z",
    }


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    if not model_loaded:
        raise HTTPException(503, "Model is loading. Try again in a moment.")
    try:
        return {"success": True, "data": build_analysis(req.comment, req.student_id, req.meal_type)}
    except Exception as e:
        logger.error(f"Analyze error: {e}")
        raise HTTPException(500, "Analysis failed.")


@app.post("/analyze/batch")
def analyze_batch(req: BatchRequest):
    if not model_loaded:
        raise HTTPException(503, "Model is loading. Try again in a moment.")
    try:
        results = [build_analysis(r.comment, r.student_id, r.meal_type) for r in req.comments]
        return {
            "success": True,
            "total":   len(results),
            "data":    results,
            "summary": {
                "positive":     sum(1 for r in results if r["sentiment"] == "POSITIVE"),
                "neutral":      sum(1 for r in results if r["sentiment"] == "NEUTRAL"),
                "negative":     sum(1 for r in results if r["sentiment"] == "NEGATIVE"),
                "critical":     sum(1 for r in results if r["urgency"] == "CRITICAL"),
                "average_score": round(sum(r["score"] for r in results) / len(results), 2),
            },
        }
    except Exception as e:
        logger.error(f"Batch error: {e}")
        raise HTTPException(500, "Batch analysis failed.")


@app.get("/analyze/test")
def test():
    if not model_loaded:
        raise HTTPException(503, "Model is loading.")
    samples = [
        "The food was amazing today, rice and dal were perfectly cooked!",
        "The roti was okay but could be better.",
        "Found a hair in my food, completely unhygienic and unacceptable!",
        "Dal was too bland and the rice was cold.",
        "Biryani was excellent, best meal this week!",
    ]
    results = [build_analysis(s) for s in samples]
    return {"success": True, "total": len(results), "data": results}
