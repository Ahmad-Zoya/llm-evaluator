import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import time

from evaluator.llm_clients import call_all_models
from evaluator.scorer import score_all, get_winner
from evaluator.router import classify_query, recommend_model
from database.logger import EvaluationLogger

app = FastAPI(
    title="LLM Response Quality Evaluator",
    description=(
        "Evaluates and ranks LLM responses in real-time. "
        "Builds a routing table that learns which model "
        "performs best for each query type."
    ),
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

logger = EvaluationLogger()


# ── Request models ────────────────────────────────────────────
class EvaluateRequest(BaseModel):
    prompt: str

class RecommendRequest(BaseModel):
    prompt: str


# ── Routes ────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "models": [
            "llama-3.3-70b",
            "llama-3.1-8b",
            "qwen3-32b",
            "cohere-command-a"
        ]
    }


@app.post("/evaluate")
def evaluate(request: EvaluateRequest):
    """
    Calls all models with the prompt, scores each response,
    returns ranked results + winner.
    """
    if not request.prompt.strip():
        raise HTTPException(400, "Prompt cannot be empty.")

    start      = time.time()
    query_type = classify_query(request.prompt)

    # Give models room to answer fully
    enriched_prompt = request.prompt
    results = call_all_models(enriched_prompt)
    
    # Score all responses
    scores  = score_all(request.prompt, results)
    winner  = get_winner(scores)

    # Log to database
    logger.log_evaluation(request.prompt, query_type, scores)

    return {
        "prompt":      request.prompt,
        "query_type":  query_type,
        "winner":      winner["model"] if winner else None,
        "scores":      scores,
        "total_time_ms": round((time.time() - start) * 1000, 2)
    }


@app.post("/recommend")
def recommend(request: RecommendRequest):
    """
    Recommends the best model for a prompt based on
    historical win rates — without calling any model.
    Instant response.
    """
    if not request.prompt.strip():
        raise HTTPException(400, "Prompt cannot be empty.")

    query_type = classify_query(request.prompt)
    rec        = recommend_model(query_type)

    return {
        "prompt":        request.prompt,
        "query_type":    query_type,
        "recommendation": rec
    }


@app.get("/routing-table")
def routing_table():
    """
    Returns the learned routing table —
    which model wins for which query type.
    """
    return {
        "routing_table": logger.get_routing_table()
    }


@app.get("/stats")
def stats():
    return logger.get_stats()


@app.get("/history")
def history(limit: int = 30):
    return logger.get_history(limit=limit)