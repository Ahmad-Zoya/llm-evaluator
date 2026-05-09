# 🏆 LLM Response Quality Evaluator

A system that evaluates and ranks responses from multiple LLMs 
on the same prompt in real-time — and builds a routing table 
that learns which model performs best for each query type.

---

## 🎬 Demo

[▶ Watch Demo on Google Drive](https://drive.google.com/file/d/1EYKzvO_bdBGDeAZGzwg8n61oJJ9ArHX1/view?usp=drive_link)

---

## What It Does

```
User submits a prompt
        ↓
4 LLMs called in parallel
(Llama-3.3-70b, Llama-3.1-8b, Qwen3-32b, Cohere-Command-A)
        ↓
LLM-as-judge scores each response on:
  - Accuracy (factual correctness)
  - Completeness (fully answered?)
  - Conciseness (no fluff?)
  - Reasoning (logical flow?)
        ↓
Results ranked + winner declared
        ↓
Routing table updated:
"For coding queries → llama-3.3-70b wins 73%"
        ↓
Next time: instant recommendation without calling all models
```

---

## Key Features

- **Real-time evaluation** — all models called in parallel
- **LLM-as-judge scoring** — objective, rubric-based evaluation
- **Query classification** — coding, reasoning, creative, factual, math, summarization
- **Learned routing table** — improves with every evaluation
- **Instant recommendations** — `/recommend` endpoint returns in <100ms
- **Live dashboard** — score charts, routing table, history
- **REST API** — fully documented via Swagger UI

---

## Results (from initial evaluations)

| Query Type | Best Model | Win Rate |
|---|---|---|
| Creative | llama-3.3-70b | 100% |
| Factual | llama-3.3-70b | 100% |
| Math | llama-3.3-70b | 100% |
| Reasoning | llama-3.3-70b | 100% |
| Coding | llama-3.3-70b / llama-3.1-8b | 50% / 50% |

Notable finding: Qwen3-32b scored low on conciseness due to 
verbose `<think>` reasoning chains — the evaluator correctly 
penalized this without being told to look for it.

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| /health | GET | API status + model list |
| /evaluate | POST | Full evaluation across all models (~20s) |
| /recommend | GET | Instant model recommendation (<100ms) |
| /routing-table | GET | Learned routing table |
| /stats | GET | Aggregate statistics |
| /history | GET | Last N evaluations |

---

## Run Locally

```bash
git clone https://github.com/Ahmad-Zoya/llm-evaluator
cd llm-evaluator

# Add your API keys to .env
echo "GROQ_API_KEY=your_key" >> .env
echo "COHERE_API_KEY=your_key" >> .env

pip install -r requirements.txt

# Start API
uvicorn api.main:app --reload --port 8000

# Start dashboard (new terminal)
streamlit run dashboard/app.py
```

---

## Run with Docker

```bash
docker build -t llm-evaluator .

docker run -p 8000:8000 -p 8501:8501 \
  -e GROQ_API_KEY=your_key \
  -e COHERE_API_KEY=your_key \
  llm-evaluator
```

API docs: http://localhost:8000/docs
Dashboard: http://localhost:8501

---

## Project Structure

```
llm-evaluator/
├── evaluator/
│   ├── llm_clients.py    # Parallel LLM API calls
│   ├── scorer.py         # LLM-as-judge evaluation
│   └── router.py         # Query classification + routing
├── api/
│   └── main.py           # FastAPI endpoints
├── database/
│   └── logger.py         # SQLite evaluation logger
├── dashboard/
│   └── app.py            # Streamlit dashboard
├── Dockerfile
└── requirements.txt
```

---

## Tech Stack

- **LLMs** — Groq (Llama3, Qwen3), Cohere
- **Evaluation** — LLM-as-judge with structured JSON scoring
- **API** — FastAPI + Uvicorn
- **Dashboard** — Streamlit + Matplotlib
- **Storage** — SQLite
- **Deployment** — Docker

---

## Why This Matters

This project builds the 
evaluation engine that makes such routing possible — 
grounded in real response quality data, not hardcoded rules.
```

