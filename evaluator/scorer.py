import os
import json
import groq
from dotenv import load_dotenv

load_dotenv()

JUDGE_MODEL = "llama-3.3-70b-versatile"

SCORING_PROMPT = """You are an expert AI response evaluator. 
You will evaluate an AI model's response to a given prompt.

Score the response on these 4 criteria, each from 0 to 10:

1. ACCURACY     - Is the information factually correct?
2. COMPLETENESS - Does it fully answer what was asked?
3. CONCISENESS  - Is it appropriately brief without being incomplete?
4. REASONING    - Does it show clear logical thinking?

Prompt given to the model:
{prompt}

Model's response:
{response}

Return ONLY a valid JSON object in exactly this format, nothing else:
{{
    "accuracy": <0-10>,
    "completeness": <0-10>,
    "conciseness": <0-10>,
    "reasoning": <0-10>,
    "overall": <0-10>,
    "strengths": "<one sentence>",
    "weaknesses": "<one sentence>",
    "verdict": "<EXCELLENT|GOOD|AVERAGE|POOR>"
}}"""


def clean_response(text: str) -> str:
    """Strip <think> tags from models like Qwen that show reasoning."""
    import re
    # Remove <think>...</think> blocks
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    return text.strip()


def score_response(prompt: str, response: str, model_name: str) -> dict:
    """
    Uses LLM-as-judge to score a single model response.
    Returns scoring dict.
    """
    client = groq.Groq(api_key=os.getenv("GROQ_API_KEY"))

    # Clean the response first
    cleaned = clean_response(response)

    scoring_input = SCORING_PROMPT.format(
        prompt=prompt,
        response=cleaned
    )

    try:
        result = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": scoring_input}],
            max_tokens=512,
            temperature=0.1  # low temp for consistent scoring
        )

        raw = result.choices[0].message.content.strip()

        # Strip markdown code blocks if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        scores = json.loads(raw)
        scores["model"]    = model_name
        scores["response"] = cleaned[:1500]  # store first 300 chars
        scores["error"]    = None
        return scores

    except json.JSONDecodeError as e:
        return {
            "model":        model_name,
            "accuracy":     0,
            "completeness": 0,
            "conciseness":  0,
            "reasoning":    0,
            "overall":      0,
            "strengths":    "Could not parse",
            "weaknesses":   "Could not parse",
            "verdict":      "ERROR",
            "response":     cleaned[:300],
            "error":        f"JSON parse error: {e}"
        }
    except Exception as e:
        return {
            "model":        model_name,
            "accuracy":     0,
            "completeness": 0,
            "conciseness":  0,
            "reasoning":    0,
            "overall":      0,
            "strengths":    "",
            "weaknesses":   "",
            "verdict":      "ERROR",
            "response":     "",
            "error":        str(e)
        }


def score_all(prompt: str, model_results: list) -> list:
    """
    Scores all model responses for a given prompt.
    model_results: list of dicts from call_all_models()
    Returns list of score dicts sorted by overall score.
    """
    scores = []
    for result in model_results:
        if result["error"] or not result["response"]:
            scores.append({
                "model":        result["model"],
                "accuracy":     0,
                "completeness": 0,
                "conciseness":  0,
                "reasoning":    0,
                "overall":      0,
                "strengths":    "",
                "weaknesses":   "Model returned an error",
                "verdict":      "ERROR",
                "response":     "",
                "latency_ms":   result.get("latency_ms"),
                "error":        result["error"]
            })
            continue

        score = score_response(
            prompt,
            result["response"],
            result["model"]
        )
        score["latency_ms"] = result.get("latency_ms")
        scores.append(score)

    # Sort by overall score descending
    scores.sort(key=lambda x: x["overall"], reverse=True)
    return scores


def get_winner(scores: list) -> dict:
    """Returns the top scoring model."""
    valid = [s for s in scores if s["verdict"] != "ERROR"]
    if not valid:
        return None
    return valid[0]