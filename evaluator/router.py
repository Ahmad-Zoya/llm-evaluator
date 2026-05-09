import re
from database.logger import EvaluationLogger

logger = EvaluationLogger()

# Query type classification rules
QUERY_PATTERNS = {
    "coding": [
        r"\bcode\b", r"\bprogram\b", r"\bfunction\b", r"\bscript\b",
        r"\bdebug\b", r"\bpython\b", r"\bjavascript\b", r"\bapi\b",
        r"\bclass\b", r"\balgorithm\b", r"\bimplement\b"
    ],
    "reasoning": [
        r"\bwhy\b", r"\bexplain\b", r"\bhow does\b", r"\banalyze\b",
        r"\bcompare\b", r"\bdifference\b", r"\bpros and cons\b",
        r"\bshould i\b", r"\bwhat if\b", r"\bevaluate\b"
    ],
    "creative": [
        r"\bwrite a\b", r"\bstory\b", r"\bpoem\b", r"\bcreative\b",
        r"\bimagine\b", r"\bfiction\b", r"\bnarrative\b", r"\bessay\b"
    ],
    "factual": [
        r"\bwhat is\b", r"\bwho is\b", r"\bwhen did\b", r"\bwhere is\b",
        r"\bdefine\b", r"\bmeaning of\b", r"\bfact\b", r"\bhistory\b"
    ],
    "math": [
        r"\bcalculate\b", r"\bsolve\b", r"\bequation\b", r"\bmath\b",
        r"\bnumber\b", r"\bstatistics\b", r"\bprobability\b", r"\bproof\b"
    ],
    "summarization": [
        r"\bsummarize\b", r"\bsummary\b", r"\btldr\b", r"\bbriefly\b",
        r"\bshorten\b", r"\boverview\b", r"\bkey points\b"
    ]
}


def classify_query(prompt: str) -> str:
    """
    Classifies a prompt into a query type.
    Returns the type with most pattern matches.
    """
    prompt_lower = prompt.lower()
    scores = {}

    for query_type, patterns in QUERY_PATTERNS.items():
        score = sum(
            1 for p in patterns
            if re.search(p, prompt_lower)
        )
        if score > 0:
            scores[query_type] = score

    if not scores:
        return "general"

    return max(scores, key=scores.get)


def recommend_model(query_type: str) -> dict:
    """
    Recommends best model based on historical win rates.
    Falls back to default if not enough data.
    """
    routing_table = logger.get_routing_table()

    if query_type not in routing_table:
        return {
            "recommended_model": "llama-3.3-70b",
            "reason": "No historical data yet — using default",
            "confidence": "low",
            "based_on_evals": 0
        }

    models = routing_table[query_type]
    best   = models[0]  # already sorted by wins

    if best["total"] < 3:
        return {
            "recommended_model": best["model"],
            "reason": f"Early data — {best['total']} eval(s) so far",
            "confidence": "low",
            "based_on_evals": best["total"]
        }

    confidence = "high" if best["win_rate"] > 60 else "medium"

    return {
        "recommended_model": best["model"],
        "reason": (
            f"Wins {best['win_rate']}% of {query_type} queries "
            f"(avg score: {best['avg_score']}/10)"
        ),
        "confidence": confidence,
        "based_on_evals": best["total"]
    }


def get_full_routing_table() -> dict:
    return logger.get_routing_table()