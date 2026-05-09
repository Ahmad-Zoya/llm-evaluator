from evaluator.llm_clients import call_all_models
from evaluator.scorer import score_all, get_winner
from evaluator.router import classify_query, recommend_model
from database.logger import EvaluationLogger

logger = EvaluationLogger()

# Test with different query types
test_prompts = [
    "Write a Python function to reverse a linked list",
    "What is the capital of France?",
    "Why is transformer architecture better than RNN?",
    "Write a short poem about artificial intelligence",
    "Calculate the probability of rolling two sixes in a row"
]

for prompt in test_prompts:
    print(f"\nPrompt: {prompt[:60]}...")

    # Classify
    query_type = classify_query(prompt)
    print(f"Query type: {query_type}")

    # Get recommendation
    rec = recommend_model(query_type)
    print(f"Recommended: {rec['recommended_model']} "
          f"({rec['confidence']} confidence)")
    print(f"Reason: {rec['reason']}")

    # Call models + score
    print("Evaluating...")
    results = call_all_models(prompt)
    scores  = score_all(prompt, results)
    winner  = get_winner(scores)

    # Log to database
    logger.log_evaluation(prompt, query_type, scores)

    print(f"Winner: {winner['model']} ({winner['overall']}/10)")

# Show routing table after 5 evaluations
print("\n\n── Routing Table (learned so far) ──────────────")
table = logger.get_routing_table()
for qt, models in table.items():
    print(f"\n{qt}:")
    for m in models:
        print(f"  {m['model']:25s} "
              f"wins: {m['wins']}/{m['total']} "
              f"({m['win_rate']}%)  "
              f"avg: {m['avg_score']}/10")