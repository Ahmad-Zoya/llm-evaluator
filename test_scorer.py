from evaluator.llm_clients import call_all_models
from evaluator.scorer import score_all, get_winner

prompt = "Explain what machine learning is in 2-3 sentences."

print("Step 1: Calling all models...")
results = call_all_models(prompt)

for r in results:
    status = "✅" if not r["error"] else "❌"
    print(f"  {status} {r['model']}")

print("\nStep 2: Scoring all responses...")
scores = score_all(prompt, results)

print("\n── Results ──────────────────────────────────")
for i, s in enumerate(scores):
    print(f"\n#{i+1} {s['model']}")
    print(f"  Overall     : {s['overall']}/10")
    print(f"  Accuracy    : {s['accuracy']}/10")
    print(f"  Completeness: {s['completeness']}/10")
    print(f"  Conciseness : {s['conciseness']}/10")
    print(f"  Reasoning   : {s['reasoning']}/10")
    print(f"  Verdict     : {s['verdict']}")
    print(f"  Strengths   : {s['strengths']}")
    print(f"  Weaknesses  : {s['weaknesses']}")
    print(f"  Latency     : {s['latency_ms']}ms")

winner = get_winner(scores)
print(f"\n🏆 Winner: {winner['model']} "
      f"(overall: {winner['overall']}/10)")