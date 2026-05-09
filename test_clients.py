from evaluator.llm_clients import call_all_models

prompt = "What is the capital of France? Answer in one sentence."
print("Calling all models...\n")

results = call_all_models(prompt)
print(f"Got {len(results)} results\n")

for r in results:
    if r["error"]:
        print(f"❌ {r['model']}: {r['error'][:200]}")
    else:
        print(f"✅ {r['model']} ({r['latency_ms']}ms):")
        print(f"   {r['response'][:150]}")
    print()