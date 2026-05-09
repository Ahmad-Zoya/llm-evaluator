import os
import time
import concurrent.futures
from dotenv import load_dotenv

load_dotenv()


def _groq_call(model_name: str, display_name: str, prompt: str) -> dict:
    import groq
    start  = time.time()
    client = groq.Groq(api_key=os.getenv("GROQ_API_KEY"))
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
            temperature=0.7
        )
        return {
            "model":      display_name,
            "response":   response.choices[0].message.content,
            "latency_ms": round((time.time() - start) * 1000, 2),
            "error":      None
        }
    except Exception as e:
        return {
            "model":      display_name,
            "response":   None,
            "latency_ms": None,
            "error":      str(e)
        }


def call_llama70b(prompt: str) -> dict:
    return _groq_call("llama-3.3-70b-versatile", "llama-3.3-70b", prompt)


def call_llama8b(prompt: str) -> dict:
    return _groq_call("llama-3.1-8b-instant", "llama-3.1-8b", prompt)


def call_qwen(prompt: str) -> dict:
    return _groq_call("qwen/qwen3-32b", "qwen3-32b", prompt)


def call_cohere(prompt: str) -> dict:
    import cohere
    start  = time.time()
    client = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY"))
    try:
        response = client.chat(
            model="command-a-03-2025",
            messages=[{"role": "user", "content": prompt}],
        )
        return {
            "model":      "cohere-command-a",
            "response":   response.message.content[0].text,
            "latency_ms": round((time.time() - start) * 1000, 2),
            "error":      None
        }
    except Exception as e:
        return {
            "model":      "cohere-command-a",
            "response":   None,
            "latency_ms": None,
            "error":      str(e)
        }


def call_all_models(prompt: str) -> list:
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        future_llama70b = executor.submit(call_llama70b, prompt)
        future_llama8b  = executor.submit(call_llama8b,  prompt)
        future_qwen     = executor.submit(call_qwen,     prompt)
        future_cohere   = executor.submit(call_cohere,   prompt)

        results.append(future_llama70b.result())
        results.append(future_llama8b.result())
        results.append(future_qwen.result())
        results.append(future_cohere.result())

    return results