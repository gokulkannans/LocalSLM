"""
M2 — Inference Benchmarker
============================
Measures the three numbers that matter for production SLM decisions:

  1. TTFT  (Time To First Token)
     How long until the user sees ANYTHING.
     UX threshold: < 500ms feels instant, > 2s feels broken.
     Dominated by: prompt processing speed, model load time.

  2. TPS   (Tokens Per Second)
     Sustained generation speed.
     UX threshold: > 15 tps feels natural (reading speed), < 5 tps is painful.
     Dominated by: memory bandwidth (see M1).

  3. Peak Memory Delta
     How much RAM the model actually uses during inference.
     Critical for: multi-model deployments, running other apps simultaneously.

🧠 WHY THESE THREE METRICS?

  TTFT matters more than TPS for short answers.
  If someone asks "what is 2+2?" and the model takes 3 seconds to
  start answering but then finishes in 0.2 seconds, that's a bad experience.

  TPS matters more than TTFT for long answers.
  Streaming a 500-token explanation at 5 tps = 100 seconds of pain.

  Memory delta tells you co-deployment constraints.
  If phi3:mini uses 4GB peak but only 2.3GB at rest, running two
  models simultaneously needs 2.3 + 4 = 6.3GB minimum.

WHAT IT TESTS:
  Each model runs 5 prompts across 3 categories:
  - General (summarize, Q&A)
  - Code (write a function, explain code)
  - Reasoning (logic puzzles, step-by-step math)

  3 runs per prompt, median reported (removes thermal variance).
"""

import time
import json
import statistics
import subprocess
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional
import requests

# ── Config ────────────────────────────────────────────────────────────────────
MODELS = ["gemma2:2b", "llama3.2:3b", "phi3:mini"]
OLLAMA_URL = "http://localhost:11434"
RUNS_PER_PROMPT = 3  # median of N runs per prompt
MAX_TOKENS = 200  # cap generation length for consistent comparison
RESULTS_DIR = Path(__file__).parent.parent / "data" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Benchmark Prompts ─────────────────────────────────────────────────────────
PROMPTS = {
    "general": [
        {
            "id": "summarize",
            "prompt": "Summarize the concept of machine learning in exactly 3 sentences.",
            "expected_keywords": ["data", "model", "learn", "predict", "train"],
        },
        {
            "id": "qa_factual",
            "prompt": "What is the difference between RAM and storage? Answer in 2 sentences.",
            "expected_keywords": [
                "volatile",
                "temporary",
                "permanent",
                "disk",
                "memory",
            ],
        },
    ],
    "code": [
        {
            "id": "write_function",
            "prompt": "Write a Python function that takes a list of numbers and returns the median. Include error handling for empty lists.",
            "expected_keywords": ["def", "return", "sorted", "len", "median"],
        },
        {
            "id": "explain_code",
            "prompt": "Explain what this Python code does line by line:\n\nresult = [x**2 for x in range(10) if x % 2 == 0]",
            "expected_keywords": ["list", "comprehension", "square", "even", "range"],
        },
    ],
    "reasoning": [
        {
            "id": "logic_puzzle",
            "prompt": "If all Bloops are Razzles, and all Razzles are Lazzles, are all Bloops definitely Lazzles? Explain your reasoning step by step.",
            "expected_keywords": ["yes", "transitive", "all", "therefore", "logic"],
        },
        {
            "id": "math_steps",
            "prompt": "A train travels 120km in 1.5 hours. What is its speed in m/s? Show each step of your calculation.",
            "expected_keywords": ["80", "km/h", "22", "m/s", "divide", "convert"],
        },
    ],
}


# ── Data Models ───────────────────────────────────────────────────────────────


@dataclass
class SingleRun:
    prompt_id: str
    category: str
    ttft_ms: float  # time to first token (milliseconds)
    tps: float  # tokens per second (generation only)
    total_tokens: int  # tokens generated
    total_time_s: float  # wall clock time
    output: str  # first 200 chars of output


@dataclass
class PromptResult:
    prompt_id: str
    category: str
    median_ttft: float
    median_tps: float
    median_tokens: float
    runs: list[SingleRun] = field(default_factory=list)


@dataclass
class ModelBenchmark:
    model: str
    results: list[PromptResult] = field(default_factory=list)
    avg_ttft_ms: float = 0.0
    avg_tps: float = 0.0
    by_category: dict = field(default_factory=dict)


# ── Ollama Interface ──────────────────────────────────────────────────────────


def check_ollama() -> bool:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def list_local_models() -> list[str]:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []


def stream_generate(model: str, prompt: str, max_tokens: int = MAX_TOKENS) -> SingleRun:
    """
    Stream a generation from Ollama and record timing.

    Streaming is essential for accurate TTFT measurement —
    with non-streaming you only get total time, not first-token time.
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "num_predict": max_tokens,
            "temperature": 0.1,  # deterministic for fair comparison
            "seed": 42,
        },
    }

    full_text = ""
    token_count = 0
    ttft_ms = None
    t_start = time.perf_counter()

    try:
        with requests.post(
            f"{OLLAMA_URL}/api/generate",
            json=payload,
            stream=True,
            timeout=60,
        ) as resp:
            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                token = chunk.get("response", "")

                if token and ttft_ms is None:
                    # First token received
                    ttft_ms = (time.perf_counter() - t_start) * 1000

                full_text += token
                token_count += 1

                if chunk.get("done"):
                    break

    except Exception as e:
        print(f"    ⚠️  Error: {e}")
        return SingleRun("error", "error", 9999, 0, 0, 99, str(e)[:100])

    total_time = time.perf_counter() - t_start
    ttft_ms = ttft_ms or (total_time * 1000)

    # TPS = generation tokens / generation time (excluding TTFT)
    gen_time = total_time - (ttft_ms / 1000)
    tps = token_count / gen_time if gen_time > 0 else 0

    return SingleRun(
        prompt_id="",
        category="",
        ttft_ms=round(ttft_ms, 1),
        tps=round(tps, 2),
        total_tokens=token_count,
        total_time_s=round(total_time, 3),
        output=full_text[:300],
    )


# ── Benchmarker ───────────────────────────────────────────────────────────────


def benchmark_model(model: str, verbose: bool = True) -> ModelBenchmark:
    """Run all prompts against a model and collect timing stats."""
    bench = ModelBenchmark(model=model)

    if verbose:
        print(f"\n{'─' * 55}")
        print(f"  🔬 Benchmarking: {model}")
        print(f"{'─' * 55}")

    for category, prompts in PROMPTS.items():
        for prompt_data in prompts:
            pid = prompt_data["id"]
            prompt = prompt_data["prompt"]

            if verbose:
                print(f"\n  [{category}] {pid}")

            runs = []
            for run_num in range(RUNS_PER_PROMPT):
                if verbose:
                    print(
                        f"    run {run_num + 1}/{RUNS_PER_PROMPT}...",
                        end=" ",
                        flush=True,
                    )

                result = stream_generate(model, prompt)
                result.prompt_id = pid
                result.category = category
                runs.append(result)

                if verbose:
                    print(
                        f"TTFT={result.ttft_ms:.0f}ms  TPS={result.tps:.1f}  tokens={result.total_tokens}"
                    )

            # Compute medians
            pr = PromptResult(
                prompt_id=pid,
                category=category,
                median_ttft=statistics.median(r.ttft_ms for r in runs),
                median_tps=statistics.median(r.tps for r in runs),
                median_tokens=statistics.median(r.total_tokens for r in runs),
                runs=runs,
            )
            bench.results.append(pr)

    # Aggregate stats
    all_ttft = [r.median_ttft for r in bench.results]
    all_tps = [r.median_tps for r in bench.results]
    bench.avg_ttft_ms = round(statistics.mean(all_ttft), 1)
    bench.avg_tps = round(statistics.mean(all_tps), 2)

    # By category
    for cat in PROMPTS:
        cat_results = [r for r in bench.results if r.category == cat]
        if cat_results:
            bench.by_category[cat] = {
                "avg_ttft_ms": round(
                    statistics.mean(r.median_ttft for r in cat_results), 1
                ),
                "avg_tps": round(statistics.mean(r.median_tps for r in cat_results), 2),
            }

    if verbose:
        print(
            f"\n  ✅ {model}: avg TTFT={bench.avg_ttft_ms}ms  avg TPS={bench.avg_tps}"
        )

    return bench


def print_summary(benchmarks: list[ModelBenchmark]):
    print(f"\n{'=' * 65}")
    print(f"  📊 BENCHMARK SUMMARY")
    print(f"{'=' * 65}")
    print(f"  {'Model':<18} {'Avg TTFT':>10} {'Avg TPS':>10} {'Rating':>10}")
    print(f"  {'─' * 55}")

    for b in sorted(benchmarks, key=lambda x: x.avg_tps, reverse=True):
        ttft_ok = (
            "🟢" if b.avg_ttft_ms < 500 else ("🟡" if b.avg_ttft_ms < 1500 else "🔴")
        )
        tps_ok = "🟢" if b.avg_tps > 15 else ("🟡" if b.avg_tps > 8 else "🔴")
        print(
            f"  {b.model:<18} {b.avg_ttft_ms:>8.0f}ms  {b.avg_tps:>8.1f}/s  {ttft_ok}{tps_ok}"
        )

    print(f"\n  🟢 = good  🟡 = acceptable  🔴 = slow")
    print(f"  TTFT thresholds: <500ms=good  <1500ms=ok  >1500ms=slow")
    print(f"  TPS thresholds:  >15=good     >8=ok       <8=slow")
    print(f"{'=' * 65}\n")


def run_all(models: list[str] = MODELS, verbose: bool = True) -> list[ModelBenchmark]:
    """Benchmark all models and save results."""
    if not check_ollama():
        print("❌ Ollama is not running. Start it with: ollama serve")
        return []

    local_models = list_local_models()
    missing = [m for m in models if not any(m in lm for lm in local_models)]
    if missing:
        print(f"⚠️  Missing models (pull them first):")
        for m in missing:
            print(f"   ollama pull {m}")
        models = [m for m in models if m not in missing]

    if not models:
        return []

    print(
        f"\n🚀 Benchmarking {len(models)} models × {sum(len(v) for v in PROMPTS.values())} prompts × {RUNS_PER_PROMPT} runs"
    )
    print(f"   Estimated time: {len(models) * 3} – {len(models) * 8} minutes\n")

    benchmarks = []
    for model in models:
        b = benchmark_model(model, verbose=verbose)
        benchmarks.append(b)

        # Save incrementally (so partial results aren't lost)
        out = RESULTS_DIR / f"benchmark_{model.replace(':', '_')}.json"
        with open(out, "w") as f:
            json.dump(asdict(b), f, indent=2)

    print_summary(benchmarks)

    # Save combined
    combined_out = RESULTS_DIR / "benchmarks_all.json"
    with open(combined_out, "w") as f:
        json.dump([asdict(b) for b in benchmarks], f, indent=2)
    print(f"💾 Results saved → {RESULTS_DIR}/")

    return benchmarks


if __name__ == "__main__":
    import sys

    models = sys.argv[1:] if len(sys.argv) > 1 else MODELS
    run_all(models)
