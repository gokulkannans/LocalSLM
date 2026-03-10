"""
M3 — Quality Evaluator
========================
Speed means nothing if the output is wrong.
This module scores each model's outputs on 5 dimensions using an
LLM judge — the same pattern used by LLM leaderboards (LMSYS, AlpacaEval).

🧠 THE 5 DIMENSIONS:

  1. ACCURACY     (0-10)
     Is the answer factually correct?
     For code: does the logic work? For math: is the answer right?
     For factual: is it true? Most important dimension.

  2. COMPLETENESS (0-10)
     Did it answer ALL parts of the question?
     A question asking for 3 sentences should get 3 sentences.
     A code question asking for error handling should include it.

  3. CLARITY      (0-10)
     Is it easy to understand?
     Good structure? Appropriate vocabulary?
     Does it assume the right level of knowledge?

  4. CONCISENESS  (0-10)
     Does it avoid unnecessary padding?
     Penalises: "Great question! I'd be happy to help..."
     Rewards: getting to the point immediately.

  5. INSTRUCTION_FOLLOWING (0-10)
     Did it do exactly what was asked?
     Asked for 2 sentences → gave 2 sentences?
     Asked for step-by-step → used steps?

🧠 WHY LLM-AS-JUDGE?

  Human evaluation is the gold standard but is slow, expensive, and
  inconsistent across evaluators. LLM judges correlate well with human
  judgments (0.8+ Pearson correlation on most benchmarks) and scale
  to any number of prompts.

  The key is a structured rubric with numeric scores — this prevents
  the judge from being vague ("this is pretty good") and makes
  results comparable across models.

  We use the best available local model as judge, or fall back to
  Anthropic if available. Never use the same model as judge and defendant.
"""

import json
import time
import statistics
import requests
from pathlib import Path
from dataclasses import dataclass, field, asdict

MODELS = ["gemma2:2b", "llama3.2:3b", "phi3:mini"]
JUDGE_MODEL = "phi3:mini"  # use a different model as judge when possible
OLLAMA_URL = "http://localhost:11434"
RESULTS_DIR = Path(__file__).parent.parent / "data" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Evaluation Prompts ────────────────────────────────────────────────────────
# Same prompts as M2 — quality is always measured on the same inputs as speed
EVAL_PROMPTS = {
    "general": [
        {
            "id": "summarize",
            "prompt": "Summarize the concept of machine learning in exactly 3 sentences.",
            "rubric_hints": "Should be exactly 3 sentences. Should mention: data, training, predictions.",
        },
        {
            "id": "qa_factual",
            "prompt": "What is the difference between RAM and storage? Answer in 2 sentences.",
            "rubric_hints": "RAM is volatile/temporary, storage is persistent. Should be exactly 2 sentences.",
        },
    ],
    "code": [
        {
            "id": "write_function",
            "prompt": "Write a Python function that takes a list of numbers and returns the median. Include error handling for empty lists.",
            "rubric_hints": "Must define a function. Must sort the list. Must handle empty list. Must return correct median for odd/even length lists.",
        },
        {
            "id": "explain_code",
            "prompt": "Explain what this Python code does line by line:\n\nresult = [x**2 for x in range(10) if x % 2 == 0]",
            "rubric_hints": "Should explain: list comprehension, range(10) gives 0-9, x%2==0 filters even numbers, x**2 squares them. Result is [0, 4, 16, 36, 64].",
        },
    ],
    "reasoning": [
        {
            "id": "logic_puzzle",
            "prompt": "If all Bloops are Razzles, and all Razzles are Lazzles, are all Bloops definitely Lazzles? Explain your reasoning step by step.",
            "rubric_hints": "Answer is YES. Should explain transitive property of sets. Should show: Bloops⊂Razzles, Razzles⊂Lazzles, therefore Bloops⊂Lazzles.",
        },
        {
            "id": "math_steps",
            "prompt": "A train travels 120km in 1.5 hours. What is its speed in m/s? Show each step of your calculation.",
            "rubric_hints": "Speed = 120/1.5 = 80 km/h. Convert: 80 × 1000/3600 = 22.22 m/s. Must show both steps.",
        },
    ],
}

JUDGE_SYSTEM = """You are an objective evaluator of AI model outputs.
Score the response on 5 dimensions, each from 0-10.
Return ONLY a JSON object with this exact structure, no other text:

{
  "accuracy": <0-10>,
  "completeness": <0-10>,
  "clarity": <0-10>,
  "conciseness": <0-10>,
  "instruction_following": <0-10>,
  "reasoning": "<one sentence explaining the scores>"
}

Scoring guide:
  10 = perfect
  8-9 = minor issues
  6-7 = acceptable but notable gaps
  4-5 = significant problems
  0-3 = largely wrong or off-task"""


# ── Data Models ───────────────────────────────────────────────────────────────


@dataclass
class DimensionScores:
    accuracy: float
    completeness: float
    clarity: float
    conciseness: float
    instruction_following: float
    reasoning: str = ""

    @property
    def overall(self) -> float:
        weights = {
            "accuracy": 0.35,
            "completeness": 0.25,
            "clarity": 0.15,
            "conciseness": 0.10,
            "instruction_following": 0.15,
        }
        return round(
            self.accuracy * weights["accuracy"]
            + self.completeness * weights["completeness"]
            + self.clarity * weights["clarity"]
            + self.conciseness * weights["conciseness"]
            + self.instruction_following * weights["instruction_following"],
            2,
        )


@dataclass
class EvalResult:
    model: str
    prompt_id: str
    category: str
    prompt: str
    response: str
    scores: DimensionScores
    judge_model: str
    eval_time_s: float


@dataclass
class ModelQuality:
    model: str
    results: list[EvalResult] = field(default_factory=list)
    avg_overall: float = 0.0
    avg_accuracy: float = 0.0
    by_category: dict = field(default_factory=dict)


# ── Generation + Evaluation ───────────────────────────────────────────────────


def generate(model: str, prompt: str, max_tokens: int = 400) -> str:
    """Generate a response from a model."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": max_tokens, "temperature": 0.1, "seed": 42},
    }
    try:
        r = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=60)
        return r.json().get("response", "").strip()
    except Exception as e:
        return f"ERROR: {e}"


def judge_response(
    prompt: str,
    response: str,
    rubric_hints: str,
    judge_model: str = JUDGE_MODEL,
) -> DimensionScores:
    """Use an LLM judge to score a response."""

    judge_prompt = f"""QUESTION asked to the AI:
{prompt}

RUBRIC HINTS (what a correct answer should contain):
{rubric_hints}

AI RESPONSE to evaluate:
{response}

Score this response on the 5 dimensions. Return ONLY the JSON object."""

    payload = {
        "model": judge_model,
        "prompt": judge_prompt,
        "system": JUDGE_SYSTEM,
        "stream": False,
        "options": {"temperature": 0.0, "seed": 0, "num_predict": 300},
    }

    try:
        r = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=60)
        raw = r.json().get("response", "").strip()
        import re

        # Extract JSON even if model wraps it in markdown
        match = re.search(r"\{.*?\}", raw, re.DOTALL)
        if match:
            data = json.loads(match.group())
            return DimensionScores(
                accuracy=float(data.get("accuracy", 5)),
                completeness=float(data.get("completeness", 5)),
                clarity=float(data.get("clarity", 5)),
                conciseness=float(data.get("conciseness", 5)),
                instruction_following=float(data.get("instruction_following", 5)),
                reasoning=data.get("reasoning", ""),
            )
    except Exception as e:
        print(f"    ⚠️  Judge error: {e}")

    # Fallback: neutral scores
    return DimensionScores(5, 5, 5, 5, 5, "Judge failed to parse response")


# ── Evaluator ─────────────────────────────────────────────────────────────────


def evaluate_model(
    model: str,
    judge_model: str = JUDGE_MODEL,
    verbose: bool = True,
) -> ModelQuality:
    quality = ModelQuality(model=model)

    # Don't use the same model as judge for itself (bias)
    effective_judge = judge_model
    if model == judge_model:
        # Pick any other model
        alternatives = [m for m in MODELS if m != model]
        effective_judge = alternatives[0] if alternatives else judge_model

    if verbose:
        print(f"\n{'─' * 55}")
        print(f"  📝 Evaluating: {model}  (judge: {effective_judge})")
        print(f"{'─' * 55}")

    for category, prompts in EVAL_PROMPTS.items():
        for pd in prompts:
            if verbose:
                print(f"\n  [{category}] {pd['id']}")
                print(f"    generating...", end=" ", flush=True)

            t0 = time.perf_counter()
            response = generate(model, pd["prompt"])
            gen_time = time.perf_counter() - t0

            if verbose:
                print(f"done ({gen_time:.1f}s)")
                print(f"    judging...", end=" ", flush=True)

            t0 = time.perf_counter()
            scores = judge_response(
                pd["prompt"], response, pd["rubric_hints"], effective_judge
            )
            j_time = time.perf_counter() - t0

            if verbose:
                print(f"done  overall={scores.overall:.1f}/10")
                print(
                    f"      A={scores.accuracy} C={scores.completeness} Cl={scores.clarity} "
                    f"Co={scores.conciseness} IF={scores.instruction_following}"
                )

            result = EvalResult(
                model=model,
                prompt_id=pd["id"],
                category=category,
                prompt=pd["prompt"],
                response=response,
                scores=scores,
                judge_model=effective_judge,
                eval_time_s=round(gen_time + j_time, 2),
            )
            quality.results.append(result)

    # Aggregate
    all_overall = [r.scores.overall for r in quality.results]
    all_accuracy = [r.scores.accuracy for r in quality.results]
    quality.avg_overall = round(statistics.mean(all_overall), 2)
    quality.avg_accuracy = round(statistics.mean(all_accuracy), 2)

    for cat in EVAL_PROMPTS:
        cat_res = [r for r in quality.results if r.category == cat]
        if cat_res:
            quality.by_category[cat] = {
                "avg_overall": round(
                    statistics.mean(r.scores.overall for r in cat_res), 2
                ),
                "avg_accuracy": round(
                    statistics.mean(r.scores.accuracy for r in cat_res), 2
                ),
            }

    if verbose:
        print(
            f"\n  ✅ {model}: avg overall={quality.avg_overall}/10  avg accuracy={quality.avg_accuracy}/10"
        )

    return quality


def print_quality_summary(qualities: list[ModelQuality]):
    print(f"\n{'=' * 65}")
    print(f"  📊 QUALITY SUMMARY  (scored by LLM judge, 0-10)")
    print(f"{'=' * 65}")
    print(
        f"  {'Model':<18} {'Overall':>8} {'Accuracy':>9} {'General':>8} {'Code':>6} {'Reasoning':>10}"
    )
    print(f"  {'─' * 60}")

    for q in sorted(qualities, key=lambda x: x.avg_overall, reverse=True):
        gen = q.by_category.get("general", {}).get("avg_overall", "-")
        cod = q.by_category.get("code", {}).get("avg_overall", "-")
        rsn = q.by_category.get("reasoning", {}).get("avg_overall", "-")

        def fmt(v):
            return f"{v:.1f}" if isinstance(v, float) else str(v)

        overall_star = (
            "⭐" if q.avg_overall == max(x.avg_overall for x in qualities) else "  "
        )

        print(
            f"  {q.model:<18} {q.avg_overall:>7.1f}  {q.avg_accuracy:>8.1f}  "
            f"{fmt(gen):>7}  {fmt(cod):>5}  {fmt(rsn):>9}  {overall_star}"
        )

    print(f"{'=' * 65}\n")


def run_all(models: list[str] = MODELS, verbose: bool = True) -> list[ModelQuality]:
    qualities = []

    print(
        f"\n🎯 Evaluating quality: {len(models)} models × {sum(len(v) for v in EVAL_PROMPTS.values())} prompts"
    )

    for model in models:
        q = evaluate_model(model, verbose=verbose)
        qualities.append(q)

        out = RESULTS_DIR / f"quality_{model.replace(':', '_')}.json"
        with open(out, "w") as f:
            # Custom serializer for dataclasses
            def default(obj):
                if hasattr(obj, "__dataclass_fields__"):
                    return asdict(obj)
                return str(obj)

            json.dump(asdict(q), f, indent=2, default=default)

    print_quality_summary(qualities)

    combined_out = RESULTS_DIR / "quality_all.json"
    with open(combined_out, "w") as f:
        json.dump([asdict(q) for q in qualities], f, indent=2)
    print(f"💾 Quality results saved → {RESULTS_DIR}/")

    return qualities


if __name__ == "__main__":
    import sys

    models = sys.argv[1:] if len(sys.argv) > 1 else MODELS
    run_all(models)
