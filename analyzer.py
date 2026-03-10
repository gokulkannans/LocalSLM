"""
M4 — Tradeoff Analyzer
========================
The insight that makes this project valuable:

  Speed and quality don't always trade off the way you expect.
  A model that is 2x faster but only 10% lower quality is almost
  always worth it for production. A model that is 10x slower for
  5% better quality is almost never worth it.

This module:
  1. Loads M2 (benchmark) and M3 (quality) results
  2. Plots quality vs speed for each model (the key tradeoff chart)
  3. Identifies the Pareto frontier (no model strictly dominates)
  4. Computes a composite score for different use cases
  5. Makes a recommendation for 5 real-world constraint scenarios

🧠 THE PARETO FRONTIER:

  A model is "Pareto optimal" if no other model beats it on BOTH
  quality AND speed simultaneously. The frontier is the set of models
  where improving one metric requires sacrificing the other.

  Example:
    gemma2:2b: quality=7.2, speed=45 tps  → on frontier
    llama3.2:3b: quality=8.1, speed=28 tps → on frontier
    phi3:mini: quality=8.4, speed=18 tps  → on frontier

  If a hypothetical model scored quality=7.0, speed=25 tps, it would be
  OFF the frontier — dominated by gemma2:2b (faster AND higher quality).

🧠 COMPOSITE SCORING:

  Different use cases weight the tradeoffs differently:

  Real-time chat:   speed=60%, quality=40%
  Document analysis: speed=20%, quality=80%
  Code assistant:   speed=40%, quality=60%
  Batch processing: speed=80%, quality=20%
  Privacy-critical: all local models pass, rank by quality
"""

import json
import math
from pathlib import Path
from dataclasses import dataclass

RESULTS_DIR = Path(__file__).parent.parent / "data" / "results"


# ── Data Loader ───────────────────────────────────────────────────────────────


def load_benchmarks() -> list[dict]:
    path = RESULTS_DIR / "benchmarks_all.json"
    if not path.exists():
        return []
    with open(path) as f:
        return json.load(f)


def load_quality() -> list[dict]:
    path = RESULTS_DIR / "quality_all.json"
    if not path.exists():
        return []
    with open(path) as f:
        return json.load(f)


# ── Tradeoff Model ────────────────────────────────────────────────────────────


@dataclass
class ModelProfile:
    model: str
    avg_tps: float
    avg_ttft_ms: float
    quality: float  # 0-10
    accuracy: float  # 0-10
    by_category: dict
    size_gb: float  # model file size
    params_b: float  # parameter count in billions


MODEL_SIZES = {
    "gemma2:2b": (1.5, 2.0),
    "llama3.2:3b": (2.0, 3.0),
    "phi3:mini": (2.3, 3.8),
    "mistral:7b": (4.1, 7.0),
    "llama3:8b": (4.7, 8.0),
}


def build_profiles(benchmarks: list[dict], qualities: list[dict]) -> list[ModelProfile]:
    profiles = []
    quality_map = {q["model"]: q for q in qualities}

    for b in benchmarks:
        model = b["model"]
        q = quality_map.get(model, {})

        size_gb, params_b = MODEL_SIZES.get(model, (2.0, 3.0))

        by_cat = {}
        for cat in ["general", "code", "reasoning"]:
            bcat = b.get("by_category", {}).get(cat, {})
            qcat = q.get("by_category", {}).get(cat, {})
            by_cat[cat] = {
                "tps": bcat.get("avg_tps", 0),
                "quality": qcat.get("avg_overall", 0),
            }

        profiles.append(
            ModelProfile(
                model=model,
                avg_tps=b.get("avg_tps", 0),
                avg_ttft_ms=b.get("avg_ttft_ms", 0),
                quality=q.get("avg_overall", 0),
                accuracy=q.get("avg_accuracy", 0),
                by_category=by_cat,
                size_gb=size_gb,
                params_b=params_b,
            )
        )

    return profiles


# ── Pareto Frontier ───────────────────────────────────────────────────────────


def compute_pareto(profiles: list[ModelProfile]) -> list[ModelProfile]:
    """
    Find Pareto-optimal models on quality vs speed.
    A model is on the frontier if no other model dominates it on both axes.
    """
    frontier = []
    for p in profiles:
        dominated = False
        for other in profiles:
            if other.model == p.model:
                continue
            # other dominates p if it's better (or equal) on BOTH axes
            if other.quality >= p.quality and other.avg_tps >= p.avg_tps:
                if other.quality > p.quality or other.avg_tps > p.avg_tps:
                    dominated = True
                    break
        if not dominated:
            frontier.append(p)
    return frontier


# ── Composite Scoring ─────────────────────────────────────────────────────────

USE_CASES = {
    "Real-time chat": {
        "speed_weight": 0.60,
        "quality_weight": 0.40,
        "ttft_weight": 0.20,
        "description": "User is waiting. Speed is critical. Quality matters but not paramount.",
    },
    "Document analysis": {
        "speed_weight": 0.20,
        "quality_weight": 0.80,
        "ttft_weight": 0.05,
        "description": "Batch job. Quality is everything. Nobody is watching the clock.",
    },
    "Code assistant": {
        "speed_weight": 0.40,
        "quality_weight": 0.60,
        "ttft_weight": 0.10,
        "description": "Developer is waiting. Accuracy matters a lot. Speed matters too.",
    },
    "Batch processing": {
        "speed_weight": 0.80,
        "quality_weight": 0.20,
        "ttft_weight": 0.00,
        "description": "Processing 10k documents overnight. Throughput is everything.",
    },
    "Privacy-critical": {
        "speed_weight": 0.30,
        "quality_weight": 0.70,
        "ttft_weight": 0.10,
        "description": "All local models pass the privacy test. Rank by quality, then speed.",
    },
}


def normalize(values: list[float]) -> list[float]:
    """Min-max normalize a list of values to 0-1."""
    mn, mx = min(values), max(values)
    if mx == mn:
        return [0.5] * len(values)
    return [(v - mn) / (mx - mn) for v in values]


def score_for_use_case(
    profiles: list[ModelProfile], use_case: str
) -> list[tuple[ModelProfile, float]]:
    """Rank models for a specific use case using weighted composite score."""
    weights = USE_CASES[use_case]

    tps_norm = normalize([p.avg_tps for p in profiles])
    quality_norm = normalize([p.quality for p in profiles])
    ttft_norm = normalize([-p.avg_ttft_ms for p in profiles])  # lower TTFT is better

    scored = []
    for i, p in enumerate(profiles):
        score = (
            tps_norm[i] * weights["speed_weight"]
            + quality_norm[i] * weights["quality_weight"]
            + ttft_norm[i] * weights["ttft_weight"]
        )
        scored.append((p, round(score, 4)))

    return sorted(scored, key=lambda x: x[1], reverse=True)


# ── Efficiency Metric ─────────────────────────────────────────────────────────


def quality_per_gb(p: ModelProfile) -> float:
    """Quality points per GB of model size. Higher = more efficient."""
    return round(p.quality / p.size_gb, 2) if p.size_gb > 0 else 0


def quality_per_param(p: ModelProfile) -> float:
    """Quality points per billion parameters. Higher = more efficient architecture."""
    return round(p.quality / p.params_b, 2) if p.params_b > 0 else 0


# ── Report ────────────────────────────────────────────────────────────────────


def analyze(verbose: bool = True) -> dict:
    benchmarks = load_benchmarks()
    qualities = load_quality()

    if not benchmarks or not qualities:
        print("❌ Missing results. Run M2 and M3 first.")
        return {}

    profiles = build_profiles(benchmarks, qualities)
    frontier = compute_pareto(profiles)

    if verbose:
        print(f"\n{'=' * 65}")
        print(f"  📈 TRADEOFF ANALYSIS")
        print(f"{'=' * 65}")

        print(f"\n  Model Profiles:")
        print(
            f"  {'Model':<18} {'TPS':>6} {'TTFT':>8} {'Quality':>8} {'Size':>6} {'Q/GB':>6}"
        )
        print(f"  {'─' * 55}")
        for p in sorted(profiles, key=lambda x: x.avg_tps, reverse=True):
            star = "★" if p in frontier else " "
            print(
                f"  {star}{p.model:<17} {p.avg_tps:>6.1f} {p.avg_ttft_ms:>7.0f}ms "
                f"{p.quality:>7.1f}  {p.size_gb:>5.1f}G {quality_per_gb(p):>6.2f}"
            )

        print(
            f"\n  ★ = Pareto optimal (no other model beats it on both speed AND quality)"
        )

        print(f"\n  Pareto Frontier: {', '.join(p.model for p in frontier)}")

        print(f"\n{'─' * 65}")
        print(f"  USE CASE RECOMMENDATIONS")
        print(f"{'─' * 65}")

        for use_case, info in USE_CASES.items():
            ranked = score_for_use_case(profiles, use_case)
            winner = ranked[0][0]
            print(f"\n  📌 {use_case}")
            print(f"     {info['description']}")
            print(f"     → Best model: {winner.model}")
            print(
                f"     Ranking: "
                + "  >  ".join(f"{p.model} ({s:.2f})" for p, s in ranked)
            )

        print(f"\n{'─' * 65}")
        print(f"  EFFICIENCY RANKING (quality per GB)")
        print(f"{'─' * 65}")
        for p in sorted(profiles, key=quality_per_gb, reverse=True):
            bar = "█" * int(quality_per_gb(p) * 3)
            print(f"  {p.model:<18} {quality_per_gb(p):.2f} q/GB  {bar}")

        print(f"\n{'=' * 65}\n")

    # Build output dict
    report = {
        "profiles": [
            {
                "model": p.model,
                "avg_tps": p.avg_tps,
                "avg_ttft_ms": p.avg_ttft_ms,
                "quality": p.quality,
                "accuracy": p.accuracy,
                "size_gb": p.size_gb,
                "params_b": p.params_b,
                "quality_per_gb": quality_per_gb(p),
                "quality_per_param": quality_per_param(p),
                "pareto_optimal": p in frontier,
                "by_category": p.by_category,
            }
            for p in profiles
        ],
        "pareto_frontier": [p.model for p in frontier],
        "recommendations": {
            uc: score_for_use_case(profiles, uc)[0][0].model for uc in USE_CASES
        },
    }

    out = RESULTS_DIR / "tradeoff_analysis.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"💾 Analysis saved → {out}")

    return report


if __name__ == "__main__":
    analyze()
