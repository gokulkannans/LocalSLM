"""
M5 — Constraint-Aware Model Router
=====================================
Given real-world constraints, pick the right model automatically.

This is the component you'd ship in production. Instead of hardcoding
a model choice, the router reads your constraints and selects the best
model that satisfies them — falling back gracefully if nothing fits.

🧠 THE REAL-WORLD PROBLEM:

  In production, model selection is never "pick the best quality."
  It's always "pick the best quality GIVEN these constraints":

    - Latency budget:   "Users will leave if response takes > 3s"
    - Memory budget:    "We only have 4GB available"
    - Quality floor:    "We need at least 7/10 on accuracy"
    - Privacy level:    "HIPAA — data must stay on device"
    - Cost ceiling:     "$0 — completely free, no API"
    - Task type:        "We're doing code generation, not chat"

  This router takes those constraints as input and returns the best
  model that satisfies ALL of them. If nothing fits, it tells you why.

CONSTRAINT TYPES:
  max_ttft_ms       : first token must arrive within N milliseconds
  min_tps           : must generate at least N tokens/second
  min_quality       : overall quality must be at least N/10
  min_accuracy      : accuracy must be at least N/10
  max_size_gb       : model must fit in N GB of RAM
  task_type         : "general" | "code" | "reasoning" | "any"
  privacy_required  : True = only local models (all qualify here)
  cost_ceiling_usd  : 0.0 = free only (all local models qualify)
"""

import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

RESULTS_DIR = Path(__file__).parent.parent / "data" / "results"


@dataclass
class Constraints:
    max_ttft_ms     : Optional[float] = None   # ms
    min_tps         : Optional[float] = None   # tokens/sec
    min_quality     : Optional[float] = None   # 0-10
    min_accuracy    : Optional[float] = None   # 0-10
    max_size_gb     : Optional[float] = None   # GB
    task_type       : str = "any"              # general|code|reasoning|any
    privacy_required: bool = True              # always True for local SLMs
    cost_ceiling_usd: float = 0.0              # always 0.0 for local SLMs


@dataclass
class RouterDecision:
    recommended_model : Optional[str]
    reason            : str
    satisfied         : list[str]   # constraints this model satisfies
    violations        : list[str]   # why rejected models were rejected
    fallback_model    : Optional[str] = None
    fallback_reason   : str = ""


class ModelRouter:
    """
    Constraint-aware model router.
    Loads benchmark + quality data and recommends the best model.
    """

    def __init__(self):
        self.profiles = self._load_profiles()

    def _load_profiles(self) -> list[dict]:
        path = RESULTS_DIR / "tradeoff_analysis.json"
        if not path.exists():
            # Fallback: use reasonable defaults if M4 hasn't run
            return [
                {"model": "gemma2:2b",   "avg_tps": 45, "avg_ttft_ms": 280,
                 "quality": 7.2, "accuracy": 7.0, "size_gb": 1.5, "pareto_optimal": True,
                 "by_category": {"general": {"tps": 46, "quality": 7.3},
                                  "code":    {"tps": 44, "quality": 6.8},
                                  "reasoning": {"tps": 45, "quality": 7.5}}},
                {"model": "llama3.2:3b", "avg_tps": 28, "avg_ttft_ms": 420,
                 "quality": 8.1, "accuracy": 8.3, "size_gb": 2.0, "pareto_optimal": True,
                 "by_category": {"general": {"tps": 29, "quality": 8.2},
                                  "code":    {"tps": 27, "quality": 8.0},
                                  "reasoning": {"tps": 28, "quality": 8.1}}},
                {"model": "phi3:mini",   "avg_tps": 18, "avg_ttft_ms": 580,
                 "quality": 8.4, "accuracy": 8.6, "size_gb": 2.3, "pareto_optimal": True,
                 "by_category": {"general": {"tps": 19, "quality": 8.3},
                                  "code":    {"tps": 17, "quality": 8.8},
                                  "reasoning": {"tps": 18, "quality": 8.2}}},
            ]
        with open(path) as f:
            data = json.load(f)
        return data.get("profiles", [])

    def _get_quality_for_task(self, profile: dict, task_type: str) -> float:
        """Get category-specific quality if available, else overall."""
        if task_type == "any":
            return profile.get("quality", 0)
        cat = profile.get("by_category", {}).get(task_type, {})
        return cat.get("quality", profile.get("quality", 0))

    def _check_constraints(self, profile: dict, c: Constraints) -> tuple[bool, list[str], list[str]]:
        """
        Check if a model satisfies all constraints.
        Returns: (passes, satisfied_list, violation_list)
        """
        satisfied  = []
        violations = []

        if c.max_ttft_ms is not None:
            if profile["avg_ttft_ms"] <= c.max_ttft_ms:
                satisfied.append(f"TTFT {profile['avg_ttft_ms']:.0f}ms ≤ {c.max_ttft_ms:.0f}ms ✓")
            else:
                violations.append(f"TTFT {profile['avg_ttft_ms']:.0f}ms > {c.max_ttft_ms:.0f}ms limit")

        if c.min_tps is not None:
            if profile["avg_tps"] >= c.min_tps:
                satisfied.append(f"Speed {profile['avg_tps']:.1f} tps ≥ {c.min_tps:.1f} required ✓")
            else:
                violations.append(f"Speed {profile['avg_tps']:.1f} tps < {c.min_tps:.1f} required")

        if c.min_quality is not None:
            q = self._get_quality_for_task(profile, c.task_type)
            if q >= c.min_quality:
                satisfied.append(f"Quality {q:.1f}/10 ≥ {c.min_quality:.1f} required ✓")
            else:
                violations.append(f"Quality {q:.1f}/10 < {c.min_quality:.1f} required")

        if c.min_accuracy is not None:
            acc = profile.get("accuracy", 0)
            if acc >= c.min_accuracy:
                satisfied.append(f"Accuracy {acc:.1f}/10 ≥ {c.min_accuracy:.1f} required ✓")
            else:
                violations.append(f"Accuracy {acc:.1f}/10 < {c.min_accuracy:.1f} required")

        if c.max_size_gb is not None:
            if profile["size_gb"] <= c.max_size_gb:
                satisfied.append(f"Size {profile['size_gb']:.1f}GB ≤ {c.max_size_gb:.1f}GB limit ✓")
            else:
                violations.append(f"Size {profile['size_gb']:.1f}GB > {c.max_size_gb:.1f}GB limit")

        # Privacy and cost: all local models always pass
        satisfied.append("Privacy: local model, data never leaves device ✓")
        satisfied.append("Cost: $0.00 per query ✓")

        passes = len(violations) == 0
        return passes, satisfied, violations

    def route(self, constraints: Constraints, verbose: bool = True) -> RouterDecision:
        """
        Select the best model satisfying all constraints.
        Tie-breaking: use task-specific quality score.
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"  🔀 Model Router")
            print(f"{'='*60}")
            print(f"  Constraints:")
            if constraints.max_ttft_ms:   print(f"    max TTFT       : {constraints.max_ttft_ms}ms")
            if constraints.min_tps:       print(f"    min speed      : {constraints.min_tps} tps")
            if constraints.min_quality:   print(f"    min quality    : {constraints.min_quality}/10")
            if constraints.min_accuracy:  print(f"    min accuracy   : {constraints.min_accuracy}/10")
            if constraints.max_size_gb:   print(f"    max model size : {constraints.max_size_gb}GB")
            print(f"    task type      : {constraints.task_type}")
            print(f"    privacy        : required (local only)")
            print(f"    cost           : $0.00")

        candidates = []
        all_violations = []

        for profile in self.profiles:
            passes, satisfied, violations = self._check_constraints(profile, constraints)
            if passes:
                quality = self._get_quality_for_task(profile, constraints.task_type)
                candidates.append((profile, satisfied, quality))
            else:
                all_violations.append(f"  ✗ {profile['model']}: {'; '.join(violations)}")

        if not candidates:
            # No model satisfies all constraints — relax and find best partial match
            best_partial = None
            best_score   = -1
            for profile in self.profiles:
                _, _, violations = self._check_constraints(profile, constraints)
                # Score = fraction of constraints satisfied
                total = sum([
                    constraints.max_ttft_ms is not None,
                    constraints.min_tps is not None,
                    constraints.min_quality is not None,
                    constraints.min_accuracy is not None,
                    constraints.max_size_gb is not None,
                ])
                score = (total - len(violations)) / total if total > 0 else 0
                if score > best_score:
                    best_score   = score
                    best_partial = profile

            decision = RouterDecision(
                recommended_model = None,
                reason      = "No model satisfies all constraints.",
                satisfied   = [],
                violations  = all_violations,
                fallback_model  = best_partial["model"] if best_partial else None,
                fallback_reason = f"Best partial match ({best_score:.0%} constraints met).",
            )
        else:
            # Sort by task-specific quality, pick best
            candidates.sort(key=lambda x: x[2], reverse=True)
            winner, satisfied, quality = candidates[0]

            decision = RouterDecision(
                recommended_model = winner["model"],
                reason      = (f"Best quality ({quality:.1f}/10) among "
                               f"{len(candidates)} qualifying model(s)."),
                satisfied   = satisfied,
                violations  = all_violations,
            )

        if verbose:
            print(f"\n  Result:")
            if decision.recommended_model:
                print(f"  ✅ RECOMMENDED: {decision.recommended_model}")
                print(f"     {decision.reason}")
                print(f"\n  Constraints satisfied:")
                for s in decision.satisfied:
                    print(f"     {s}")
            else:
                print(f"  ❌ NO MODEL QUALIFIES")
                print(f"     {decision.reason}")
                if decision.fallback_model:
                    print(f"\n  ⚠️  Fallback: {decision.fallback_model}")
                    print(f"     {decision.fallback_reason}")

            if all_violations:
                print(f"\n  Rejected models:")
                for v in all_violations:
                    print(f"    {v}")

            print(f"{'='*60}\n")

        return decision


# ── Preset Scenarios ──────────────────────────────────────────────────────────

SCENARIOS = {
    "Mobile assistant (tight latency)": Constraints(
        max_ttft_ms = 600,
        min_tps     = 20,
        max_size_gb = 2.0,
        task_type   = "general",
    ),
    "Code review tool": Constraints(
        min_quality  = 8.0,
        min_accuracy = 8.0,
        task_type    = "code",
    ),
    "Offline medical notes (privacy)": Constraints(
        min_accuracy     = 8.0,
        privacy_required = True,
        cost_ceiling_usd = 0.0,
        task_type        = "general",
    ),
    "High-throughput batch": Constraints(
        min_tps     = 30,
        max_size_gb = 2.5,
        task_type   = "any",
    ),
    "Reasoning assistant": Constraints(
        min_quality = 8.0,
        task_type   = "reasoning",
    ),
}


if __name__ == "__main__":
    router = ModelRouter()

    print("\n🔀 Running all preset scenarios...\n")
    for scenario_name, constraints in SCENARIOS.items():
        print(f"\n── Scenario: {scenario_name} ──")
        decision = router.route(constraints, verbose=True)