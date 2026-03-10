🧠 What each module teaches you
M1 — Hardware Profiler: Why memory bandwidth (GB/s) is the actual bottleneck for LLM inference — not CPU cores or GPU count. Your M-chip's bandwidth determines the theoretical token rate ceiling for any model.
M2 — Benchmarker: Why you need three metrics, not one. TTFT matters for short answers (user experience), TPS matters for long answers (throughput), memory delta matters for co-deployment. A model can win on one and lose badly on another.
M3 — Quality Evaluator: LLM-as-judge with a structured rubric — the exact pattern used by leaderboards like LMSYS and AlpacaEval. The judge model is always a different model than the one being evaluated to prevent bias.
M4 — Tradeoff Analyzer: The Pareto frontier is the honest answer to "which model is best?" — the real answer is always "it depends on which tradeoff you're willing to make."
M5 — Constraint Router: This is the production-ready component. In real systems, model selection is driven by constraints, not vibes. Latency budget, memory budget, quality floor, privacy requirement — the router satisfies all of them or tells you exactly which one is impossible.
M6 — Dashboard: The radar chart (quality across 5 dimensions) and the quality-vs-speed scatter with Pareto frontier are the two charts that tell the whole story at a glance.
