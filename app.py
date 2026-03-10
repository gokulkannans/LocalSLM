"""
M6 — Streamlit Benchmark Dashboard
=====================================
Visual interface for the full benchmark suite.

Run:
  streamlit run m6_dashboard/app.py

Features:
  - Hardware profile display
  - Run benchmarks from the UI
  - Live quality vs speed scatter plot
  - Per-category heatmap
  - Constraint-based router with sliders
  - Export PDF report
"""

import sys
import json
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent.parent
for mod in ["m1_hardware", "m2_benchmark", "m3_quality", "m4_analysis", "m5_router"]:
    p = str(ROOT / mod)
    if p not in sys.path:
        sys.path.insert(0, p)

st.set_page_config(
    page_title="Local SLM Benchmark",
    page_icon="⚡",
    layout="wide",
)

RESULTS_DIR = ROOT / "data" / "results"
MODELS = ["gemma2:2b", "llama3.2:3b", "phi3:mini"]

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Inter:wght@300;400;600&display=swap');

:root {
    --bg:     #0a0e1a;
    --bg2:    #111827;
    --bg3:    #1f2937;
    --accent: #38bdf8;
    --green:  #34d399;
    --orange: #fb923c;
    --red:    #f87171;
    --text:   #e2e8f0;
    --muted:  #64748b;
}
html, body, [data-testid="stApp"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Inter', sans-serif;
}
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stSidebar"] { background: var(--bg2) !important; }

.metric-card {
    background: var(--bg3);
    border: 1px solid #1e3a5f;
    border-left: 3px solid var(--accent);
    border-radius: 8px;
    padding: 16px;
    margin: 6px 0;
}
.metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 28px;
    font-weight: 700;
    color: var(--accent);
}
.metric-label {
    font-size: 12px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1px;
}
.model-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    font-weight: 700;
    margin: 3px;
}
.badge-blue   { background: rgba(56,189,248,0.15); color: #38bdf8; border: 1px solid #38bdf8; }
.badge-green  { background: rgba(52,211,153,0.15); color: #34d399; border: 1px solid #34d399; }
.badge-orange { background: rgba(251,146,60,0.15); color: #fb923c; border: 1px solid #fb923c; }
.section-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    margin: 24px 0 12px 0;
}
</style>
""",
    unsafe_allow_html=True,
)


# ── Helpers ───────────────────────────────────────────────────────────────────


def load_json(filename: str) -> dict | list | None:
    path = RESULTS_DIR / filename
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def results_exist(filename: str) -> bool:
    return (RESULTS_DIR / filename).exists()


MODEL_COLORS = {
    "gemma2:2b": "#38bdf8",
    "llama3.2:3b": "#34d399",
    "phi3:mini": "#fb923c",
}
MODEL_BADGES = {
    "gemma2:2b": "badge-blue",
    "llama3.2:3b": "badge-green",
    "phi3:mini": "badge-orange",
}


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
    <div style='font-family:JetBrains Mono,monospace;font-size:20px;
                color:#38bdf8;font-weight:700;padding:16px 0 4px 0'>
        ⚡ SLM Bench
    </div>
    <div style='font-size:13px;color:#64748b;margin-bottom:20px'>
        Local model comparison suite
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Models</div>', unsafe_allow_html=True)
    for m, badge in MODEL_BADGES.items():
        st.markdown(
            f'<span class="model-badge {badge}">{m}</span>', unsafe_allow_html=True
        )

    st.divider()
    st.markdown('<div class="section-title">Run Pipeline</div>', unsafe_allow_html=True)

    if st.button("🖥  Profile Hardware", use_container_width=True):
        with st.spinner("Profiling..."):
            from profiler import profile, print_profile

            hw = profile()
            st.session_state.hw = hw
        st.success("Done!")

    if st.button("⚡ Run Speed Benchmark", use_container_width=True):
        st.session_state.run_benchmark = True

    if st.button("📝 Run Quality Eval", use_container_width=True):
        st.session_state.run_quality = True

    if st.button("📊 Analyze Tradeoffs", use_container_width=True):
        with st.spinner("Analyzing..."):
            from analyzer import analyze

            analyze(verbose=False)
        st.success("Done!")

    st.divider()
    page = st.radio("View", ["Overview", "Speed", "Quality", "Tradeoffs", "Router"])


# ── Hardware Banner ───────────────────────────────────────────────────────────
hw_data = load_json("hardware_profile.json")
if hw_data:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-label">Chip</div>
            <div class="metric-value" style="font-size:20px">{hw_data["chip_name"]}</div>
        </div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-label">Memory</div>
            <div class="metric-value">{hw_data["memory_gb"]}GB</div>
        </div>""",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-label">Bandwidth</div>
            <div class="metric-value">{hw_data["bandwidth_gbs"]}<span style="font-size:14px"> GB/s</span></div>
        </div>""",
            unsafe_allow_html=True,
        )
    with c4:
        thermal_color = {
            "nominal": "#34d399",
            "fair": "#fb923c",
            "serious": "#f87171",
            "critical": "#f87171",
        }.get(hw_data["thermal_state"], "#64748b")
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-label">Thermal</div>
            <div class="metric-value" style="font-size:20px;color:{thermal_color}">{hw_data["thermal_state"]}</div>
        </div>""",
            unsafe_allow_html=True,
        )


# ── Run benchmark if triggered ────────────────────────────────────────────────
if st.session_state.get("run_benchmark"):
    st.session_state.run_benchmark = False
    from benchmarker import run_all

    with st.spinner("Running speed benchmark... (3-8 min)"):
        run_all(MODELS, verbose=False)
    st.success("Benchmark complete!")
    st.rerun()

if st.session_state.get("run_quality"):
    st.session_state.run_quality = False
    from evaluator import run_all as quality_run_all

    with st.spinner("Running quality evaluation... (5-15 min)"):
        quality_run_all(MODELS, verbose=False)
    st.success("Quality eval complete!")
    st.rerun()


# ── Pages ─────────────────────────────────────────────────────────────────────

if page == "Overview":
    st.markdown("## Overview")

    benchmarks = load_json("benchmarks_all.json")
    qualities = load_json("quality_all.json")
    analysis = load_json("tradeoff_analysis.json")

    if not benchmarks or not qualities:
        st.info(
            "Run the speed benchmark and quality eval from the sidebar to see results here."
        )
    else:
        b_map = {b["model"]: b for b in benchmarks}
        q_map = {q["model"]: q for q in qualities}

        for model in MODELS:
            b = b_map.get(model, {})
            q = q_map.get(model, {})
            badge = MODEL_BADGES.get(model, "badge-blue")

            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                st.markdown(
                    f'<span class="model-badge {badge}" style="font-size:14px">{model}</span>',
                    unsafe_allow_html=True,
                )
            with c2:
                st.metric("Avg TPS", f"{b.get('avg_tps', '-'):.1f}" if b else "-")
            with c3:
                st.metric("TTFT", f"{b.get('avg_ttft_ms', '-'):.0f}ms" if b else "-")
            with c4:
                st.metric(
                    "Quality", f"{q.get('avg_overall', '-'):.1f}/10" if q else "-"
                )
            with c5:
                st.metric(
                    "Accuracy", f"{q.get('avg_accuracy', '-'):.1f}/10" if q else "-"
                )

        if analysis:
            st.markdown(
                '<div class="section-title">Pareto Frontier</div>',
                unsafe_allow_html=True,
            )
            pareto = analysis.get("pareto_frontier", [])
            for m in pareto:
                badge = MODEL_BADGES.get(m, "badge-blue")
                st.markdown(
                    f'<span class="model-badge {badge}">★ {m}</span>',
                    unsafe_allow_html=True,
                )
            st.caption(
                "★ = no other model beats this on both speed AND quality simultaneously"
            )


elif page == "Speed":
    st.markdown("## Speed Benchmark")
    benchmarks = load_json("benchmarks_all.json")

    if not benchmarks:
        st.info("Run the speed benchmark from the sidebar first.")
    else:
        try:
            import plotly.graph_objects as go

            # TPS by category
            cats = ["general", "code", "reasoning"]
            fig = go.Figure()
            for b in benchmarks:
                model = b["model"]
                color = MODEL_COLORS.get(model, "#888")
                by_cat = b.get("by_category", {})
                tps_vals = [by_cat.get(c, {}).get("avg_tps", 0) for c in cats]
                fig.add_trace(
                    go.Bar(
                        name=model,
                        x=cats,
                        y=tps_vals,
                        marker_color=color,
                        text=[f"{v:.1f}" for v in tps_vals],
                        textposition="outside",
                    )
                )
            fig.update_layout(
                title="Tokens Per Second by Task Category",
                barmode="group",
                plot_bgcolor="#111827",
                paper_bgcolor="#0a0e1a",
                font_color="#e2e8f0",
                yaxis_title="tokens/sec",
            )
            st.plotly_chart(fig, use_container_width=True)

            # TTFT comparison
            fig2 = go.Figure()
            for b in benchmarks:
                fig2.add_trace(
                    go.Bar(
                        name=b["model"],
                        x=[b["model"]],
                        y=[b["avg_ttft_ms"]],
                        marker_color=MODEL_COLORS.get(b["model"], "#888"),
                        text=[f"{b['avg_ttft_ms']:.0f}ms"],
                        textposition="outside",
                    )
                )
            fig2.update_layout(
                title="Time To First Token (lower = better)",
                showlegend=False,
                plot_bgcolor="#111827",
                paper_bgcolor="#0a0e1a",
                font_color="#e2e8f0",
                yaxis_title="milliseconds",
            )
            st.plotly_chart(fig2, use_container_width=True)

        except ImportError:
            st.warning("pip install plotly for charts")
            st.json(benchmarks)


elif page == "Quality":
    st.markdown("## Quality Evaluation")
    qualities = load_json("quality_all.json")

    if not qualities:
        st.info("Run the quality eval from the sidebar first.")
    else:
        try:
            import plotly.graph_objects as go

            dims = [
                "accuracy",
                "completeness",
                "clarity",
                "conciseness",
                "instruction_following",
            ]

            fig = go.Figure()
            for q in qualities:
                model = q["model"]
                results = q.get("results", [])
                if not results:
                    continue
                scores = {}
                for d in dims:
                    vals = [r["scores"].get(d, 5) for r in results]
                    scores[d] = sum(vals) / len(vals) if vals else 5

                fig.add_trace(
                    go.Scatterpolar(
                        r=[scores[d] for d in dims] + [scores[dims[0]]],
                        theta=dims + [dims[0]],
                        name=model,
                        line=dict(color=MODEL_COLORS.get(model, "#888"), width=2),
                        fill="toself",
                        fillcolor=MODEL_COLORS.get(model, "#888"),
                        opacity=0.2,
                    )
                )

            fig.update_layout(
                title="Quality Radar (5 dimensions, 0-10)",
                polar=dict(radialaxis=dict(range=[0, 10])),
                plot_bgcolor="#111827",
                paper_bgcolor="#0a0e1a",
                font_color="#e2e8f0",
            )
            st.plotly_chart(fig, use_container_width=True)

        except ImportError:
            st.warning("pip install plotly for charts")
            st.json(qualities)


elif page == "Tradeoffs":
    st.markdown("## Quality vs Speed Tradeoff")
    analysis = load_json("tradeoff_analysis.json")

    if not analysis:
        st.info(
            "Run 'Analyze Tradeoffs' from the sidebar first (requires both benchmark and quality results)."
        )
    else:
        try:
            import plotly.graph_objects as go

            profiles = analysis["profiles"]
            pareto = analysis["pareto_frontier"]

            fig = go.Figure()
            for p in profiles:
                on_frontier = p["model"] in pareto
                fig.add_trace(
                    go.Scatter(
                        x=[p["avg_tps"]],
                        y=[p["quality"]],
                        mode="markers+text",
                        name=p["model"],
                        text=[p["model"]],
                        textposition="top center",
                        marker=dict(
                            size=20 if on_frontier else 14,
                            color=MODEL_COLORS.get(p["model"], "#888"),
                            symbol="star" if on_frontier else "circle",
                            line=dict(width=2, color="white")
                            if on_frontier
                            else dict(width=0),
                        ),
                    )
                )

            fig.add_hline(
                y=7.0,
                line_dash="dash",
                line_color="#f87171",
                annotation_text="Quality floor (7.0)",
            )
            fig.add_vline(
                x=15,
                line_dash="dash",
                line_color="#fb923c",
                annotation_text="Speed floor (15 tps)",
            )

            fig.update_layout(
                title="Quality vs Speed — Pareto Frontier (★ = optimal)",
                xaxis_title="Tokens Per Second (higher = faster)",
                yaxis_title="Quality Score (higher = better)",
                showlegend=False,
                plot_bgcolor="#111827",
                paper_bgcolor="#0a0e1a",
                font_color="#e2e8f0",
                xaxis=dict(gridcolor="#1f2937"),
                yaxis=dict(gridcolor="#1f2937", range=[0, 10]),
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("### Use Case Recommendations")
            recs = analysis.get("recommendations", {})
            for use_case, model in recs.items():
                badge = MODEL_BADGES.get(model, "badge-blue")
                st.markdown(
                    f"**{use_case}** → "
                    f'<span class="model-badge {badge}">{model}</span>',
                    unsafe_allow_html=True,
                )

        except ImportError:
            st.warning("pip install plotly for charts")
            st.json(analysis)


elif page == "Router":
    st.markdown("## Constraint-Aware Model Router")
    st.caption(
        "Set your real-world constraints. The router picks the best model that satisfies all of them."
    )

    c1, c2 = st.columns(2)
    with c1:
        max_ttft = st.slider("Max TTFT (ms)", 100, 3000, 1000, 50)
        min_tps = st.slider("Min speed (tokens/sec)", 0, 60, 10, 1)
        max_size = st.slider("Max model size (GB)", 1.0, 8.0, 4.0, 0.5)
    with c2:
        min_qual = st.slider("Min quality score (0-10)", 0.0, 10.0, 7.0, 0.5)
        min_acc = st.slider("Min accuracy (0-10)", 0.0, 10.0, 7.0, 0.5)
        task_type = st.selectbox("Task type", ["any", "general", "code", "reasoning"])

    if st.button("🔀 Find Best Model", type="primary"):
        from router import ModelRouter, Constraints

        router = ModelRouter()
        constraints = Constraints(
            max_ttft_ms=max_ttft,
            min_tps=min_tps,
            min_quality=min_qual,
            min_accuracy=min_acc,
            max_size_gb=max_size,
            task_type=task_type,
        )
        decision = router.route(constraints, verbose=False)

        if decision.recommended_model:
            badge = MODEL_BADGES.get(decision.recommended_model, "badge-blue")
            st.markdown(
                f"""
            <div style='background:#0d2137;border:1px solid #38bdf8;border-radius:8px;padding:20px;margin:12px 0'>
                <div style='font-size:12px;color:#64748b;margin-bottom:8px'>RECOMMENDED</div>
                <span class="model-badge {badge}" style="font-size:16px">{decision.recommended_model}</span>
                <div style='margin-top:12px;font-size:14px;color:#94a3b8'>{decision.reason}</div>
            </div>
            """,
                unsafe_allow_html=True,
            )

            with st.expander("Constraints satisfied"):
                for s in decision.satisfied:
                    st.markdown(f"✅ {s}")
        else:
            st.error(f"No model satisfies all constraints. {decision.reason}")
            if decision.fallback_model:
                st.warning(
                    f"Best fallback: **{decision.fallback_model}** — {decision.fallback_reason}"
                )

        if decision.violations:
            with st.expander("Rejected models"):
                for v in decision.violations:
                    st.markdown(v)
