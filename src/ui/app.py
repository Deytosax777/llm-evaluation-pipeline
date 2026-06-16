"""Streamlit dashboard for the LLM Evaluation Pipeline.

Three pages:
  1. Run Evaluation   - pick a dataset + models and launch a scored run.
  2. Results Dashboard - cards, radar, latency bar, category heatmap, details.
  3. History          - browse past runs from SQLite, reload and export them.

Run with:  streamlit run src/ui/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Make the project root importable when launched via `streamlit run`.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src import config  # noqa: E402
from src.reporting import (  # noqa: E402
    build_pdf_bytes,
    dataframe_to_csv_bytes,
    results_to_dataframe,
    summaries_to_dataframe,
)
from src.schemas import EvaluationResult  # noqa: E402
from src.storage import Database  # noqa: E402
from src.utils import (  # noqa: E402
    list_sample_datasets,
    load_sample_dataset,
    parse_questions,
)

# --------------------------------------------------------------------------
# Theme constants
# --------------------------------------------------------------------------
DARK_BG = "#0D1117"
CARD_BG = "#161B22"
TEXT = "#E6EDF3"
MUTED = "#8B949E"
ACCENT = "#F59E0B"

RADAR_METRICS = [
    ("Faithfulness", "avg_faithfulness"),
    ("Relevancy", "avg_relevancy"),
    ("Instruction", "avg_instruction_following"),
    ("Length", "avg_length"),
    ("Consistency", "avg_consistency"),
]

st.set_page_config(
    page_title="LLM Evaluation Pipeline",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = f"""
<style>
    .stApp {{ background-color: {DARK_BG}; color: {TEXT}; }}
    .metric-card {{
        background: {CARD_BG};
        border: 1px solid #30363D;
        border-left: 4px solid {ACCENT};
        border-radius: 10px;
        padding: 16px 18px;
        height: 100%;
    }}
    .metric-label {{ color: {MUTED}; font-size: 0.80rem; text-transform: uppercase;
                     letter-spacing: 0.05em; }}
    .metric-value {{ color: {TEXT}; font-size: 1.45rem; font-weight: 700;
                     margin-top: 4px; }}
    .metric-sub {{ color: {ACCENT}; font-size: 0.90rem; margin-top: 2px; }}
    .pill {{ display:inline-block; padding:2px 10px; border-radius:12px;
             font-size:0.78rem; margin-right:6px; }}
    .pill-ok {{ background:#10B98122; color:#10B981; border:1px solid #10B981; }}
    .pill-off {{ background:#EF444422; color:#EF4444; border:1px solid #EF4444; }}
    h1, h2, h3 {{ color: {TEXT}; }}
    .accent {{ color: {ACCENT}; }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
@st.cache_resource
def get_db() -> Database:
    """Single shared Database connection for the app session."""
    return Database()


def model_color(name: str) -> str:
    return config.MODELS_CONFIG.get(name, {}).get("color", "#7D8590")


def fmt(value, decimals: int = 3) -> str:
    """Human-friendly metric formatting ('—' for missing)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    if isinstance(value, (int, float)):
        return f"{value:.{decimals}f}"
    return str(value)


def style_fig(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_BG,
        font_color=TEXT,
        height=height,
        margin=dict(l=40, r=30, t=50, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def card(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-sub">{sub}</div></div>'
    )


def api_key_pills() -> None:
    groq = bool(config.GROQ_API_KEY)
    google = bool(config.GOOGLE_API_KEY)
    g1 = "pill-ok" if groq else "pill-off"
    g2 = "pill-ok" if google else "pill-off"
    st.markdown(
        f'<span class="pill {g1}">GROQ {"OK" if groq else "missing"}</span>'
        f'<span class="pill {g2}">GOOGLE {"OK" if google else "missing"}</span>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def radar_chart(result: EvaluationResult) -> go.Figure:
    fig = go.Figure()
    labels = [label for label, _ in RADAR_METRICS]
    for summary in result.model_summaries:
        values = [getattr(summary, attr) or 0.0 for _, attr in RADAR_METRICS]
        fig.add_trace(
            go.Scatterpolar(
                r=values + [values[0]],
                theta=labels + [labels[0]],
                name=summary.model_name,
                fill="toself",
                line=dict(color=model_color(summary.model_name)),
                opacity=0.7,
            )
        )
    fig.update_layout(
        polar=dict(
            radialaxis=dict(range=[0, 1], gridcolor="#30363D"),
            angularaxis=dict(gridcolor="#30363D"),
            bgcolor=CARD_BG,
        ),
        title="Quality metrics by model",
    )
    return style_fig(fig, height=460)


def latency_bar(result: EvaluationResult) -> go.Figure:
    summaries = [s for s in result.model_summaries if s.avg_latency is not None]
    summaries.sort(key=lambda s: s.avg_latency or 0.0)
    fig = go.Figure(
        go.Bar(
            x=[s.model_name for s in summaries],
            y=[round(s.avg_latency or 0.0, 3) for s in summaries],
            marker_color=[model_color(s.model_name) for s in summaries],
            text=[f"{s.avg_latency:.2f}s" for s in summaries],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Average latency by model (lower is better)",
        yaxis_title="seconds",
        xaxis_title="",
    )
    return style_fig(fig, height=380)


def category_heatmap(results_df: pd.DataFrame) -> go.Figure | None:
    scored = results_df.dropna(subset=["overall_score"])
    if scored.empty:
        return None
    pivot = scored.pivot_table(
        index="model_name",
        columns="category",
        values="overall_score",
        aggfunc="mean",
    )
    if pivot.empty:
        return None
    fig = go.Figure(
        go.Heatmap(
            z=pivot.values,
            x=[str(c).title() for c in pivot.columns],
            y=list(pivot.index),
            colorscale="YlOrRd",
            zmin=0,
            zmax=1,
            text=[[fmt(v, 2) for v in row] for row in pivot.values],
            texttemplate="%{text}",
            colorbar=dict(title="overall"),
        )
    )
    fig.update_layout(title="Overall score: model vs question category")
    return style_fig(fig, height=380)


# --------------------------------------------------------------------------
# Page 1 - Run Evaluation
# --------------------------------------------------------------------------
def page_run() -> None:
    st.title("🧪 LLM Evaluation Pipeline")
    st.caption(
        "Evaluate and compare LLM answer quality with RAGAS + custom metrics."
    )
    api_key_pills()
    st.divider()

    samples = list_sample_datasets()
    col_a, col_b = st.columns([2, 1])

    with col_a:
        source = st.selectbox(
            "Dataset",
            options=list(samples.keys()) + ["⬆️ Upload my own JSON"],
            help="Pick a bundled sample set or upload your own QA JSON.",
        )

    questions = []
    dataset_name = source
    if source == "⬆️ Upload my own JSON":
        uploaded = st.file_uploader("Upload a QA dataset (.json)", type=["json"])
        if uploaded is not None:
            try:
                data = json.load(uploaded)
                questions = parse_questions(data)
                dataset_name = Path(uploaded.name).stem
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not parse JSON: {exc}")
    elif source:
        try:
            questions = load_sample_dataset(source)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not load dataset: {exc}")

    if not questions:
        st.info("Load a dataset to configure the evaluation.")
        return

    st.success(f"Loaded **{len(questions)}** questions from **{dataset_name}**.")

    all_models = list(config.MODELS_CONFIG.keys())
    available = list(config.available_models().keys())
    unavailable = [m for m in all_models if m not in available]

    selected_models = st.multiselect(
        "Models to evaluate",
        options=all_models,
        default=available or all_models,
        format_func=lambda m: f"{m} ({config.MODELS_CONFIG[m]['provider']})",
    )
    if unavailable:
        st.caption(
            "⚠️ Missing API key for: "
            + ", ".join(unavailable)
            + " — these will be skipped."
        )

    max_q = len(questions)
    num_q = st.slider(
        "Number of questions to evaluate",
        min_value=1,
        max_value=max_q,
        value=min(5, max_q),
        help="Tip: start with 5 (demo mode) for a quick run.",
    )

    col1, col2 = st.columns(2)
    with col1:
        consistency = st.checkbox(
            "Run consistency test (3x per question)",
            value=False,
            help="Queries each model 3 times to measure answer stability. Slower "
            "and uses ~3x more API calls.",
        )
    with col2:
        use_ragas = st.checkbox(
            "Compute RAGAS metrics",
            value=True,
            help="Faithfulness / relevancy / context precision. API-intensive.",
        )

    with st.expander("Advanced settings"):
        temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.1)
        batch_size = st.number_input(
            "Batch size", min_value=1, max_value=20, value=config.EVALUATION_BATCH_SIZE
        )

    if consistency:
        st.warning(
            f"Consistency ON → roughly {num_q * len(selected_models) * 3} model "
            "calls plus judge/RAGAS calls. On free tiers this can take several "
            "minutes due to rate limits."
        )

    if st.button("▶️  Run Evaluation", type="primary", use_container_width=True):
        if not selected_models:
            st.error("Select at least one model.")
            return

        progress_bar = st.progress(0.0)
        status = st.empty()
        log_expander = st.expander("📜 Live log", expanded=True)
        log_area = log_expander.empty()
        log_lines: list[str] = []

        def on_progress(frac: float, msg: str) -> None:
            progress_bar.progress(frac)
            status.markdown(f"**{msg}**")

        def on_log(msg: str) -> None:
            log_lines.append(msg)
            log_area.code("\n".join(log_lines[-250:]))

        try:
            # Imported lazily so the dashboard/history work without LLM deps.
            from src.pipeline import EvaluationPipeline

            pipeline = EvaluationPipeline(
                model_names=selected_models,
                use_consistency=consistency,
                use_ragas=use_ragas,
                temperature=temperature,
                batch_size=int(batch_size),
                db=get_db(),
            )
            with st.spinner("Running evaluation..."):
                result = pipeline.run_sync(
                    questions[:num_q],
                    dataset_name,
                    on_progress=on_progress,
                    on_log=on_log,
                )
            st.session_state["result"] = result
            st.balloons()
            st.success(
                f"Done! Run #{result.run.id} saved. Open **Results Dashboard** "
                "in the sidebar to explore."
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Evaluation failed: {exc}")
            st.exception(exc)


# --------------------------------------------------------------------------
# Page 2 - Results Dashboard
# --------------------------------------------------------------------------
def render_summary_cards(result: EvaluationResult) -> None:
    summaries = result.model_summaries
    scored = [s for s in summaries if s.avg_overall_score is not None]
    timed = [s for s in summaries if s.avg_latency is not None]
    faithful = [s for s in summaries if s.avg_faithfulness is not None]

    best = max(scored, key=lambda s: s.avg_overall_score) if scored else None
    fastest = min(timed, key=lambda s: s.avg_latency) if timed else None
    most_faith = max(faithful, key=lambda s: s.avg_faithfulness) if faithful else None

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            card(
                "🏆 Best overall",
                best.model_name if best else "—",
                f"score {fmt(best.avg_overall_score)}" if best else "",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            card(
                "⚡ Fastest",
                fastest.model_name if fastest else "—",
                f"{fmt(fastest.avg_latency, 2)}s avg" if fastest else "",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            card(
                "🎯 Most faithful",
                most_faith.model_name if most_faith else "—",
                f"{fmt(most_faith.avg_faithfulness)}" if most_faith else "",
            ),
            unsafe_allow_html=True,
        )


def render_detailed(result: EvaluationResult, results_df: pd.DataFrame) -> None:
    st.subheader("🔍 Detailed responses")
    all_models = sorted(results_df["model_name"].unique())
    all_cats = sorted(results_df["category"].dropna().unique())

    f1, f2, f3 = st.columns([2, 2, 2])
    with f1:
        sel_models = st.multiselect("Filter models", all_models, default=all_models)
    with f2:
        sel_cats = st.multiselect("Filter categories", all_cats, default=all_cats)
    with f3:
        lo, hi = st.slider("Overall score range", 0.0, 1.0, (0.0, 1.0), 0.05)

    df = results_df[
        results_df["model_name"].isin(sel_models)
        & results_df["category"].isin(sel_cats)
    ]
    # Keep rows within the score range, plus rows without a score.
    mask = df["overall_score"].isna() | df["overall_score"].between(lo, hi)
    df = df[mask]

    if df.empty:
        st.info("No rows match the current filters.")
        return

    for qid in df["question_id"].drop_duplicates():
        q_rows = df[df["question_id"] == qid]
        question_text = q_rows.iloc[0].get("question", qid)
        with st.expander(f"**{qid}** — {question_text}"):
            cols = st.columns(len(q_rows))
            for col, (_, row) in zip(cols, q_rows.iterrows()):
                with col:
                    st.markdown(
                        f"<span class='accent'><b>{row['model_name']}</b></span>",
                        unsafe_allow_html=True,
                    )
                    if pd.notna(row.get("error")):
                        st.error(row["error"])
                        continue
                    st.write(row["response"] or "_(empty)_")
                    st.caption(
                        f"overall {fmt(row['overall_score'])} · "
                        f"faith {fmt(row['faithfulness_score'])} · "
                        f"relev {fmt(row['relevancy_score'])} · "
                        f"instr {fmt(row['instruction_following_score'])} · "
                        f"{fmt(row['latency'], 2)}s"
                    )


def render_exports(result: EvaluationResult) -> None:
    with st.expander("⬇️ Export this result"):
        results_df = results_to_dataframe(result)
        summary_df = summaries_to_dataframe(result)
        c1, c2, c3 = st.columns(3)
        run_id = result.run.id or "current"
        with c1:
            st.download_button(
                "Results CSV",
                dataframe_to_csv_bytes(results_df),
                file_name=f"run{run_id}_results.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with c2:
            st.download_button(
                "Summary CSV",
                dataframe_to_csv_bytes(summary_df),
                file_name=f"run{run_id}_summary.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with c3:
            try:
                pdf = build_pdf_bytes(result)
                st.download_button(
                    "PDF report",
                    pdf,
                    file_name=f"run{run_id}_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as exc:  # noqa: BLE001
                st.caption(f"PDF unavailable: {exc}")


def page_dashboard() -> None:
    st.title("📊 Results Dashboard")
    result: EvaluationResult | None = st.session_state.get("result")
    if result is None:
        st.info(
            "No results loaded yet. Run an evaluation or load one from **History**."
        )
        return

    run = result.run
    st.caption(
        f"Run #{run.id} · dataset **{run.dataset_name}** · {run.num_questions} "
        f"questions · models: {', '.join(run.models_evaluated)} · {run.timestamp}"
    )

    render_summary_cards(result)
    st.divider()

    summary_df = summaries_to_dataframe(result)
    results_df = results_to_dataframe(result)

    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(radar_chart(result), use_container_width=True)
    with right:
        st.plotly_chart(latency_bar(result), use_container_width=True)

    heatmap = category_heatmap(results_df)
    if heatmap is not None:
        st.plotly_chart(heatmap, use_container_width=True)

    st.subheader("📋 Model leaderboard")
    st.dataframe(
        summary_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "avg_overall_score": st.column_config.ProgressColumn(
                "overall", min_value=0.0, max_value=1.0, format="%.3f"
            )
        },
    )

    render_detailed(result, results_df)
    st.divider()
    render_exports(result)


# --------------------------------------------------------------------------
# Page 3 - History
# --------------------------------------------------------------------------
def page_history() -> None:
    st.title("🗂️ Evaluation History")
    db = get_db()
    runs = db.list_runs()
    if not runs:
        st.info("No past evaluations yet. Run one from **Run Evaluation**.")
        return

    hist_df = pd.DataFrame(runs)
    hist_df["models"] = hist_df["models"].apply(lambda m: ", ".join(m))
    st.dataframe(
        hist_df.rename(
            columns={
                "id": "Run",
                "timestamp": "When",
                "dataset_name": "Dataset",
                "num_questions": "Q",
                "best_model": "Best model",
                "best_score": "Best score",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    run_ids = [r["id"] for r in runs]
    selected_id = st.selectbox("Select a run", run_ids)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("📥 Load into dashboard", use_container_width=True):
            loaded = db.get_run(int(selected_id))
            if loaded is not None:
                st.session_state["result"] = loaded
                st.success(f"Loaded run #{selected_id}. Open **Results Dashboard**.")
            else:
                st.error("Run not found.")

    loaded = db.get_run(int(selected_id))
    if loaded is not None:
        results_df = results_to_dataframe(loaded)
        summary_df = summaries_to_dataframe(loaded)
        with c2:
            st.download_button(
                "Results CSV",
                dataframe_to_csv_bytes(results_df),
                file_name=f"run{selected_id}_results.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with c3:
            try:
                st.download_button(
                    "PDF report",
                    build_pdf_bytes(loaded),
                    file_name=f"run{selected_id}_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as exc:  # noqa: BLE001
                st.caption(f"PDF: {exc}")
        with c4:
            if st.button("🗑️ Delete run", use_container_width=True):
                db.delete_run(int(selected_id))
                if st.session_state.get("result") and (
                    st.session_state["result"].run.id == int(selected_id)
                ):
                    st.session_state.pop("result", None)
                st.rerun()


# --------------------------------------------------------------------------
# Sidebar / router
# --------------------------------------------------------------------------
def main() -> None:
    with st.sidebar:
        st.markdown("## 🧪 LLM Eval Pipeline")
        st.caption("RAGAS + custom metrics · Groq + Gemini")
        page = st.radio(
            "Navigate",
            ["🚀 Run Evaluation", "📊 Results Dashboard", "🗂️ History"],
            label_visibility="collapsed",
        )
        st.divider()
        if st.session_state.get("result"):
            r = st.session_state["result"].run
            st.caption(f"Loaded: run #{r.id} ({r.dataset_name})")
        st.caption(f"DB: {config.DB_PATH.name}")

    if page.endswith("Run Evaluation"):
        page_run()
    elif page.endswith("Results Dashboard"):
        page_dashboard()
    else:
        page_history()


if __name__ == "__main__":
    main()
