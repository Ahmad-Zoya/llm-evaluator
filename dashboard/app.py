import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="LLM Evaluator",
    page_icon="🏆",
    layout="wide"
)

st.title("🏆 LLM Response Quality Evaluator")
st.caption(
    "Evaluates Llama-3.3-70b, Llama-3.1-8b, "
    "Qwen3-32b and Cohere in real-time. "
    "Builds a routing table that learns over time."
)

# ── API health check ──────────────────────────────────────────
try:
    requests.get(f"{API_URL}/health", timeout=2)
    api_ok = True
except Exception:
    api_ok = False

if not api_ok:
    st.error(
        "⚠️ API offline. Run: "
        "uvicorn api.main:app --port 8000"
    )
    st.stop()

# ── Top stats ─────────────────────────────────────────────────
stats = requests.get(f"{API_URL}/stats").json()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Evaluations", stats["total_evaluations"])
c2.metric("Models Tracked",    stats["models_tracked"])
c3.metric("Avg Score",         f"{stats['avg_score']}/10")
c4.metric("Query Types",       stats["query_types"])

st.divider()

# ── Two tabs ──────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "🔍 Evaluate Prompt",
    "🧭 Routing Table",
    "📜 History"
])

# ══════════════════════════════════════════════════════════════
# TAB 1 — Evaluate
# ══════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Evaluate a Prompt Across All Models")

    col_left, col_right = st.columns([1, 1])

    with col_left:
        prompt = st.text_area(
            "Enter your prompt",
            placeholder=(
                "e.g. Write a Python function to "
                "find duplicates in a list"
            ),
            height=120,
            key="main_prompt_input"
        )

        mode = st.radio(
            "Mode",
            ["Full Evaluation (slow, ~20s)",
             "Recommend Only (instant)"],
            horizontal=True
        )

        run = st.button("▶ Run", use_container_width=True)

    with col_right:
        if run and prompt.strip():
            if "Recommend" in mode:
                with st.spinner("Getting recommendation..."):
                    r   = requests.post(
                        f"{API_URL}/recommend",
                        json={"prompt": prompt}
                    ).json()
                    rec = r["recommendation"]

                st.success(
                    f"✅ Recommended: **{rec['recommended_model']}**"
                )
                st.info(f"Query type: `{r['query_type']}`")
                st.write(f"**Reason:** {rec['reason']}")
                st.write(f"**Confidence:** {rec['confidence']}")
                st.write(
                    f"**Based on:** "
                    f"{rec['based_on_evals']} evaluations"
                )

            else:
                with st.spinner(
                    "Calling all models and scoring... (~20s)"
                ):
                    r = requests.post(
                        f"{API_URL}/evaluate",
                        json={"prompt": prompt},
                        timeout=120
                    ).json()

                # Winner banner
                st.success(f"🏆 Winner: **{r['winner']}**")
                st.info(
                    f"Query type: `{r['query_type']}` | "
                    f"Total time: {r['total_time_ms']}ms"
                )

                # Score cards
                scores = r["scores"]
                st.subheader("Model Rankings")

                for i, s in enumerate(scores):
                    medal = ["🥇", "🥈", "🥉", "4️⃣"][i]
                    color = (
                        "🟢" if s["overall"] >= 8
                        else "🟡" if s["overall"] >= 6
                        else "🔴"
                    )
                    with st.expander(
                        f"{medal} {s['model']} — "
                        f"{color} {s['overall']}/10  "
                        f"| {s['verdict']} "
                        f"| {s['latency_ms']}ms",
                        expanded=(i == 0)
                    ):
                        mc1, mc2, mc3, mc4 = st.columns(4)
                        mc1.metric("Accuracy",
                                   f"{s['accuracy']}/10")
                        mc2.metric("Completeness",
                                   f"{s['completeness']}/10")
                        mc3.metric("Conciseness",
                                   f"{s['conciseness']}/10")
                        mc4.metric("Reasoning",
                                   f"{s['reasoning']}/10")

                        st.write(f"✅ **Strength:** "
                                 f"{s['strengths']}")
                        st.write(f"⚠️ **Weakness:** "
                                 f"{s['weaknesses']}")

                        if s["response"]:
                            st.text_area(
                                "Response preview",
                                s["response"][:1500],
                                height=100,
                                key=f"response_{s['model']}_{i}"
                            )

                # Radar-style bar chart
                st.subheader("Score Comparison")
                models     = [s["model"] for s in scores]
                categories = [
                    "accuracy", "completeness",
                    "conciseness", "reasoning", "overall"
                ]
                df_scores  = pd.DataFrame([
                    {
                        "model": s["model"],
                        **{c: s[c] for c in categories}
                    }
                    for s in scores
                ])

                fig, ax = plt.subplots(figsize=(10, 4))
                x       = range(len(categories))
                width   = 0.2
                colors  = [
                    "#4caf7d", "#2196f3",
                    "#ff9800", "#e91e63"
                ]

                for i, (_, row) in enumerate(
                    df_scores.iterrows()
                ):
                    ax.bar(
                        [xi + i * width for xi in x],
                        [row[c] for c in categories],
                        width,
                        label=row["model"],
                        color=colors[i % len(colors)],
                        alpha=0.85
                    )

                ax.set_xticks(
                    [xi + width * 1.5 for xi in x]
                )
                ax.set_xticklabels(categories)
                ax.set_ylim(0, 11)
                ax.set_ylabel("Score")
                ax.legend(fontsize=8)
                ax.set_title("Model scores by category")
                st.pyplot(fig, use_container_width=True)
                plt.close()

        elif run and not prompt.strip():
            st.warning("Please enter a prompt.")
        else:
            st.info(
                "Enter a prompt and click Run to evaluate."
            )


# ══════════════════════════════════════════════════════════════
# TAB 2 — Routing Table
# ══════════════════════════════════════════════════════════════
with tab2:
    st.subheader("🧭 Learned Routing Table")
    st.caption(
        "This table updates automatically as more prompts "
        "are evaluated. Shows which model wins most often "
        "for each query type."
    )

    rt = requests.get(f"{API_URL}/routing-table").json()
    routing_table = rt.get("routing_table", {})

    if not routing_table:
        st.info(
            "No data yet. Run some evaluations in Tab 1 first."
        )
    else:
        for query_type, models in routing_table.items():
            st.markdown(f"### `{query_type}`")
            df = pd.DataFrame(models)
            df = df[[
                "model", "wins", "total",
                "win_rate", "avg_score", "avg_latency"
            ]]
            df.columns = [
                "Model", "Wins", "Total",
                "Win Rate %", "Avg Score", "Avg Latency (ms)"
            ]

            # Highlight winner row
            def highlight_winner(row):
                if row["Wins"] == df["Wins"].max():
                    return ["background-color: #1a3a2a"] * len(row)
                return [""] * len(row)

            st.dataframe(
                df.style.apply(highlight_winner, axis=1),
                use_container_width=True
            )

        # Win rate chart across all query types
        st.subheader("Win Rate by Model and Query Type")
        rows = []
        for qt, models in routing_table.items():
            for m in models:
                rows.append({
                    "query_type": qt,
                    "model":      m["model"],
                    "win_rate":   m["win_rate"]
                })

        if rows:
            df_all = pd.DataFrame(rows)
            pivot  = df_all.pivot(
                index="query_type",
                columns="model",
                values="win_rate"
            ).fillna(0)

            fig, ax = plt.subplots(
                figsize=(10, max(3, len(pivot) * 0.8))
            )
            pivot.plot(
                kind="barh", ax=ax,
                color=["#4caf7d", "#2196f3",
                       "#ff9800", "#e91e63"],
                alpha=0.85
            )
            ax.set_xlabel("Win Rate (%)")
            ax.set_title("Which model wins by query type")
            ax.legend(fontsize=8, loc="lower right")
            st.pyplot(fig, use_container_width=True)
            plt.close()


# ══════════════════════════════════════════════════════════════
# TAB 3 — History
# ══════════════════════════════════════════════════════════════
with tab3:
    st.subheader("📜 Evaluation History")
    history = requests.get(
        f"{API_URL}/history?limit=50"
    ).json()

    if not history:
        st.info("No evaluations yet.")
    else:
        df_hist = pd.DataFrame(history)
        df_hist["winner"] = df_hist["winner"].map(
            {True: "🏆", False: ""}
        )
        st.dataframe(
            df_hist[[
                "timestamp", "prompt", "query_type",
                "model", "overall", "verdict",
                "latency_ms", "winner"
            ]],
            use_container_width=True
        )