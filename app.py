import streamlit as st
import os
import uuid
import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from graph import create_graph

# ─────────────────────────────────────────
#  Secret / API-Key Loading
#  Priority: st.secrets  →  .env file  →  error
# ─────────────────────────────────────────
def _load_api_key():
    # 1️⃣  Streamlit Secrets (works locally via secrets.toml AND on Streamlit Cloud)
    try:
        key = st.secrets["OPENAI_API_KEY"]
        if key:
            os.environ["OPENAI_API_KEY"] = key
            return
    except (KeyError, FileNotFoundError):
        pass

    # 2️⃣  .env file fallback (local dev convenience)
    load_dotenv()
    if os.getenv("OPENAI_API_KEY"):
        return

    # 3️⃣  Neither found — show a clear error and stop
    st.error(
        "🔑 **OpenAI API key not found.**\n\n"
        "Add it to `.streamlit/secrets.toml`:\n"
        "```toml\nOPENAI_API_KEY = \"sk-...\"\n```\n"
        "Or set the `OPENAI_API_KEY` environment variable."
    )
    st.stop()

_load_api_key()

st.set_page_config(
    page_title="AI Data Scientist",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
#  Custom CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* ── Global Light Theme ── */
html, body, [data-testid="stAppViewContainer"] {
    background-color: #f5f7fa;
    color: #1e293b;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ffffff 0%, #f0f4ff 100%);
    border-right: 1px solid #e2e8f0;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #334155 !important;
}

/* ── Metric Cards ── */
[data-testid="metric-container"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 16px 20px;
    text-align: center;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    margin-bottom: 16px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.05);
}
[data-testid="stExpander"] summary {
    font-size: 1.05rem;
    font-weight: 600;
    color: #4f46e5;
}

/* ── Step Badge ── */
.step-badge {
    display: inline-block;
    background: linear-gradient(135deg, #6d28d9, #4f46e5);
    color: white;
    border-radius: 999px;
    padding: 2px 14px;
    font-size: 0.75rem;
    font-weight: 700;
    margin-bottom: 12px;
    letter-spacing: 0.06em;
}

/* ── Drop Reason Card ── */
.drop-card {
    background: #fff5f5;
    border-left: 4px solid #ef4444;
    border-radius: 8px;
    padding: 10px 16px;
    margin-bottom: 10px;
}
.drop-card b { color: #dc2626; }
.drop-card span { color: #7f1d1d; font-size: 0.87rem; }

/* ── Plot Plan Card ── */
.plan-card {
    background: #eef2ff;
    border-left: 4px solid #6366f1;
    border-radius: 8px;
    padding: 10px 16px;
    margin-bottom: 8px;
    color: #3730a3;
}

/* ── Info Banner ── */
.info-banner {
    background: #eff6ff;
    border-left: 4px solid #3b82f6;
    border-radius: 8px;
    padding: 10px 16px;
    color: #1d4ed8;
    margin-bottom: 8px;
}

/* ── Section Title ── */
.section-title {
    font-size: 1.3rem;
    font-weight: 700;
    color: #4f46e5;
    margin-top: 24px;
    margin-bottom: 12px;
    border-bottom: 2px solid #e0e7ff;
    padding-bottom: 6px;
}

/* ── Hero Banner ── */
.hero {
    background: linear-gradient(135deg, #eef2ff 0%, #f0fdf4 100%);
    border: 1px solid #c7d2fe;
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 28px;
}
.hero h1 { color: #4338ca; font-size: 2rem; margin: 0; }
.hero p  { color: #64748b; margin: 6px 0 0; font-size: 1rem; }

/* ── Workflow Steps in Sidebar ── */
.workflow-step {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 8px 0;
    border-bottom: 1px solid #f1f5f9;
}
.workflow-step .num {
    background: #4f46e5;
    color: white;
    border-radius: 50%;
    width: 22px;
    height: 22px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.7rem;
    font-weight: 700;
    flex-shrink: 0;
}
.workflow-step .txt { font-size: 0.82rem; color: #64748b; padding-top: 2px; }

/* ── HITL Alert Banner ── */
.hitl-banner {
    background: #fffbeb;
    border: 1px solid #fcd34d;
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 12px;
    color: #92400e;
    font-size: 0.95rem;
}

/* ── DType Grid ── */
.dtype-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 6px;
    margin-bottom: 12px;
}
.dtype-pill {
    display: flex;
    align-items: center;
    gap: 6px;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 5px 12px;
    font-size: 0.82rem;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04);
}
.dtype-pill .col-name {
    font-weight: 600;
    color: #1e293b;
}
.dtype-pill .type-tag {
    border-radius: 4px;
    padding: 1px 7px;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.04em;
}
.tag-int    { background: #dbeafe; color: #1d4ed8; }
.tag-float  { background: #dcfce7; color: #15803d; }
.tag-object { background: #ffedd5; color: #c2410c; }
.tag-bool   { background: #f3e8ff; color: #7e22ce; }
.tag-other  { background: #f1f5f9; color: #475569; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  Session State Bootstrap
# ─────────────────────────────────────────
if "graph_app" not in st.session_state:
    st.session_state.graph_app = create_graph()
    st.session_state.logs = []
    st.session_state.chat_history = []
    os.makedirs("data", exist_ok=True)

# ─────────────────────────────────────────
#  Stream Event Processor
# ─────────────────────────────────────────
def process_stream_event(event):
    for node_name, state_update in event.items():
        if node_name == "profiler" and "profile" in state_update:
            st.session_state.logs.append({"type": "profiler", "data": state_update["profile"]})
        elif node_name == "cleaner_planner" and "cleaning_plan" in state_update:
            st.session_state.logs.append({"type": "cleaning_plan", "data": state_update["cleaning_plan"]})
        elif node_name == "plot_planner" and "plot_plan" in state_update:
            st.session_state.logs.append({"type": "plot_plan", "data": state_update["plot_plan"]})
        elif node_name == "executor" and "plots" in state_update:
            st.session_state.logs.append({"type": "plots", "data": state_update["plots"]})
        elif node_name == "reporter" and "report" in state_update:
            st.session_state.logs.append({"type": "report", "data": state_update["report"]})

# ─────────────────────────────────────────
#  Report Builder (for download)
# ─────────────────────────────────────────
def build_report_markdown():
    """Compile all analysis logs into one downloadable Markdown report."""
    lines = ["# 🧠 AI Data Scientist — Full Analysis Report", ""]
    lines.append(f"*Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}*")
    lines.append("")
    lines.append("---")

    for log in st.session_state.logs:
        if log["type"] == "profiler":
            p = log["data"]
            lines += [
                "## 📊 Step 1 — Data Profiling",
                f"- **Rows:** {p['shape'][0]:,}",
                f"- **Columns:** {p['shape'][1]}",
                "",
                "### Column Data Types",
            ]
            for col, dtype in p["dtypes"].items():
                lines.append(f"- `{col}` → {dtype}")
            missing = {k: v for k, v in p["missing"].items() if v > 0}
            if missing:
                lines += ["", "### Missing Values"]
                for col, cnt in missing.items():
                    pct = round(cnt / p['shape'][0] * 100, 2)
                    lines.append(f"- `{col}`: {cnt} missing ({pct}%)")
            else:
                lines.append("\n> ✅ No missing values found.")
            lines.append("")
            lines.append("---")

        elif log["type"] == "cleaning_plan":
            plan = log["data"]
            lines += [
                "## 🧹 Step 2 — Data Cleaning & Feature Selection",
                f"- **Target Variable:** `{plan.get('target_variable', 'None')}`",
                "- All categorical columns were label-encoded to numeric values.",
                "",
            ]
            drops = plan.get("features_to_drop", [])
            if drops:
                lines.append(f"### Dropped Features ({len(drops)})")
                for d in drops:
                    lines.append(f"- **`{d['feature']}`** — {d['reason']}")
            else:
                lines.append("> ✅ No features were dropped.")
            lines.append("")
            lines.append("---")

        elif log["type"] == "plot_plan":
            plan = log["data"]
            biv = plan.get("bivariate", {})
            lines += [
                "## 📈 Step 3 — Visualization Plan",
                f"- **Univariate Analysis:** `{plan.get('univariate', 'N/A')}`",
                f"- **Bivariate Analysis:** `{biv.get('x','?')}` vs `{biv.get('y','?')}`",
                "- **Multivariate Analysis:** Correlation heatmap of all numeric features (auto-generated)",
                "",
                "---",
            ]

        elif log["type"] == "report":
            lines += [
                "## 📝 Step 5 — AI Final Report",
                "",
                log["data"],
                "",
                "---",
            ]

    return "\n".join(lines)

# ─────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 AI Data Scientist")
    st.markdown("---")

    st.markdown("**📂 Upload Your Dataset**")
    uploaded_file = st.file_uploader(
        "CSV files only (max 10 MB)",
        type=["csv"],
        help="The AI will automatically profile, clean, and visualize your data.",
    )

    if uploaded_file:
        file_size_mb = uploaded_file.size / (1024 * 1024)
        st.caption(f"📄 **{uploaded_file.name}** — {file_size_mb:.2f} MB")

    st.markdown("---")
    if st.button("🚀 Start AI Analysis", use_container_width=True, type="primary", disabled=not uploaded_file):
        MAX_SIZE_MB = 10
        file_size_mb = uploaded_file.size / (1024 * 1024)
        if file_size_mb > MAX_SIZE_MB:
            st.error(f"❌ File too large ({file_size_mb:.2f} MB). Limit is {MAX_SIZE_MB} MB.")
            st.stop()

        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.config = {"configurable": {"thread_id": st.session_state.thread_id}}
        st.session_state.logs = []
        st.session_state.chat_history = []

        file_path = f"data/{uploaded_file.name}"
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.session_state.file_path = file_path
        st.session_state.chat_history.append({"role": "user", "content": f"Uploaded: {uploaded_file.name}"})

        with st.spinner("🔍 Profiling and planning analysis…"):
            for event in st.session_state.graph_app.stream({"data_path": file_path}, st.session_state.config):
                process_stream_event(event)
        st.rerun()

    st.markdown("---")
    # ── Download button (visible once analysis is done) ──
    report_logs = [l for l in st.session_state.logs if l["type"] == "report"]
    if report_logs:
        report_md = build_report_markdown()
        st.download_button(
            label="⬇️ Download Full Report",
            data=report_md.encode("utf-8"),
            file_name="ai_data_scientist_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
    else:
        st.caption("📥 Download button appears after analysis completes.")

    st.markdown("---")
    st.markdown("**🔄 How It Works**")
    steps = [
        ("1", "Upload a CSV dataset"),
        ("2", "AI profiles your data"),
        ("3", "AI cleans & encodes features"),
        ("4", "AI selects best plots"),
        ("5", "Visuals are generated"),
        ("6", "Full report is produced"),
    ]
    for num, txt in steps:
        st.markdown(
            f'<div class="workflow-step"><div class="num">{num}</div><div class="txt">{txt}</div></div>',
            unsafe_allow_html=True,
        )
    st.markdown("")
    st.caption("💡 If the AI is confused about your data, it will ask you directly in the chat below.")

# ─────────────────────────────────────────
#  Hero Banner (shown before analysis)
# ─────────────────────────────────────────
if not st.session_state.logs:
    st.markdown(
        """
        <div class="hero">
            <h1>🧠 AI Data Scientist</h1>
            <p>Upload a CSV from the sidebar and let the AI automatically profile, clean, visualize, and explain your dataset — with Human-in-the-Loop support when needed.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col1, col2, col3 = st.columns(3)
    col1.markdown('<div class="plan-card">📊 <b>Auto Profiling</b><br/>Shape, dtypes, missing values</div>', unsafe_allow_html=True)
    col2.markdown('<div class="plan-card">🧹 <b>Smart Cleaning</b><br/>Drop useless cols, encode cats</div>', unsafe_allow_html=True)
    col3.markdown('<div class="plan-card">📈 <b>3 Plot Types</b><br/>Uni · Bi · Multivariate heatmap</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────
#  Step-by-Step Results
# ─────────────────────────────────────────
for log in st.session_state.logs:

    # ── Step 1: Profiling ──
    if log["type"] == "profiler":
        profile = log["data"]
        with st.expander("📊 Step 1 — Data Profiling", expanded=True):
            st.markdown('<div class="step-badge">PROFILING COMPLETE</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            c1.metric("🗂️ Total Rows", f"{profile['shape'][0]:,}")
            c2.metric("📋 Total Columns", profile["shape"][1])
            missing_count = sum(1 for v in profile["missing"].values() if v > 0)
            c3.metric("⚠️ Columns with Nulls", missing_count)

            st.markdown("**Column Data Types**")
            # Build a colour-coded pill for every column
            def _type_tag(dtype_str):
                d = dtype_str.lower()
                if 'int' in d:   return 'tag-int',   dtype_str
                if 'float' in d: return 'tag-float',  dtype_str
                if 'object' in d or 'str' in d: return 'tag-object', 'text'
                if 'bool' in d:  return 'tag-bool',  dtype_str
                return 'tag-other', dtype_str

            pills_html = '<div class="dtype-grid">'
            for col, dtype in profile["dtypes"].items():
                css_cls, label = _type_tag(dtype)
                pills_html += (
                    f'<div class="dtype-pill">'
                    f'<span class="col-name">{col}</span>'
                    f'<span class="type-tag {css_cls}">{label}</span>'
                    f'</div>'
                )
            pills_html += '</div>'
            st.markdown(pills_html, unsafe_allow_html=True)

            missing_filtered = {k: v for k, v in profile["missing"].items() if v > 0}
            if missing_filtered:
                st.markdown("**Missing Values (columns affected)**")
                df_missing = pd.DataFrame.from_dict(missing_filtered, orient="index", columns=["Missing Count"])
                df_missing["% Missing"] = (df_missing["Missing Count"] / profile["shape"][0] * 100).round(2).astype(str) + "%"
                st.dataframe(df_missing, use_container_width=True)
            else:
                st.markdown('<div class="info-banner">✅ No missing values found in this dataset.</div>', unsafe_allow_html=True)

    # ── Step 2: Cleaning ──
    elif log["type"] == "cleaning_plan":
        plan = log["data"]
        with st.expander("🧹 Step 2 — Data Cleaning & Feature Selection", expanded=True):
            st.markdown('<div class="step-badge">CLEANING COMPLETE</div>', unsafe_allow_html=True)
            target = plan.get("target_variable", "None")
            st.markdown(
                f'<div class="info-banner">🎯 <b>Target Variable Identified:</b> <code>{target}</code><br/>'
                f'All remaining categorical columns have been label-encoded to numeric values.</div>',
                unsafe_allow_html=True,
            )
            drops = plan.get("features_to_drop", [])
            if drops:
                st.markdown(f"**{len(drops)} feature(s) removed by AI:**")
                for d in drops:
                    st.markdown(
                        f'<div class="drop-card">🗑️ <b>{d["feature"]}</b><br/><span style="color:#fca5a5;font-size:0.87rem">{d["reason"]}</span></div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown('<div class="info-banner">✅ No features were dropped — all columns are useful.</div>', unsafe_allow_html=True)

    # ── Step 3: Plot Plan ──
    elif log["type"] == "plot_plan":
        plan = log["data"]
        with st.expander("📈 Step 3 — Visualization Plan", expanded=True):
            st.markdown('<div class="step-badge">PLAN READY</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown('<div class="plan-card">📉 <b>Univariate</b><br/>Analysing distribution of one feature</div>', unsafe_allow_html=True)
                st.code(plan.get("univariate", "N/A"))
            with c2:
                biv = plan.get("bivariate", {})
                st.markdown('<div class="plan-card">🔀 <b>Bivariate</b><br/>Comparing two features</div>', unsafe_allow_html=True)
                st.code(f"{biv.get('x', '?')}  vs  {biv.get('y', '?')}")
            with c3:
                st.markdown('<div class="plan-card">🌡️ <b>Multivariate</b><br/>Correlation Heatmap (all numeric)</div>', unsafe_allow_html=True)
                st.code("Auto-generated")

    # ── Step 4: Plots ──
    elif log["type"] == "plots":
        plots = log["data"]
        st.markdown('<div class="section-title">🖼️ Step 4 — Generated Visualizations</div>', unsafe_allow_html=True)
        labels = ["Univariate Analysis", "Bivariate Analysis", "Multivariate Heatmap"]
        cols = st.columns(len(plots)) if len(plots) > 1 else st.columns(1)
        for i, plot_path in enumerate(plots):
            label = labels[i] if i < len(labels) else f"Plot {i+1}"
            with cols[i]:
                st.markdown(f"**{label}**")
                st.image(plot_path, use_container_width=True)

    # ── Step 5: Report ──
    elif log["type"] == "report":
        st.markdown('<div class="section-title">📝 Step 5 — AI Final Report</div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(log["data"])
        # Inline download button right below the report
        report_md = build_report_markdown()
        st.download_button(
            label="⬇️ Download Full Report (.md)",
            data=report_md.encode("utf-8"),
            file_name="ai_data_scientist_report.md",
            mime="text/markdown",
            key="inline_download",
        )

# ─────────────────────────────────────────
#  HITL Chat Section
# ─────────────────────────────────────────
for msg in st.session_state.chat_history[1:]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if "file_path" in st.session_state and "config" in st.session_state:
    state = st.session_state.graph_app.get_state(st.session_state.config)
    next_node = state.next

    if next_node and "ask_human" in next_node:
        latest_msg = state.values.get("human_question", "I need your clarification to proceed.")

        st.markdown(
            '<div class="hitl-banner">🤔 <b>AI needs your input to proceed.</b> Please answer the question below.</div>',
            unsafe_allow_html=True,
        )
        with st.chat_message("assistant", avatar="🧠"):
            st.write(latest_msg)

        user_input = st.chat_input("Type your answer here and press Enter…")
        if user_input:
            st.session_state.chat_history.append({"role": "assistant", "content": latest_msg})
            st.session_state.chat_history.append({"role": "user", "content": user_input})

            st.session_state.graph_app.update_state(
                st.session_state.config,
                {"messages": [HumanMessage(content=user_input)], "human_question": ""},
                as_node="ask_human",
            )

            with st.spinner("🔄 Resuming analysis with your guidance…"):
                for event in st.session_state.graph_app.stream(None, st.session_state.config):
                    process_stream_event(event)
            st.rerun()
