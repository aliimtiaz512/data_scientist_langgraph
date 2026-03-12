import streamlit as st
import os
import uuid
import tempfile
import json
import pandas as pd
from main import app as graph_app

st.set_page_config(page_title="AI Data Scientist", page_icon="📊", layout="wide")

st.title("📊 Data Strategist AI")

# --- Custom Styling (Enterprise Theme) ---
st.markdown("""
<style>
    /* Styled Metric Cards */
    div[data-testid="metric-container"] {
        background-color: #1C1F26;
        border: 1px solid #2D323A;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0px 4px 8px rgba(0, 0, 0, 0.2);
        transition: transform 0.2s ease-in-out, border 0.2s ease-in-out;
    }
    
    div[data-testid="metric-container"]:hover {
        transform: translateY(-2px);
        border: 1px solid #4F8BF9;
        box-shadow: 0px 6px 12px rgba(79, 139, 249, 0.15);
    }
    
    /* Metric Labels & Values */
    div[data-testid="stMetricLabel"] > div > div {
        font-size: 16px !important;
        font-weight: 600 !important;
        color: #A0AEC0 !important;
    }
    
    div[data-testid="stMetricValue"] > div {
        font-size: 36px !important;
        font-weight: 700 !important;
        color: #FFFFFF !important;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        background-color: transparent;
        padding: 0px 10px;
        border-bottom: 2px solid #2D323A;
        margin-bottom: 20px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 0px 15px;
        font-weight: 600;
        color: #A0AEC0;
    }
    .stTabs [aria-selected="true"] {
        color: #4F8BF9 !important;
        border-bottom-color: #4F8BF9 !important;
    }
    
    /* Section Headers */
    h3 {
        padding-bottom: 10px;
        font-weight: 600;
        color: #FFFFFF;
    }
</style>
""", unsafe_allow_html=True)

# --- Session Management ---
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "workspace_dir" not in st.session_state:
    st.session_state.workspace_dir = tempfile.mkdtemp(prefix="eda_workspace_")

if "file_path" not in st.session_state:
    st.session_state.file_path = None

config = {"configurable": {"thread_id": st.session_state.thread_id}}

def submit_feedback(feedback_text, node_name):
    # Update state with feedback
    graph_app.update_state(config, {"human_feedback": feedback_text}, as_node=node_name)
    # Resume execution
    with st.spinner("AI is reasoning..."):
        for event in graph_app.stream(None, config):
            pass
    st.rerun()

# --- Sidebar: Advanced Menu ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/8653/8653200.png", width=60)
    st.title("LangGraph Orchestrator")
    st.caption("v2.1 Enterprise Edition")
    
    st.markdown("---")
    
    st.header("📂 1. Upload Data")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"], help="Limit 200MB per file")
    
    if uploaded_file is not None:
        if st.session_state.file_path is None or st.session_state.get("last_uploaded") != uploaded_file.name:
            st.session_state.thread_id = str(uuid.uuid4())
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            
            st.session_state.workspace_dir = tempfile.mkdtemp(prefix="eda_workspace_")
            file_path = os.path.join(st.session_state.workspace_dir, "data.csv")
            
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
                
            st.session_state.file_path = file_path
            st.session_state.last_uploaded = uploaded_file.name
            st.session_state.started = False
            st.success("File uploaded securely!")
            
    st.markdown("---")
    st.header("⚙️ 2. Advanced Settings")
    with st.expander("Model Configuration"):
         st.slider("AI Creativity (Temperature)", min_value=0.0, max_value=1.0, value=0.0, step=0.1, help="Higher values create more varied insights.")
         st.selectbox("Imputation Strategy", ["Auto-Detect (AI)", "Mean", "Median", "Mode", "Drop All Missing"])
         st.checkbox("Enable Profiling Deep-Dive", value=True)
         
    st.markdown("---")
    if st.button("🔄 Restart Complete Session", use_container_width=True, type="secondary"):
        st.session_state.clear()
        st.rerun()

if not st.session_state.file_path:
    st.info("👈 Please upload a dataset to begin the analysis.")
    st.stop()
    
# --- Main Logic ---
# Button to start the agent if not started
if not st.session_state.get("started", False):
    if st.button("🚀 Profile Data & Plan Analysis", type="primary"):
        st.session_state.started = True
        initial_state = {
            "file_path": st.session_state.file_path,
            "workspace_dir": st.session_state.workspace_dir,
            "messages": [],
            "human_feedback": ""
        }
        with st.spinner("Extracting profile & planning feature engineering..."):
            for event in graph_app.stream(initial_state, config):
                pass
        st.rerun()
    st.stop()


# --- UI Components ---
def render_dataset_profile(path: str, title: str, icon: str = "📄"):
    """Reusable function to render the metric cards and data table for any CSV."""
    if not path or not os.path.exists(path):
        return
        
    st.markdown("---")
    st.subheader(f"{icon} {title}")
    try:
        df = pd.read_csv(path)
        
        # 1. Top Level Metrics (Card Structure)
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("🗂️ Total Rows", f"{df.shape[0]:,}")
        col2.metric("📊 Total Columns", f"{df.shape[1]:,}")
        missing_total = df.isnull().sum().sum()
        col3.metric("❓ Total Missing", f"{missing_total:,}")
        cols_w_missing = (df.isnull().sum() > 0).sum()
        col4.metric("⚠️ Cols w/ Missing", f"{cols_w_missing:,}")
        
        # 2. Tabs for deep dive
        tab1, tab2, tab3 = st.tabs(["📋 Data Preview", "🛠️ Schema", "❌ Missing Data"])
        
        with tab1:
            st.dataframe(df.head(10), use_container_width=True)
            
        with tab2:
            dtypes_df = pd.DataFrame(df.dtypes, columns=['Data Type']).reset_index()
            dtypes_df.rename(columns={'index': 'Column Name'}, inplace=True)
            dtypes_df['Data Type'] = dtypes_df['Data Type'].astype(str)
            st.dataframe(dtypes_df, use_container_width=True, hide_index=True)
            
        with tab3:
            missing_df = pd.DataFrame(df.isnull().sum(), columns=['Missing Count'])
            missing_df = missing_df[missing_df['Missing Count'] > 0].reset_index()
            missing_df.rename(columns={'index': 'Column Name'}, inplace=True)
            if not missing_df.empty:
                missing_df['Missing %'] = (missing_df['Missing Count'] / len(df) * 100).round(2)
                st.dataframe(
                    missing_df, 
                    use_container_width=True, 
                    hide_index=True,
                    column_config={
                        "Missing %": st.column_config.ProgressColumn("Missing %", format="%.2f%%", min_value=0, max_value=100)
                    }
                )
            else:
                st.success("No missing values found in the dataset! 🎉")
    except Exception as e:
        st.error(f"Error rendering profile: {e}")

# Retrieve Current State
state = graph_app.get_state(config)
if not state.values:
    st.error("Workflow state is empty. Please restart the session.")
    st.stop()

current_node = state.next[0] if state.next else None

# --- Sidebar: Pipeline Status ---
with st.sidebar:
    st.markdown("---")
    st.subheader("🚥 Pipeline Status")
    if not st.session_state.get("started"):
        st.info("Waiting for data upload...")
    elif current_node == "HumanReviewFeature":
        st.warning("⏳ Pending Feature Review")
    elif current_node == "HumanReview":
        st.warning("⏳ Pending Plotting Review")
    elif not current_node and state.values.get("cleaned_data_path"):
        st.success("✅ Analysis Complete")
    else:
        st.info("🔄 Processing...")
# --- Dashboard Rendering ---
# Always show the original raw dataset profile
if st.session_state.get("file_path"):
    render_dataset_profile(st.session_state.file_path, "Raw Dataset Profile", "📄")

# If we have passed the feature engineering stage, show the newly cleaned dataset profile to prove the results!
if current_node == "HumanReview" or (not current_node and state.values.get("cleaned_data_path")):
    clean_path = state.values.get("cleaned_data_path")
    if clean_path:
        render_dataset_profile(clean_path, "Cleaned Dataset Profile (Engineered)", "✨")
        
        # Display the feature engineering logic that was applied in a collapsible expander
        with st.expander("🛠️ View Applied Feature Engineering Steps"):
            plan = state.values.get("feature_engineering_plan", [])
            for step in plan:
                action = step.get('action')
                icon = "🔢" if action == "encode_label" else "🗑️" if action == "drop_column" else "🩹"
                st.markdown(f"**{icon} {action}:** `{', '.join(step.get('features', []))}`")
                st.caption(f"Reasoning: {step.get('reasoning')}")

# --- Checkpoint 1: Feature Engineering ---
if current_node == "HumanReviewFeature":
    st.header("🛠️ Feature Engineering Plan")
    needs_clarification = state.values.get("needs_clarification", False)

    if needs_clarification:
        st.warning("⚠️ The AI needs clarification before proceeding.")
        st.write(f"**AI Question:** {state.values.get('llm_question')}")
        options = state.values.get("llm_options", [])
        
        if options:
            selected_option = st.radio("Choose an option:", options)
            custom_feedback = st.text_input("Or customize instructions:")
            if st.button("Submit Answer"):
                final_feedback = custom_feedback if custom_feedback else selected_option
                submit_feedback(final_feedback, "HumanReviewFeature")
        else:
            custom_feedback = st.text_input("Your instructions:")
            if st.button("Submit Answer"):
                submit_feedback(custom_feedback, "HumanReviewFeature")
    else:
        plan = state.values.get("feature_engineering_plan", [])
        if plan:
            for step in plan:
                with st.container(border=True):
                    # Emphasize encode_label action to show off the new functionality visually!
                    action = step.get('action')
                    icon = "🔢" if action == "encode_label" else "🗑️" if action == "drop_column" else "🩹"
                    st.markdown(f"**Action:** `{action}` {icon}")
                    st.markdown(f"**Features:** {', '.join(step.get('features', []))}")
                    st.info(f"💡 **AI Reasoning:** {step.get('reasoning')}")
        else:
            st.info("No feature engineering steps proposed.")
            
        st.subheader("Human Input")
        col1, col2 = st.columns([3, 1])
        with col1:
            feedback = st.chat_input("Request changes (e.g., 'Don't drop the Salary column')")
            if feedback:
                submit_feedback(feedback, "HumanReviewFeature")
        with col2:
            if st.button("✅ Approve Plan", use_container_width=True, type="primary"):
                submit_feedback("", "HumanReviewFeature")


# --- Checkpoint 2: Plotting & Analysis ---
elif current_node == "HumanReview":
    st.header("📈 Analysis & Plotting Plan")
    needs_clarification = state.values.get("needs_clarification", False)

    if needs_clarification:
        st.warning("⚠️ The AI needs clarification about the plots.")
        st.write(f"**AI Question:** {state.values.get('llm_question')}")
        options = state.values.get("llm_options", [])
        
        if options:
            selected_option = st.radio("Choose an option:", options)
            custom_feedback = st.text_input("Or customize instructions:")
            if st.button("Submit Answer"):
                final_feedback = custom_feedback if custom_feedback else selected_option
                submit_feedback(final_feedback, "HumanReview")
        else:
            custom_feedback = st.text_input("Your instructions:")
            if st.button("Submit Answer"):
                submit_feedback(custom_feedback, "HumanReview")
    else:
        plan = state.values.get("analysis_plan", [])
        if plan:
            for step in plan:
                with st.container(border=True):
                    st.markdown(f"### 📈 **{step.get('category').title()} Analysis**")
                    st.markdown(f"**Target Features:** `{', '.join(step.get('features', []))}`")
                    st.info(f"💡 **AI Reasoning:** {step.get('reasoning')}")
        else:
            st.info("No plots proposed.")
            
        st.subheader("Human Input")
        col1, col2 = st.columns([3, 1])
        with col1:
            feedback = st.chat_input("Request changes (e.g., 'Use a scatterplot instead of a boxplot')")
            if feedback:
                submit_feedback(feedback, "HumanReview")
        with col2:
            if st.button("✅ Generate Plots", use_container_width=True, type="primary"):
                submit_feedback("", "HumanReview")

# --- Finished Setup ---
elif not current_node:
    st.header("🎉 Analysis Completed")
    st.success("The data pipeline has finished executing!")
    
    # 1. Output the Plots
    workspace_dir = state.values.get("workspace_dir")
    if workspace_dir and os.path.exists(workspace_dir):
        files = os.listdir(workspace_dir)
        plot_files = [f for f in files if f.endswith(".png")]
        
        if plot_files:
            st.subheader("Visualizations")
            cols = st.columns(min(len(plot_files), 3))
            
            for idx, plot_file in enumerate(plot_files):
                img_path = os.path.join(workspace_dir, plot_file)
                # Streamlit can render file paths directly
                cols[idx % 3].image(img_path, caption=plot_file, use_container_width=True)
        else:
            st.info("No visualizations were generated.")
            
        # 2. Provide Cleaned Data Download
        clean_data_path = state.values.get("cleaned_data_path")
        if clean_data_path and os.path.exists(clean_data_path):
            st.subheader("Downloads")
            with open(clean_data_path, "rb") as f:
                st.download_button(
                    label="📥 Download Cleaned Dataset (CSV)",
                    data=f,
                    file_name="cleaned_data.csv",
                    mime="text/csv"
                )
