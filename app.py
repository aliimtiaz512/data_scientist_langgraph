import streamlit as st
import pandas as pd
import glob
import os
import tempfile
from langgraph.checkpoint.memory import MemorySaver
from main import workflow

# Configure the Streamlit page
st.set_page_config(page_title="AI Data Scientist", layout="wide", initial_sidebar_state="expanded")

st.title("Conversational AI Data Scientist 📊")
st.markdown("Upload a dataset, let the AI suggest 5 charts with reasoning, and if you don't like it, literally tell it what to change in the text box below!")

# Initialize session state variables safely
def init_state():
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = f"thread_{os.urandom(4).hex()}"
    if "temp_dir" not in st.session_state:
        st.session_state.temp_dir = tempfile.TemporaryDirectory()
    if "memory" not in st.session_state:
        st.session_state.memory = MemorySaver()
    if "app" not in st.session_state:
        st.session_state.app = workflow.compile(
            checkpointer=st.session_state.memory,
            interrupt_before=["HumanReview"]
        )
    if "status" not in st.session_state:
        st.session_state.status = "idle" # "idle", "paused", "finished"

init_state()
config = {"configurable": {"thread_id": st.session_state.thread_id}}
workspace_path = st.session_state.temp_dir.name

def reset_session():
    # Cleanup old explicit temp folder if it exists
    if "temp_dir" in st.session_state:
        st.session_state.temp_dir.cleanup()
    # Create entirely new session UUID and directory
    st.session_state.temp_dir = tempfile.TemporaryDirectory()
    st.session_state.thread_id = f"thread_{os.urandom(4).hex()}"
    st.session_state.status = "idle"

# Sidebar for file upload
with st.sidebar:
    st.header("1. Upload Data")
    
    def on_upload_change():
        # When a new file is dropped in, clear the old session and start fresh
        reset_session()
        
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"], key="file_upload", on_change=on_upload_change)
    
    if uploaded_file is not None:
        file_path = os.path.join(workspace_path, "data.csv")
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success("File securely uploaded to a temporary session workspace!")
        
        st.markdown("---")
        st.header("2. AI Analysis")
        if st.button("Generate Plan", use_container_width=True):
            # Clean up old plots in the temp folder before starting
            for img in glob.glob(os.path.join(workspace_path, "plot_*.png")):
                os.remove(img)
                
            with st.spinner("AI is studying your dataset..."):
                initial_state = {
                    "file_path": file_path, 
                    "workspace_dir": workspace_path,
                    "messages": []
                }
                for chunk in st.session_state.app.stream(initial_state, config=config, stream_mode="values"):
                    pass
                st.session_state.status = "paused"

# Main Screen Logic
if st.session_state.status == "paused":
    st.markdown("### 🛑 Human-in-the-Loop Review")
    st.info("The AI has constructed a 5-step master plan. Review its reasoning and properties before giving approval.")
    
    current_state = st.session_state.app.get_state(config)
    plan = current_state.values.get("analysis_plan", [])
    
    # Display the plan beautifully with the Reasoning outputs
    for i, step in enumerate(plan):
        with st.expander(f"Plot {i+1}: {step['plot_type'].capitalize()} ({step['category']}) - Features: {step['features']}", expanded=True):
            st.markdown(f"**AI Reasoning:** *{step['reasoning']}*")

    st.markdown("---")
    st.markdown("#### 🗣️ Conversational Feedback")
    user_feedback = st.text_input("Not what you had in mind? Tell the AI to redraw something else (e.g. 'I do not want a heatmap, make a pie chart instead or focus on Age').")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Approve Plan & Draw Graphs", type="primary", use_container_width=True):
            with st.spinner("Executing Python charts..."):
                # Pass forward with blank feedback so router knows to execute
                st.session_state.app.update_state(config, {"human_feedback": ""})
                for chunk in st.session_state.app.stream(None, config=config, stream_mode="values"):
                    pass
            st.session_state.status = "finished"
            st.rerun()
            
    with col2:
        if st.button("🔄 Send Feedback to AI", use_container_width=True):
            if user_feedback.strip() == "":
                st.warning("Please enter feedback before submitting.")
            else:
                with st.spinner("AI is rethinking its plan based on your feedback..."):
                    # Update state with user string, Stream forward to execute the routing loop!
                    st.session_state.app.update_state(config, {"human_feedback": user_feedback})
                    for chunk in st.session_state.app.stream(None, config=config, stream_mode="values"):
                        pass
                st.rerun()

elif st.session_state.status == "finished":
    st.markdown("### ✅ Visuals Generated")
    st.success("The PlotExecutor node successfully resolved the JSON payload.")
    
    current_state = st.session_state.app.get_state(config)
    if current_state.values.get("error_message"):
        st.error(f"Error Hit: {current_state.values.get('error_message')}")
    
    st.markdown("---")
    st.markdown("#### Gallery")
    
    plots = glob.glob(os.path.join(workspace_path, "plot_*.png"))
    if len(plots) > 0:
        cols = st.columns(2)
        for i, plot_file in enumerate(plots):
            with cols[i % 2]:
                st.image(plot_file, caption=os.path.basename(plot_file), use_container_width=True)
    else:
        st.warning("No plot files found.")
        
    st.markdown("---")
    if st.button("Reset Session"):
        reset_session()
        st.rerun()

elif st.session_state.status == "idle":
    st.info("Upload a CSV file and click 'Generate Plan' in the sidebar to begin interacting with the AI.")
