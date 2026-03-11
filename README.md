# 📊 Conversational AI Data Scientist (LangGraph + Streamlit)

An enterprise-grade, agentic Exploratory Data Analysis (EDA) application built with **LangGraph**, **Streamlit**, and **OpenAI**. This application acts as a tireless data strategist: it profiles datasets, designs an analytical plotting schema, and allows human stakeholders to conversationally edit the plan *before* any Python execution occurs.

---

## 🚀 Key Features & Business Value

- **Conversational Human-in-the-Loop (HITL)**: Uses LangGraph's checkpointing memory to pause the AI's execution. Users can review the AI's complex reasoning and optionally provide natural-language feedback (e.g., *"Change the heatmap to focus on salary and age"*). The AI will iteratively redesign the plan until explicitly approved.
- **Enterprise Security (No Code Execution)**: The AI **does not** generate or execute arbitrary Python scripts. Instead, it utilizes `Pydantic` structured JSON outputs to declare a plan. A secondary deterministic Python node parses that JSON and strictly routes it to sandboxed `seaborn` graphing templates. 
- **Cost-Optimized Profiling**: The system does not feed raw rows of big data into the LLM, keeping API costs fractionally low. Instead, it extracts a lightweight "Dataset Profile" (Shape, Types, Missing Values) via Pandas and feeds only that metadata into the AI's context window.
- **Sandboxed Memory Architecture**: Each active UI session spins up an isolated Python `tempfile` workspace. This prevents data contamination (meaning 10 users can use the app concurrently without overwriting each other's CSVs) and auto-deletes the datasets and visualizations from the server when the user session ends to prevent hard-drive bloat.

---

## 🧠 System Architecture

The application is structured around a highly efficient 3-node graph utilizing `LangGraph`:

1.  **`DatasetProfiler` Node**: Loads the user's uploaded `.csv` using Pandas. Rapidly calculates the data shape, data types, null counts, and a 3-row sample, packaging it into a compact Text Profile.
2.  **`AnalysisPlanner` Node**: The LLM Brain. Reads the Text Profile and the Chat History. Predicts the 5 most valuable insights and generates a structured JSON payload defining the exact feature clusters and the specific plot types needed (`histogram`, `scatterplot`, `boxplot`, `barplot`, `heatmap`, `countplot`, `pairplot`). It also returns its reasoning in Plain English.
3.  **`HumanReview` Checkpoint**: Graph execution halts. The Streamlit UI displays the AI's JSON plan and Reasoning. If the user provides text feedback, the system loops *back* to the `AnalysisPlanner`. If the user hits "Approve", the graph pushes forward.
4.  **`PlotExecutor` Node**: The Execution Engine. Iterates over the structured JSON and dynamically binds the features to strict `matplotlib`/`seaborn` generation endpoints, saving high-resolution `.png` files securely to the user's isolated temporary session folder.

---

## 🛠️ Project Structure

```text
├── app.py               # The Streamlit Frontend UI & Session Manager
├── main.py              # The LangGraph setup and edge routing configurations
├── nodes.py             # The core Agent logic (Data Profiling, AI Planner, Plot Engine)
├── state.py             # TypedDict defining the strict structure of the LangGraph memory
├── .env                 # Environment variables (OPENAI_API_KEY)
└── requirements.txt     # Python dependency snapshot
```

---

## 💻 How to Run It Locally

### 1. Requirements
Ensure you are running **Python 3.10+**.

### 2. Install Dependencies
Create a virtual environment, activate it, and install the specific dependencies:

```bash
pip install -r requirements.txt
```

### 3. Add API Keys
Create your OpenAI API Key and add them in example.env:

```example.env
OPENAI_API_KEY=sk-your-api-key-here
```

### 4. Run the Streamlit Application
Execute the frontend application using Streamlit:

```bash
streamlit run app.py
```

Upload any `.csv` file via the left sidebar and click **Generate Plan** to begin interacting with the AI Data Scientist!
