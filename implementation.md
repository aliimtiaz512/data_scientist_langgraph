# Implementation Summary

## Overview
This project, `data_scientist_langgraph`, is an enterprise-grade, agentic Exploratory Data Analysis (EDA) application built using **LangGraph**, **Streamlit**, and **OpenAI**. It serves as an automated, conversational AI data scientist capable of profiling datasets, planning feature engineering, and orchestrating comprehensive analytical plotting schemas.

## Core Pipeline (LangGraph Architecture)
The workflow is built as an orchestrated state graph over two distinct phases (defined in `main.py`):

### 1. Feature Engineering Phase
- **`DatasetProfiler`**: Efficiently extracts lightweight diagnostic metadata (e.g., dataset shape, dataframe info, missing value counts) directly from the uploaded CSV to minimize token usage without exposing raw dataset rows.
- **`FeaturePlanner`**: Determines the most viable feature engineering steps (targeting useless features, dropping/imputing columns) to solely prepare data for visualization.
- **`HumanReviewFeature` (Checkpoint)**: Graph execution pauses. The user is presented with the feature plan and can respond with conversational feedback.
-  **Conditional Routing**: The system iteratively loops back to `FeaturePlanner` to redesign based on manual feedback, or pushes forward to `FeatureExecutor` upon approval.

### 2. Plotting & Analysis Phase
- **`AnalysisPlanner`**: The AI Brain. Acting on the prepared data, it formulates a structured JSON payload defining up to 5 critical insight visualizations (e.g., specific graph types: scatterplots, heatmaps, histograms, boxplots) along with clear textual reasoning.
- **`HumanReview` (Checkpoint)**: Graph execution halts again. The user can review the proposed plots and send chat-based feedback to modify them (e.g. "Focus the heatmap on just salary").
- **`PlotExecutor`**: A specialized deterministic engine that ingests the finalized graph structure arrays and binds Python `matplotlib/seaborn` code strictly to generate safely-sandboxed, high-resolution `.png` images.

## Key Technical Decisions
- **Conversational Human-in-the-Loop (HITL)**: Uses persistent checkpointer memory (`MemorySaver`) to allow the user to interrupt tasks, discuss changes, and iteratively align the AI’s data strategy prior to any concrete code evaluation.
- **Zero Arbitrary Execution**: Rather than allowing an LLM to blindly write and `eval()` Python scripts, the graph enforces strict outputs in structured `Pydantic` models that dictate a predefined pipeline.
- **Data Privacy & Isolation**: Operating variables (including images and transient CSV datasets) are saved and referenced via isolated, session-specific temporary workspace folders for enterprise safety.
