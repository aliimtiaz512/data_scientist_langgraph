import pandas as pd
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Annotated, Literal, TypedDict, Dict, Any, List
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, BaseMessage, AIMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from state import AgentState


def _get_llm(json_mode: bool = False):
    """Create a ChatOpenAI instance with the API key read at call-time.
    This is the only reliable approach on Streamlit Cloud where
    os.environ may be populated after module import."""
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY is not set. "
            "Add it to .streamlit/secrets.toml or the Streamlit Cloud dashboard."
        )
    kwargs = dict(model="gpt-4o", temperature=0, api_key=api_key)
    if json_mode:
        kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
    return ChatOpenAI(**kwargs)

def get_df_info(df: pd.DataFrame) -> Dict[str, Any]:
    return {
        "shape": list(df.shape),
        "dtypes": {k: str(v) for k, v in df.dtypes.items()},
        "missing": df.isnull().sum().to_dict(),
        "head": df.head(3).astype(str).to_dict(orient="records")
    }

def profiler(state: AgentState):
    df = pd.read_csv(state["data_path"])
    profile = get_df_info(df)
    return {"profile": profile}

def cleaner_planner(state: AgentState):
    # Only plan cleaning once
    if state.get("cleaning_plan"):
        return {}
        
    llm = _get_llm(json_mode=True)
    
    prompt = f"""You are an AI Data Scientist. Your current task is Data Cleaning and Target Variable Identification.
Review this dataset profile:
{json.dumps(state['profile'], indent=2)}

Decide which columns to drop (e.g. IDs, high variance text, single value columns). 
Attempt to identify the 'target_variable' for predictions or primary analysis.

If you are confused about the target variable, or which features to drop, formulate a question for the human.
You MUST respond in valid JSON format.

If you need human clarification, return:
{{
    "question_for_human": "Your specific question here..."
}}

If you are completely confident and ready to proceed without human input, return:
{{
    "question_for_human": "",
    "target_variable": "name of target column or 'None'",
    "features_to_drop": [
        {{"feature": "col_name", "reason": "Why you are dropping it..."}}
    ]
}}"""
    msgs = [SystemMessage(content=prompt)] + state.get("messages", [])
    response = llm.invoke(msgs)
    result = json.loads(response.content)
    
    # Check if a question is asked
    question = result.get("question_for_human", "").strip()
    if question:
        return {
            "human_question": question, 
            "current_phase": "cleaning_planning", 
            "messages": [AIMessage(content=question)]
        }
        
    # Proceed to clean the data based on JSON response
    df = pd.read_csv(state["data_path"])
    drop_cols = [f["feature"] for f in result.get("features_to_drop", []) if f["feature"] in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)
        
    # Convert categorical columns to numerical after dropping
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype.name == 'category':
            df[col] = df[col].astype('category').cat.codes
            
    cleaned_path = state["data_path"].replace(".csv", "_cleaned.csv")
    df.to_csv(cleaned_path, index=False)
    
    new_profile = get_df_info(df)
    
    return {
        "cleaning_plan": result,
        "cleaned_data_path": cleaned_path,
        "profile": new_profile,
        "human_question": "",
        "target_variable": result.get("target_variable", "None")
    }

def route_cleaner(state: AgentState):
    if state.get("human_question"):
        return "ask_human"
    return "plot_planner"

def plot_planner(state: AgentState):
    if state.get("plot_plan"):
        return {}
        
    llm = _get_llm(json_mode=True)
    prompt = f"""You are an AI Data Scientist. Your current task is Planning Visualizations.
Review the CLEANED dataset profile:
{json.dumps(state['profile'], indent=2)}
Target Variable identified in previous step: {state.get('target_variable', 'Not specified')}

Plan Univariate and Bivariate analysis based ONLY on columns that currently exist in the profile.
You MUST pick exactly ONE best column for univariate analysis.
You MUST pick exactly ONE best pair of columns for bivariate analysis.
Multivariate analysis (Correlation Heatmap of ALL numeric features) logic is handled automatically by the system. Do NOT include it in your output.

If you are confused about what features to plot alongside the target variable, formulate a question for the human.
You MUST respond in valid JSON format.

If you need human clarification, return:
{{
    "question_for_human": "Your specific question here..."
}}

If you are confident and ready to proceed, return:
{{
    "question_for_human": "",
    "univariate": "col1",
    "bivariate": {{"x": "col1", "y": "col2"}}
}}"""
    msgs = [SystemMessage(content=prompt)] + state.get("messages", [])
    response = llm.invoke(msgs)
    result = json.loads(response.content)
    
    question = result.get("question_for_human", "").strip()
    if question:
        return {
            "human_question": question, 
            "current_phase": "plot_planning", 
            "messages": [AIMessage(content=question)]
        }
        
    return {"plot_plan": result, "human_question": ""}

def route_plot_planner(state: AgentState):
    if state.get("human_question"):
        return "ask_human"
    return "executor"

def ask_human(state: AgentState):
    """Dummy node representing human interruption."""
    pass

def route_human_return(state: AgentState):
    if state["current_phase"] == "cleaning_planning":
        return "cleaner_planner"
    return "plot_planner"

def executor(state: AgentState):
    df = pd.read_csv(state["cleaned_data_path"])
    plan = state["plot_plan"]
    
    plots = []
    os.makedirs("workspace", exist_ok=True)
    
    # Univariate Plotting
    univ_col = plan.get("univariate", "")
    if univ_col and univ_col in df.columns:
        plt.figure(figsize=(8,5))
        if pd.api.types.is_numeric_dtype(df[univ_col]):
            sns.histplot(df[univ_col], kde=True)
        else:
            sns.countplot(data=df, x=univ_col)
        path = f"workspace/uni_{univ_col}.png"
        plt.title(f"Univariate Analysis: {univ_col}")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        plots.append(path)
            
    # Bivariate Plotting
    biv_pair = plan.get("bivariate", {})
    if biv_pair:
        x = biv_pair.get("x")
        y = biv_pair.get("y")
        if x in df.columns and y in df.columns:
            plt.figure(figsize=(8,5))
            if pd.api.types.is_numeric_dtype(df[x]) and pd.api.types.is_numeric_dtype(df[y]):
                sns.scatterplot(data=df, x=x, y=y)
            elif pd.api.types.is_numeric_dtype(df[y]):
                sns.boxplot(data=df, x=x, y=y)
            elif pd.api.types.is_numeric_dtype(df[x]):
                sns.boxplot(data=df, x=y, y=x)
            else:
                sns.scatterplot(data=df, x=x, y=y)
            path = f"workspace/bi_{x}_{y}.png"
            plt.title(f"Bivariate Analysis: {x} vs {y}")
            plt.tight_layout()
            plt.savefig(path)
            plt.close()
            plots.append(path)
            
    # Multivariate Plotting
    # Heatmap logic: ALWAYS visualize correlations across ALL remaining numeric features.
    numeric_df = df.select_dtypes(include=['number'])
    if not numeric_df.empty and numeric_df.shape[1] > 1:
        plt.figure(figsize=(10,8))
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
        path = "workspace/multi_heatmap.png"
        plt.title("Multivariate Analysis: Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        plots.append(path)
        
    return {"plots": plots}

def reporter(state: AgentState):
    llm = _get_llm()
    prompt = f"""You are an AI Data Scientist. You have finished analyzing the dataset.
Generate a Final Report summarizing what you did to this dataset and why.

- Initial Dataset Shape: {json.dumps(state['profile']['shape'])}
- Dropped Features and Reasons: {json.dumps(state.get('cleaning_plan', {}).get('features_to_drop', []))}
- Target Variable: {state.get('target_variable', 'None')}
- Plots generated for: {json.dumps(state.get('plot_plan', {}))}
- The dataset after cleaning now has {state['profile']['shape'][0]} rows and {state['profile']['shape'][1]} columns.

Be sure to highlight that a multivariate heatmap was generated for all remaining numeric features in the cleaned dataset to identify comprehensive correlations.
Format this cleanly in Markdown text. Focus on explaining 'Why' certain decisions were made.
"""
    response = llm.invoke([SystemMessage(content=prompt)])
    return {"report": response.content}

def create_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("profiler", profiler)
    workflow.add_node("cleaner_planner", cleaner_planner)
    workflow.add_node("ask_human", ask_human)
    workflow.add_node("plot_planner", plot_planner)
    workflow.add_node("executor", executor)
    workflow.add_node("reporter", reporter)
    
    # Data is profiled, then goes to cleaning plan
    workflow.add_edge(START, "profiler")
    workflow.add_edge("profiler", "cleaner_planner")
    
    # Cleaner either asks human or goes to planning plots
    workflow.add_conditional_edges("cleaner_planner", route_cleaner, {"ask_human": "ask_human", "plot_planner": "plot_planner"})
    
    # If human answers, return to appropriate phase
    workflow.add_conditional_edges("ask_human", route_human_return, {"cleaner_planner": "cleaner_planner", "plot_planner": "plot_planner"})
    
    # Plot planner either asks human or proceeds to execute
    workflow.add_conditional_edges("plot_planner", route_plot_planner, {"ask_human": "ask_human", "executor": "executor"})
    
    # Execution generates plots and Final report summarizes
    workflow.add_edge("executor", "reporter")
    workflow.add_edge("reporter", END)
    
    # Interrupt before ask_human for HITL functionality
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory, interrupt_before=["ask_human"])
    
    return app
