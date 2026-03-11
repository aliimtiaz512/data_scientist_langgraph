import pandas as pd
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from pydantic import BaseModel, Field
from typing import List, Literal, Optional
from state import EDAState
from dotenv import load_dotenv

load_dotenv()
# --- Pydantic Schema for Structured LLM Output ---
class PlotInstruction(BaseModel):
    category: Literal["univariate", "bivariate", "multivariate"] = Field(description="The analysis category.")
    plot_type: str = Field(description="The specific plot name, e.g. histogram, scatterplot, heatmap.")
    features: List[str] = Field(description="List of column names that will be plotted.")
    reasoning: str = Field(description="Explanation for the human of why this plot was chosen.")

class AnalysisPlan(BaseModel):
    plan: List[PlotInstruction] = Field(description="List of exactly 5 plot instructions to generate.")

# --- Nodes ---

def dataset_profiler(state: EDAState):
    """Replaces tools1.py and dataloader.py - Extracts everything instantly."""
    file_path = state.get("file_path", "")
    if not file_path or not file_path.endswith(".csv"):
        return {"error_message": "Invalid or missing .csv file path."}
    
    try:
        df = pd.read_csv(file_path)
        shape_info = f"Shape: {df.shape}"
        types_info = f"Data Types:\n{df.dtypes.to_string()}"
        missing_info = f"Missing Values:\n{df.isnull().sum().to_string()}"
        head_info = f"Head (Top 3):\n{df.head(3).to_string()}"
        
        profile = f"{shape_info}\n\n{types_info}\n\n{missing_info}\n\n{head_info}"
        return {"dataset_profile": profile, "error_message": ""}
    except Exception as e:
        return {"error_message": f"Error loading CSV: {str(e)}"}


def analysis_planner(state: EDAState):
    """Replaces llm_decider.py - Outputs a structured JSON plan and writes chat history."""
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    structured_llm = llm.with_structured_output(AnalysisPlan)
    
    # Construct exact message history
    if not state.get("messages"):
        sys_msg = SystemMessage(content="You are an AI Data Scientist. You analyze dataset profiles and determine exactly 5 optimal plots. Pick specific plot types (e.g. histogram, scatterplot, countplot, barplot, heatmap). EXPLAIN your reasoning for each.")
        human_msg = HumanMessage(content=f"Dataset Profile:\n{state.get('dataset_profile')}")
        msgs_to_send = [sys_msg, human_msg]
    else:
        # Carry over existing messages
        msgs_to_send = state["messages"].copy()
        feedback = state.get("human_feedback", "").strip()
        if feedback:
            msgs_to_send.append(HumanMessage(content=f"USER FEEDBACK (You must incorporate this): {feedback}. Create a completely revised set of 5 plots."))
            
    # Get structured response
    result_obj = structured_llm.invoke(msgs_to_send)
    plan_dicts = [p.model_dump() for p in result_obj.plan]
    
    # Append the internal response logic as an AIMessage so the LLM remembers what it did
    plan_json = json.dumps(plan_dicts, indent=2)
    new_messages = msgs_to_send + [AIMessage(content=f"I have built the following plan: {plan_json}")]
    
    return {
        "analysis_plan": plan_dicts, 
        "messages": new_messages,
        "human_feedback": "" # Flush feedback state
    }

def human_review(state: EDAState):
    """
    Dummy node that acts purely as our pause anchor for the HITL interruption.
    """
    return {}

def route_feedback(state: EDAState):
    """Router: if human gave feedback, go back to replan. Else, execute plots."""
    feedback = state.get("human_feedback", "").strip()
    if feedback:
        return "replan"
    return "execute"

def plot_executor(state: EDAState):
    """Replaces tool2.py - Loops over the JSON arrays dynamically and saves seaborn charts."""
    file_path = state.get("file_path", "")
    plan = state.get("analysis_plan", [])
    
    if not file_path or not plan:
        return {"error_message": "Missing file or plan."}
        
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        return {"error_message": f"Plot execution error: {e}"}
        
    sns.set_theme(style="whitegrid", palette="muted")
    
    for idx, instruction in enumerate(plan):
        cat = instruction.get("category", "")
        plot_type = instruction.get("plot_type", "").lower()
        features = instruction.get("features", [])
        
        plt.figure(figsize=(10, 6))
        
        # Ensure we only plot features that exist
        valid_features = [f for f in features if f in df.columns]
        
        try:
            if cat == "univariate" and len(valid_features) >= 1:
                f1 = valid_features[0]
                if plot_type == "histogram" or pd.api.types.is_numeric_dtype(df[f1]):
                    sns.histplot(data=df, x=f1, kde=True, color="skyblue")
                else:
                    sns.countplot(data=df, x=f1, order=df[f1].value_counts().index)
                    plt.xticks(rotation=45)
                plt.title(f"{f1} ({plot_type.capitalize()})", fontsize=14)
                
            elif cat == "bivariate" and len(valid_features) >= 2:
                f1, f2 = valid_features[0], valid_features[1]
                if plot_type == "scatterplot":
                    sns.scatterplot(data=df, x=f1, y=f2, alpha=0.7)
                elif plot_type == "boxplot":
                    sns.boxplot(data=df, x=f1, y=f2)
                    plt.xticks(rotation=45)
                elif plot_type == "barplot":
                    sns.barplot(data=df, x=f1, y=f2)
                    plt.xticks(rotation=45)
                else:
                    sns.scatterplot(data=df, x=f1, y=f2) # fallback
                plt.title(f"{f1} vs {f2} ({plot_type.capitalize()})", fontsize=14)
                
            elif cat == "multivariate" and len(valid_features) >= 2:
                num_df = df[valid_features].select_dtypes(include='number')
                if not num_df.empty and num_df.shape[1] > 1:
                    sns.heatmap(num_df.corr(), annot=True, cmap="mako", fmt=".2f", linewidths=0.5)
                    plt.title("Correlation Heatmap", fontsize=14)
                else:
                    plt.text(0.5, 0.5, "Not enough numeric features for heatmap", ha='center')
        except Exception as e:
            plt.text(0.5, 0.5, f"Error: {e}", ha='center')
            
        plt.tight_layout()
        workspace_dir = state.get("workspace_dir", ".")
        filename = os.path.join(workspace_dir, f"plot_{idx}_{cat}_{plot_type}.png")
        plt.savefig(filename, dpi=300)
        print(f"-> Saved: {filename}")
        plt.close()

    return {}
