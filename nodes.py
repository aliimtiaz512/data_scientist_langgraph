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
    plan: List[PlotInstruction] = Field(default_factory=list, description="List of highly confident plots. Return an EMPTY LIST [] if you are confused or need clarification.")
    needs_clarification: bool = Field(description="Set to true if you are confused, do not know the target variable, or need human input.")
    clarification_message: str = Field(description="If confused, ask the user a specific question here (e.g. 'What is the target variable?'). Else empty.")
    clarification_options: List[str] = Field(default_factory=list, description="If confused, provide multiple-choice options for the user. Else empty.")

class FeatureInstruction(BaseModel):
    action: Literal["impute_mean", "impute_median", "impute_mode", "drop_column", "encode_label"] = Field(description="The engineering action to perform.")
    features: List[str] = Field(description="List of column names mapped to this action.")
    reasoning: str = Field(description="Reasoning for this cleaning step.")

class FeatureEngineeringPlan(BaseModel):
    plan: List[FeatureInstruction] = Field(default_factory=list, description="List of highly confident cleaning steps. Return an EMPTY LIST [] if you are confused.")
    needs_clarification: bool = Field(description="Set to true if you are confused on how exactly to handle a column's missing values or encoding.")
    clarification_message: str = Field(description="If confused, ask the user a specific question. Else empty.")
    clarification_options: List[str] = Field(default_factory=list, description="If confused, provide multiple-choice options. Else empty.")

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

def feature_planner(state: EDAState):
    """Outputs a structured JSON plan for feature engineering based on dataset_profile."""
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    structured_llm = llm.with_structured_output(FeatureEngineeringPlan)
    
    if not state.get("messages"):
        prompt = (
            "You are an elite AI Data Engineer. Your primary goal is to drastically REDUCE the dataset size by keeping ONLY the most critical, high-impact features for visualization.\n\n"
            "CRITICAL RULES:\n"
            "1. AGGRESSIVELY DROP COLUMNS: You must drop any column that is not highly valuable for core business plotting. "
            "Drop ALL unique IDs, URLs, names, highly varied text, complex timestamps, redundant features, and features with zero variance. "
            "When in doubt about a feature's usefulness for a simple chart, DROP IT.\n"
            "2. IMPUTATION: For the vital numerical columns you keep, if they have missing values, propose a basic imputation method (mean/median/mode).\n"
            "3. ENCODING: If you keep a categorical column (e.g., 'Gender', 'Status'), propose 'encode_label' to convert it to integers. DO NOT keep or encode text columns that have too many unique string categories.\n"
            "4. DO NOT GUESS if you are completely confused about the dataset's target. Set 'needs_clarification' to true, leave 'plan' empty, and ask the human."
        )
        sys_msg = SystemMessage(content=prompt)
        human_msg = HumanMessage(content=f"Dataset Profile:\n{state.get('dataset_profile')}")
        msgs_to_send = [sys_msg, human_msg]
    else:
        msgs_to_send = state["messages"].copy()
        feedback = state.get("human_feedback", "").strip()
        if feedback:
            msgs_to_send.append(HumanMessage(content=f"USER FEEDBACK (You must incorporate this into feature engineering): {feedback}"))
            
    result_obj = structured_llm.invoke(msgs_to_send)
    plan_dicts = [p.model_dump() for p in result_obj.plan]
    
    plan_json = json.dumps(plan_dicts, indent=2)
    new_messages = msgs_to_send + [AIMessage(content=f"I have built the following feature engineering plan: {plan_json}")]
    
    return {
        "feature_engineering_plan": plan_dicts, 
        "messages": new_messages,
        "human_feedback": "",
        "needs_clarification": getattr(result_obj, "needs_clarification", False),
        "llm_question": getattr(result_obj, "clarification_message", ""),
        "llm_options": getattr(result_obj, "clarification_options", [])
    }

def feature_executor(state: EDAState):
    """Executes the approved FeatureEngineeringPlan precisely and saves data_cleaned.csv"""
    plan = state.get("feature_engineering_plan", [])
    file_path = state.get("file_path", "")
    workspace_dir = state.get("workspace_dir", "")
    
    try:
        df = pd.read_csv(file_path)
        
        for step in plan:
            action = step['action']
            features = step['features']
            
            for f in features:
                if f not in df.columns:
                    continue
                if action == "impute_mean":
                    df[f].fillna(df[f].mean(), inplace=True)
                elif action == "impute_median":
                    df[f].fillna(df[f].median(), inplace=True)
                elif action == "impute_mode":
                    df[f].fillna(df[f].mode()[0], inplace=True)
                elif action == "drop_column":
                    df.drop(columns=[f], inplace=True)
                elif action == "encode_label":
                    # Convert categorical feature to numerical cleanly via Pandas factorize (lightweight Label Encoding)
                    df[f], _ = pd.factorize(df[f])

        cleaned_file_path = os.path.join(workspace_dir, "data_cleaned.csv")
        df.to_csv(cleaned_file_path, index=False)
        
        # We need to return the actually used feature plan so it shows in the UI
        return {
            "cleaned_data_path": cleaned_file_path, 
            "error_message": "", 
            "needs_clarification": False
        }
    except Exception as e:
        return {"error_message": f"Error executing feature engineering: {str(e)}", "needs_clarification": False}


def analysis_planner(state: EDAState):
    """Replaces llm_decider.py - Outputs a structured JSON plan and writes chat history."""
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    structured_llm = llm.with_structured_output(AnalysisPlan)
    
    # Use the cleaned data path if available, otherwise fallback to the raw file path
    data_path_to_analyze = state.get("cleaned_data_path") or state.get("file_path", "")
    
    # Construct exact message history
    if not state.get("messages"):
        prompt = (
            "You are an elite AI Data Scientist. Your job is to plan an initial EDA strategy based on the data profile.\n\n"
            "CRITICAL RULES:\n"
            "1. You MUST generate EXACTLY THREE PLOTS in your plan: ONE 'univariate', ONE 'bivariate', and ONE 'multivariate'.\n"
            "2. If you cannot generate exactly one of each (e.g., missing numeric data for multivariate), you MUST set 'needs_clarification' to true, leave 'plan' empty, and ask the user.\n"
            "3. DO NOT generate multiple plots for the same category. Your 'plan' array must have exactly length 3.\n"
            "4. For 'univariate' and 'bivariate' analysis, pick the most important features. Your ONLY job is to select the BEST column 'features'. You DO NOT need to choose the plot type.\n"
            "5. For 'multivariate' analysis (heatmap), LEAVE THE FEATURES ARRAY EMPTY `[]`. The heatmap will automatically be applied to ALL remaining features in the dataset. DO NOT select features for multivariate.\n"
            "6. When asking for clarification, clearly state the category (e.g. 'For bivariate analysis...') and provide the choices in 'clarification_options'.\n"
            "7. Never guess the target variable if it's not obvious. Ask the user."
        )
        sys_msg = SystemMessage(content=prompt)
        human_msg = HumanMessage(content=f"Dataset Profile:\n{state.get('dataset_profile')}")
        msgs_to_send = [sys_msg, human_msg]
    else:
        # Carry over existing messages
        msgs_to_send = state["messages"].copy()
        feedback = state.get("human_feedback", "").strip()
        if feedback:
            msgs_to_send.append(HumanMessage(content=f"USER FEEDBACK (You must incorporate this): {feedback}. Re-evaluate and answer the confusion or revise your plots based on this feedback."))
            
    # Get structured response
    result_obj = structured_llm.invoke(msgs_to_send)
    plan_dicts = [p.model_dump() for p in result_obj.plan]
    
    seen_categories = set()
    filtered_plan_dicts = []
    for p in plan_dicts:
        if p["category"] not in seen_categories:
            filtered_plan_dicts.append(p)
            seen_categories.add(p["category"])

    # OVERRIDE: LLMs are incredibly stubborn about generating empty arrays for features [].
    # If the LLM failed to include a multivariate plot due to confusion, we will forcefully inject it.
    if "multivariate" not in seen_categories and getattr(result_obj, "needs_clarification", False) == False:
        filtered_plan_dicts.append({
            "category": "multivariate",
            "plot_type": "heatmap",
            "features": [],
            "reasoning": "Automatically visualizing correlations across all numeric features in the dataset."
        })
    
    plan_json = json.dumps(filtered_plan_dicts, indent=2)
    new_messages = msgs_to_send + [AIMessage(content=f"I have built the following plan: {plan_json}")]
    
    return {
        "analysis_plan": filtered_plan_dicts, 
        "messages": new_messages,
        "human_feedback": "", # Flush feedback state
        "needs_clarification": getattr(result_obj, "needs_clarification", False),
        "llm_question": getattr(result_obj, "clarification_message", ""),
        "llm_options": getattr(result_obj, "clarification_options", [])
    }

def human_review(state: EDAState):
    """
    Dummy node that acts purely as our pause anchor for the HITL interruption for Plotting.
    """
    return {}

def human_review_feature(state: EDAState):
    """
    Dummy node for HITL interruption for Feature Engineering.
    """
    return {}

def route_after_feature_planner(state: EDAState):
    """Router: if LLM is confused on features, go to human. Else execute autonomously."""
    if state.get("needs_clarification"):
        return "human"
    return "execute"

def route_feature_feedback(state: EDAState):
    feedback = state.get("human_feedback", "").strip()
    if feedback:
        return "replan"
    return "execute"

def route_after_planner(state: EDAState):
    """Router: if LLM is confused on plots, go to human. Else, execute plots."""
    if state.get("needs_clarification"):
        return "human"
    return "execute"

def route_feedback(state: EDAState):
    """Router: if human gave feedback, go back to replan. Else, execute plots."""
    feedback = state.get("human_feedback", "").strip()
    if feedback:
        return "replan"
    return "execute"

def plot_executor(state: EDAState):
    """Replaces tool2.py - Loops over the JSON arrays dynamically and saves seaborn charts."""
    file_path = state.get("cleaned_data_path") or state.get("file_path", "")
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
                
            elif cat == "multivariate":
                # Heatmap applies to ALL remaining numerical features in the dataframe automatically
                num_df = df.select_dtypes(include='number')
                if not num_df.empty and num_df.shape[1] > 1:
                    sns.heatmap(num_df.corr(), annot=True, cmap="mako", fmt=".2f", linewidths=0.5)
                    plt.title("Correlation Heatmap (All Features)", fontsize=14)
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
