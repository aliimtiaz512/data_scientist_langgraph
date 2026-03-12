from typing import TypedDict, Annotated, List, Dict, Any
import operator
from langchain_core.messages import BaseMessage

class EDAState(TypedDict):
    # Core Data
    file_path: str
    workspace_dir: str # Isolated folder for the session
    dataset_profile: str  # Summarized metadata (shape, dtypes, missing, head)
    
    # AI Output - Feature Engineering
    feature_engineering_plan: List[Dict[str, Any]]
    cleaned_data_path: str
    
    # AI Output - Analysis
    analysis_plan: List[Dict[str, Any]]  # The JSON array of plots to build
    needs_clarification: bool
    llm_question: str
    llm_options: List[str]
    
    # Conversational HITL
    messages: Annotated[List[BaseMessage], operator.add]
    human_feedback: str # Captured from UI, empty if approved
    error_message: str
