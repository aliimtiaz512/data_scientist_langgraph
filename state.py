from typing import Annotated, TypedDict, Dict, Any, List
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    data_path: str
    profile: Dict[str, Any]
    target_variable: str
    cleaning_plan: Dict[str, Any]
    cleaned_data_path: str
    plot_plan: Dict[str, Any]
    plots: List[str]
    report: str
    messages: Annotated[list[BaseMessage], add_messages]
    current_phase: str
    human_question: str
