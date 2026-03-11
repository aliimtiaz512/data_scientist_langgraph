from langgraph.graph import StateGraph, START, END
from state import EDAState
from nodes import dataset_profiler, analysis_planner, human_review, route_feedback, plot_executor, route_after_planner
from langgraph.checkpoint.memory import MemorySaver

workflow = StateGraph(EDAState)

# 1. Register the unified nodes
workflow.add_node("DatasetProfiler", dataset_profiler)
workflow.add_node("AnalysisPlanner", analysis_planner)
workflow.add_node("HumanReview", human_review)
workflow.add_node("PlotExecutor", plot_executor)

# 2. Define standard forward edges
workflow.add_edge(START, "DatasetProfiler")
workflow.add_edge("DatasetProfiler", "AnalysisPlanner")

workflow.add_conditional_edges(
    "AnalysisPlanner",
    route_after_planner,
    {
        "human": "HumanReview",
        "execute": "PlotExecutor"
    }
)

# 3. Add Magic Loop (Conditional Edge out of the Human Review Node)
workflow.add_conditional_edges(
    "HumanReview",
    route_feedback,
    {
        "replan": "AnalysisPlanner", # If they typed feedback, route BACK to the AI Planner
        "execute": "PlotExecutor"    # If they hit approve, push forward to Executor
    }
)

workflow.add_edge("PlotExecutor", END)

# 4. Compile with Checkpointer
memory = MemorySaver()
app = workflow.compile(
    checkpointer=memory,
    interrupt_before=["HumanReview"] # Anchor the pause right before HumanReview triggers
)
