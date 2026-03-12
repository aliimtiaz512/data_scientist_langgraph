from langgraph.graph import StateGraph, START, END
from state import EDAState
from nodes import (
    dataset_profiler, 
    feature_planner, human_review_feature, route_after_feature_planner, route_feature_feedback, feature_executor, 
    analysis_planner, human_review, route_feedback, plot_executor, route_after_planner
)
from langgraph.checkpoint.memory import MemorySaver

workflow = StateGraph(EDAState)

# 1. Register the unified nodes
workflow.add_node("DatasetProfiler", dataset_profiler)
workflow.add_node("FeaturePlanner", feature_planner)
workflow.add_node("HumanReviewFeature", human_review_feature)
workflow.add_node("FeatureExecutor", feature_executor)

workflow.add_node("AnalysisPlanner", analysis_planner)
workflow.add_node("HumanReview", human_review)
workflow.add_node("PlotExecutor", plot_executor)

# 2. Define standard forward edges
workflow.add_edge(START, "DatasetProfiler")
workflow.add_edge("DatasetProfiler", "FeaturePlanner")

# 3. Add Feature Engineering Conditional Routing
workflow.add_conditional_edges(
    "FeaturePlanner",
    route_after_feature_planner,
    {
        "human": "HumanReviewFeature",
        "execute": "FeatureExecutor"
    }
)

workflow.add_conditional_edges(
    "HumanReviewFeature",
    route_feature_feedback,
    {
        "replan": "FeaturePlanner",    # User typed manual feedback
        "execute": "FeatureExecutor"   # User approved the feature plan
    }
)

# 4. Bridge to Plotting Phase
workflow.add_edge("FeatureExecutor", "AnalysisPlanner")

workflow.add_conditional_edges(
    "AnalysisPlanner",
    route_after_planner,
    {
        "human": "HumanReview",
        "execute": "PlotExecutor"
    }
)

# 5. Add Plotting Conditional Routing (Magic Loop)
workflow.add_conditional_edges(
    "HumanReview",
    route_feedback,
    {
        "replan": "AnalysisPlanner", # If they typed feedback, route BACK to the AI Planner
        "execute": "PlotExecutor"    # If they hit approve, push forward to Executor
    }
)

workflow.add_edge("PlotExecutor", END)

# 6. Compile with Checkpointer
memory = MemorySaver()
app = workflow.compile(
    checkpointer=memory,
    interrupt_before=["HumanReviewFeature", "HumanReview"] # Anchor the pause right before HumanReview triggers
)
