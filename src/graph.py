from langgraph.graph import StateGraph, START, END

from .agents import intake, researcher, summarizer, writer, reviewer
from .state import ResearchState


def route_after_intake(state: ResearchState):
    """Skip the web search when the user turned it off."""
    return "researcher" if state.get("use_web", True) else "summarizer"


def route_after_review(state: ResearchState):
    if state.get("report_ok") or state.get("revisions", 0) >= 2:  # loop cap
        return END
    return "writer"


def build_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("intake", intake)
    graph.add_node("researcher", researcher)
    graph.add_node("summarizer", summarizer)
    graph.add_node("writer", writer)
    graph.add_node("reviewer", reviewer)

    graph.add_edge(START, "intake")
    graph.add_conditional_edges(
        "intake",
        route_after_intake,
        {"researcher": "researcher", "summarizer": "summarizer"},
    )
    graph.add_edge("researcher", "summarizer")
    graph.add_edge("summarizer", "writer")
    graph.add_edge("writer", "reviewer")
    graph.add_conditional_edges(
        "reviewer", route_after_review, {"writer": "writer", END: END}
    )

    return graph.compile()
