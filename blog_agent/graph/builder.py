from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from blog_agent.graph.nodes import (
    decide_images,
    fanout,
    generate_and_place_images,
    merge_content,
    orchestrator_node,
    research_node,
    route_next,
    route_node,
    worker,
)
from blog_agent.schemas import BlogState


def build_reducer_graph():
    reducer = StateGraph(BlogState)
    reducer.add_node("merge_content", merge_content)
    reducer.add_node("decide_images", decide_images)
    reducer.add_node("generate_and_place_images", generate_and_place_images)
    reducer.add_edge(START, "merge_content")
    reducer.add_edge("merge_content", "decide_images")
    reducer.add_edge("decide_images", "generate_and_place_images")
    reducer.add_edge("generate_and_place_images", END)
    return reducer.compile()


def build_blog_graph():
    graph = StateGraph(BlogState)
    graph.add_node("router", route_node)
    graph.add_node("research", research_node)
    graph.add_node("orchestrator", orchestrator_node)
    graph.add_node("worker", worker)
    graph.add_node("reducer", build_reducer_graph())

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        route_next,
        {"research": "research", "orchestrator": "orchestrator"},
    )
    graph.add_edge("research", "orchestrator")
    graph.add_conditional_edges("orchestrator", fanout, ["worker"])
    graph.add_edge("worker", "reducer")
    graph.add_edge("reducer", END)
    return graph.compile()
