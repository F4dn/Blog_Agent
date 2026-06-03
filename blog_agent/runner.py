from __future__ import annotations

from datetime import date

from blog_agent.graph.builder import build_blog_graph
from blog_agent.schemas import BlogState


app = build_blog_graph()


def run_blog_agent(topic: str) -> str:
    inputs: BlogState = {
        "topic": topic.strip(),
        "mode": "closed_book",
        "needs_research": False,
        "queries": [],
        "max_results_per_query": 5,
        "evidence": [],
        "sections": [],
        "merged_md": "",
        "md_with_placeholders": "",
        "image_specs": [],
        "as_of": date.today().isoformat(),
        "recency_days": 45,
        "final": "",
    }
    result = app.invoke(inputs)
    return result["final"]
