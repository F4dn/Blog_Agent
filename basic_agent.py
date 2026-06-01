from __future__ import annotations

import operator
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.constants import Send
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from dotenv import load_dotenv
from pydantic.mypy import BASEMODEL_FULLNAME

load_dotenv()


class Task(BaseModel):
    id: str
    title: str
    goal: str = Field(
        ...,
        description="One sentence describing what the reader should understand after this section.",
    )
    bullets: list[str] = Field(
        ...,
        min_length=3,
        max_length=6,
        description="3-6 concrete, non-overlapping subpoints to cover in this section.",
    )
    target_words: int = Field(
        ...,
        ge=80,
        le=400,
        description="Target word count for this section.",
    )
    tags: list[str] = Field(default_factory=list)
    require_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False


class Plan(BaseModel):
    blog_title: str
    audience: str = Field(..., description="Who this blog is for.")
    tone: str = Field(..., description="Writing tone.")
    blog_kind: Literal[
        "explainer",
        "tutorial",
        "news_roundup",
        "comparison",
        "system_design",
    ] = "explainer"
    constraints: list[str] = Field(default_factory=list)
    tasks: list[Task]


class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None
    snippet: Optional[str] = None
    source: Optional[str] = None


class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    reason: str
    queries: list[str] = Field(default_factory=list)
    max_results_per_query: int = Field(5)


class EvidencePack(BaseModel):
    evidence: list[EvidenceItem] = Field(default_factory=list)


class ImageSpec(BaseModel):
    placeholder: str = Field(..., description="e.g. [[IMAGE_1]]")
    filename: str = Field(..., description="Save under images/, e.g. qkv_flow.png")
    alt: str
    caption: str
    prompt: str = Field(..., description="Prompt to send to the image model.")
    size: Literal["1024x1024", "1024x1536", "1536x1024"] = "1024x1024"
    quality: Literal["low", "medium", "high"] = "medium"


class GlobalImagePlan(BaseModel):
    md_with_placeholders: str
    images: List[ImageSpec] = Field(default_factory=list)


class WorkerState(TypedDict):
    task: Task
    topic: str
    mode: str
    plan: Plan
    evidence: list[EvidenceItem]


class BlogState(TypedDict, total=False):
    topic: str
    mode: str
    needs_research: bool
    queries: list[str]
    evidence: list[EvidenceItem]
    plan: Optional[Plan]
    sections: Annotated[list[tuple[str, str]], operator.add]
    final: str


llm = ChatOpenAI(model="gpt-5.5", base_url="https://api.freemodel.dev/v1")


ROUTER_SYSTEM = """You are a routing model for a technical blog planner.

Decide whether web research is needed before planning.

Modes:
- closed_book: evergreen topics where correctness does not depend on recent facts.
- hybrid: mostly evergreen but needs up-to-date tools, examples, or versions.
- open_book: highly time-sensitive topics like "latest", pricing, rankings, policy, or weekly news.

If research is needed:
- Output 3-8 specific, high-signal queries.
- Reflect time constraints directly in the queries.
"""


RESEARCH_SYSTEM = """You are a research synthesizer for technical writing.
Convert raw web search results into a deduplicated list of EvidenceItem objects.

Rules:
- Only include items with a non-empty URL.
- Prefer relevant and authoritative sources.
- If a published date is unclear, set published_at to null.
- Keep snippets brief.
- Deduplicate by URL.
"""


ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
Produce a highly actionable outline for a technical blog post.

Requirements:
- 5-9 tasks.
- Each task must include a goal, 3-6 bullets, and a realistic target_words value.
- Use requires_citations/requires_code only when warranted.

Grounding:
- closed_book: evergreen, minimal dependence on evidence.
- hybrid: use evidence for freshness-sensitive claims.
- open_book: focus on current events and do not invent unsupported facts.

Output must match the Plan schema exactly.
"""


WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write one section of a technical blog post in Markdown.

Constraints:
- Cover all bullets in order.
- Stay close to the target word count.
- Output only the section Markdown starting with "## <Section Title>".

Grounding:
- If requires_citations is true, cite supporting URLs from the provided evidence.
- If mode is open_book, do not introduce outside-world claims without evidence.
- If requires_code is true, include one minimal, correct code snippet.

Style:
- Be precise, practical, and concise.
"""
import json
from langchain_core.output_parsers import StrOutputParser


def _invoke_structured(llm, schema: type, messages: list) -> Any:
    """Invoke LLM and manually parse JSON into a Pydantic model."""
    # Append a clear JSON instruction to the last human message
    messages = list(messages)
    messages.append(
        SystemMessage(
            content=(
                f"Respond ONLY with a valid JSON object matching this schema. "
                f"No markdown, no explanation, no preamble.\n"
                f"Schema: {schema.model_json_schema()}"
            )
        )
    )
    raw = llm.invoke(messages)
    text = raw.content.strip()

    # Strip accidental markdown fences if present
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    text = text.strip()

    return schema.model_validate_json(text)


def route_node(state: BlogState) -> BlogState:
    decision = _invoke_structured(
        llm,
        RouterDecision,
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {state['topic']}"),
        ],
    )
    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
    }


def route_next(state: BlogState) -> str:
    return "research" if state.get("needs_research") else "orchestrator"


def _tavily_search(query: str, max_results: int = 5) -> list[dict]:
    tool = TavilySearchResults(max_results=max_results)
    results = tool.invoke({"query": query})
    normalized: list[dict] = []

    for item in results or []:
        normalized.append(
            {
                "title": item.get("title") or "",
                "url": item.get("url") or "",
                "published_at": item.get("published_at") or item.get("published_date"),
                "snippet": item.get("content") or item.get("snippet") or "",
                "source": item.get("source"),
            }
        )

    return normalized


def research_node(state: BlogState) -> BlogState:
    queries = state.get("queries", [])
    raw_results: list[dict] = []

    for query in queries:
        raw_results.extend(_tavily_search(query, max_results=6))

    if not raw_results:
        return {"evidence": []}

    pack = _invoke_structured(
        llm,
        EvidencePack,
        [
            SystemMessage(content=RESEARCH_SYSTEM),
            HumanMessage(content=f"Raw search results: {raw_results}"),
        ],
    )

    dedup: dict[str, EvidenceItem] = {}
    for item in pack.evidence:
        if item.url:
            dedup[item.url] = item

    return {"evidence": list(dedup.values())}


def orchestrator_node(state: BlogState) -> BlogState:
    evidence = state.get("evidence", [])
    mode = state.get("mode", "closed_book")

    plan = _invoke_structured(
        llm,
        Plan,
        [
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"Mode: {mode}\n"
                    f"Evidence (only use for freshness-sensitive claims):\n"
                    f"{[item.model_dump() for item in evidence][:16]}"
                )
            ),
        ],
    )

    return {"plan": plan}


def fanout(state: BlogState) -> list[Send]:
    plan = state["plan"]
    evidence = state.get("evidence", [])
    return [
        Send(
            "worker",
            {
                "task": task,
                "topic": state["topic"],
                "mode": state.get("mode", "closed_book"),
                "plan": plan,
                "evidence": evidence,
            },
        )
        for task in plan.tasks
    ]


def worker(payload: WorkerState) -> BlogState:
    task = payload["task"]
    topic = payload["topic"]
    plan = payload["plan"]
    evidence = payload.get("evidence", [])
    mode = payload.get("mode", "closed_book")

    bullets_text = "\n".join(f"- {bullet}" for bullet in task.bullets)
    evidence_text = "\n".join(
        f"- {item.title} | {item.url} | {item.published_at or 'date:unknown'}"
        for item in evidence[:20]
    )

    response = llm.invoke(
        [
            SystemMessage(content=WORKER_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog: {plan.blog_title}\n"
                    f"Audience: {plan.audience}\n"
                    f"Tone: {plan.tone}\n"
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Constraints: {plan.constraints}\n"
                    f"Topic: {topic}\n"
                    f"Mode: {mode}\n\n"
                    f"Section title: {task.title}\n"
                    f"Goal: {task.goal}\n"
                    f"Target words: {task.target_words}\n"
                    f"Tags: {task.tags}\n"
                    f"Requires research: {task.require_research}\n"
                    f"Requires citations: {task.requires_citations}\n"
                    f"Requires code: {task.requires_code}\n"
                    f"Bullets:\n{bullets_text}\n\n"
                    f"Evidence URLs:\n{evidence_text}"
                )
            ),
        ]
    )
    section_md = response.content.strip()
    return {"sections": [(task.id, section_md)]}


def _slugify(value: str) -> str:
    slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in value.strip())
    while "--" in slug:
        slug = slug.replace("--", "-")
    slug = slug.strip("-")
    return slug or "blog-post"


def reducer_node(state: BlogState) -> BlogState:
    plan = state["plan"]
    ordered_sections = [
        content for _, content in sorted(state["sections"], key=lambda item: item[0])
    ]
    body = "\n\n".join(ordered_sections).strip()
    final_md = f"# {plan.blog_title}\n\n{body}\n"

    output_path = Path(f"{_slugify(plan.blog_title)}.md")
    output_path.write_text(final_md, encoding="utf-8")
    return {"final": final_md}


graph = StateGraph(BlogState)
graph.add_node("router", route_node)
graph.add_node("research", research_node)
graph.add_node("orchestrator", orchestrator_node)
graph.add_node("worker", worker)
graph.add_node("reducer", reducer_node)

graph.add_edge(START, "router")
graph.add_conditional_edges(
    "router", route_next, {"research": "research", "orchestrator": "orchestrator"}
)
graph.add_edge("research", "orchestrator")
graph.add_conditional_edges("orchestrator", fanout, ["worker"])
graph.add_edge("worker", "reducer")
graph.add_edge("reducer", END)

app = graph.compile()


def run_blog_agent(topic: str) -> str:

    inputs: Dict[str, Any] = {
        "topic": topic.strip(),
        "mode": "",
        "needs_research": False,
        "queries": [],
        "evidence": [],
        "plan": None,
        "sections": [],
        "final": "",
    }

    result = app.invoke(inputs)
    return result["final"]
