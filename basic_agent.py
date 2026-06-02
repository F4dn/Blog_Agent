from __future__ import annotations

import operator
import os
import base64
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import AzureChatOpenAI
from langgraph.constants import Send
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv
except ImportError:  # Optional dependency

    def load_dotenv() -> bool:
        return False


load_dotenv()

try:
    from langchain_community.tools.tavily_search import TavilySearchResults
except ImportError:  # Optional dependency
    TavilySearchResults = None

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # Optional dependency
    genai = None
    genai_types = None


class Task(BaseModel):
    id: int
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
    target_words: int = Field(..., ge=80, le=400, description="Target word count.")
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
    max_results_per_query: int = Field(default=5, ge=1, le=10)


class EvidencePack(BaseModel):
    evidence: list[EvidenceItem] = Field(default_factory=list)


class ImageSpec(BaseModel):
    placeholder: str = Field(..., description="Markdown placeholder, e.g. [[IMAGE_1]].")
    filename: str = Field(..., description="Suggested filename under images/.")
    alt: str
    caption: str
    prompt: str = Field(..., description="Prompt for an image generation model.")
    size: Literal["1024x1024", "1024x1536", "1536x1024"] = "1024x1024"
    quality: Literal["low", "medium", "high"] = "medium"


class GlobalImagePlan(BaseModel):
    md_with_placeholders: str
    images: list[ImageSpec] = Field(default_factory=list)


class BlogState(TypedDict, total=False):
    topic: str
    mode: str
    needs_research: bool
    queries: list[str]
    max_results_per_query: int
    evidence: list[EvidenceItem]
    plan: Plan
    sections: Annotated[list[tuple[int, str]], operator.add]
    merged_md: str
    md_with_placeholders: str
    image_specs: list[dict]
    as_of: str
    recency_days: int
    final: str


llm = AzureChatOpenAI(
    azure_endpoint="https://blogagent.cognitiveservices.azure.com/",
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version="2024-12-01-preview",
    deployment_name="gpt-5.4",
    temperature=0.3,
    max_retries=3,
)


ROUTER_SYSTEM = """You are a routing model for a technical blog planner.

Decide whether web research is needed before planning.

Modes:
- closed_book: evergreen topics where correctness does not depend on recent facts.
- hybrid: mostly evergreen but needs up-to-date tools, examples, or versions.
- open_book: highly time-sensitive topics like "latest", pricing, rankings, policy, or weekly news.

If research is needed:
- Output 3-10 specific, high-signal queries.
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


IMAGE_SYSTEM = """You are an art director for technical blog posts.
Add a small number of useful image placeholders to the finished Markdown and define image specs.

Rules:
- Preserve all existing Markdown content exactly except for inserting image placeholders.
- Add 1-3 images only when they improve comprehension.
- Put each placeholder on its own line between sections or after the paragraph it supports.
- Use placeholders exactly like [[IMAGE_1]], [[IMAGE_2]], and so on.
- Each image spec must include a concrete filename, alt text, caption, and generation prompt.
- Prefer technical diagrams, conceptual flow charts, and architecture visuals over decorative art.
- Do not invent citations, links, or claims.
"""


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


def _iso_to_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def route_node(state: BlogState) -> BlogState:

    decision = _invoke_structured(
        llm,
        RouterDecision,
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {state['topic']}"),
        ],
    )
    if decision.mode == "open_book":
        recency_days = 7
    elif decision.mode == "hybrid":
        recency_days = 45
    else:
        recency_days = 3650

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
        "max_results_per_query": decision.max_results_per_query,
        "recency_days": recency_days,
    }


def route_next(state: BlogState) -> str:
    return "research" if state.get("needs_research") else "orchestrator"


def _tavily_search(query: str, max_results: int) -> list[dict[str, Any]]:
    if TavilySearchResults is None or not os.getenv("TAVILY_API_KEY"):
        return []

    try:
        tool = TavilySearchResults(max_results=max_results)
        results = tool.invoke({"query": query})
    except Exception:
        return []

    normalized: list[dict[str, Any]] = []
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
    max_results = state.get("max_results_per_query", 5)
    raw_results: list[dict[str, Any]] = []

    for query in queries:
        raw_results.extend(_tavily_search(query, max_results=max_results))

    if not raw_results:
        return {"evidence": []}

    pack = _invoke_structured(
        llm,
        EvidencePack,
        [
            SystemMessage(content=RESEARCH_SYSTEM),
            HumanMessage(
                content=(
                    f"As-of date: {state['as_of']}\n"
                    f"Recency days: {state['recency_days']}\n\n"
                    f"Raw results:\n{raw_results}"
                )
            ),
        ],
    )

    dedup: dict[str, EvidenceItem] = {}
    for item in pack.evidence:
        if item.url:
            dedup[item.url] = item

    evidence = list(dedup.values())
    if state.get("mode") == "open_book":
        as_of = date.fromisoformat(state["as_of"])
        cutoff = as_of - timedelta(days=state["recency_days"])
        evidence = [
            item
            for item in evidence
            if (published := _iso_to_date(item.published_at)) and published >= cutoff
        ]

    return {"evidence": evidence}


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
                    f"As-of date: {state['as_of']}\n"
                    f"Evidence:\n{[item.model_dump() for item in evidence][:16]}"
                )
            ),
        ],
    )

    if mode == "open_book":
        plan.blog_kind = "news_roundup"

    return {"plan": plan}


def fanout(state: BlogState) -> list[Send]:
    plan = state["plan"]
    evidence = state.get("evidence", [])
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state.get("mode", "closed_book"),
                "as_of": state["as_of"],
                "recency_days": state["recency_days"],
                "plan": plan.model_dump(),
                "evidence": [item.model_dump() for item in evidence],
            },
        )
        for task in plan.tasks
    ]


def worker(payload: dict) -> BlogState:
    task = Task.model_validate(payload["task"])
    topic = payload["topic"]
    plan = Plan.model_validate(payload["plan"])
    evidence = [
        EvidenceItem.model_validate(item) for item in payload.get("evidence", [])
    ]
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
                    f"Mode: {mode}\n"
                    f"As-of: {payload['as_of']} (recency_days={payload['recency_days']})\n\n"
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
    return {"sections": [(task.id, response.content.strip())]}


def _slugify(value: str) -> str:
    chars: list[str] = []
    last_was_dash = False
    for char in value.strip().lower():
        if char.isalnum():
            chars.append(char)
            last_was_dash = False
        elif not last_was_dash:
            chars.append("-")
            last_was_dash = True
    slug = "".join(chars).strip("-")
    return slug or "blog-post"


def merge_content(state: BlogState) -> BlogState:
    plan = state["plan"]
    ordered_sections = [
        content for _, content in sorted(state["sections"], key=lambda item: item[0])
    ]
    merged_md = (
        f"# {plan.blog_title}\n\n" + "\n\n".join(ordered_sections).strip() + "\n"
    )
    return {"merged_md": merged_md}


# can be use only with big context window api's
def decide_images(state: BlogState) -> BlogState:
    plan = state["plan"]

    image_plan = _invoke_structured(
        llm,
        GlobalImagePlan,
        [
            SystemMessage(content=IMAGE_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog title: {plan.blog_title}\n"
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Topic: {state['topic']}\n\n"
                    f"Markdown:\n{state['merged_md']}"
                )
            ),
        ],
    )
    return {
        "md_with_placeholders": image_plan.md_with_placeholders,
        "image_specs": [image.model_dump() for image in image_plan.images],
    }


def _gemini_image_client() -> Any:
    if genai is None:
        return None

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return None

    return genai.Client(api_key=api_key)


def _extract_image_bytes(response: Any) -> bytes | None:
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            inline_data = getattr(part, "inline_data", None)
            if inline_data is not None and getattr(inline_data, "data", None):
                data = inline_data.data
                return data if isinstance(data, bytes) else base64.b64decode(data)

    parts = getattr(response, "parts", None) or []
    for part in parts:
        inline_data = getattr(part, "inline_data", None)
        if inline_data is not None and getattr(inline_data, "data", None):
            data = inline_data.data
            return data if isinstance(data, bytes) else base64.b64decode(data)

    return None


def _gemini_generate_image_bytes(prompt: str) -> bytes:
    client = _gemini_image_client()
    if client is None or genai_types is None:
        raise RuntimeError(
            "Missing google-genai package or GEMINI_API_KEY/GOOGLE_API_KEY."
        )

    model = os.getenv("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image")
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=genai_types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"]),
    )
    image_bytes = _extract_image_bytes(response)
    if not image_bytes:
        raise RuntimeError("Gemini response did not contain image bytes.")
    return image_bytes


def _image_failure_blockquote(spec: ImageSpec, error: str) -> str:
    return (
        f"> Image unavailable: {spec.alt}\n"
        f"> Caption: {spec.caption}\n"
        f"> Error: {error}"
    )


def generate_and_place_images(state: BlogState) -> BlogState:
    plan = state["plan"]
    md = state.get("md_with_placeholders") or state["merged_md"]
    image_dir = Path("images")
    specs = [ImageSpec.model_validate(spec) for spec in state.get("image_specs", [])]

    if specs:
        image_dir.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        filename = spec.filename
        if Path(filename).suffix == "":
            filename = f"{filename}.png"
        output_path = image_dir / filename

        try:
            if not output_path.exists():
                output_path.write_bytes(_gemini_generate_image_bytes(spec.prompt))
            replacement = f"![{spec.alt}]({output_path})\n\n*{spec.caption}*"
        except Exception as exc:
            replacement = _image_failure_blockquote(spec, str(exc))

        md = md.replace(spec.placeholder, replacement)

    Path(f"{_slugify(plan.blog_title)}.md").write_text(md, encoding="utf-8")
    return {"final": md}


reducer = StateGraph(BlogState)
reducer.add_node("merge_content", merge_content)
reducer.add_node("decide_images", decide_images)
reducer.add_node("generate_and_place_images", generate_and_place_images)
reducer.add_edge(START, "merge_content")
reducer.add_edge("merge_content", "decide_images")
reducer.add_edge("decide_images", "generate_and_place_images")
reducer.add_edge("generate_and_place_images", END)
reducer_subgraph = reducer.compile()


graph = StateGraph(BlogState)
graph.add_node("router", route_node)
graph.add_node("research", research_node)
graph.add_node("orchestrator", orchestrator_node)
graph.add_node("worker", worker)
graph.add_node("reducer", reducer_subgraph)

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

app = graph.compile()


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
