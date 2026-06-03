from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.constants import Send

from blog_agent.llm import invoke_structured, llm
from blog_agent.prompts import (
    IMAGE_SYSTEM,
    ORCH_SYSTEM,
    RESEARCH_SYSTEM,
    ROUTER_SYSTEM,
    WORKER_SYSTEM,
)
from blog_agent.schemas import (
    BlogState,
    EvidenceItem,
    EvidencePack,
    GlobalImagePlan,
    ImageSpec,
    Plan,
    RouterDecision,
    Task,
)
from blog_agent.services.images import generate_image_bytes, normalize_image_path
from blog_agent.services.research import tavily_search


def iso_to_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def route_node(state: BlogState) -> BlogState:
    decision = invoke_structured(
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


def research_node(state: BlogState) -> BlogState:
    queries = state.get("queries", [])
    max_results = state.get("max_results_per_query", 5)
    raw_results: list[dict] = []

    for query in queries:
        raw_results.extend(tavily_search(query, max_results=max_results))

    if not raw_results:
        return {"evidence": []}

    pack = invoke_structured(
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
            if (published := iso_to_date(item.published_at)) and published >= cutoff
        ]

    return {"evidence": evidence}


def orchestrator_node(state: BlogState) -> BlogState:
    evidence = state.get("evidence", [])
    mode = state.get("mode", "closed_book")

    plan = invoke_structured(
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


def slugify(value: str) -> str:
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


def decide_images(state: BlogState) -> BlogState:
    plan = state["plan"]

    image_plan = invoke_structured(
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


def image_failure_blockquote(spec: ImageSpec, error: str) -> str:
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
        output_path = normalize_image_path(spec.filename, image_dir=image_dir)

        try:
            if not output_path.exists():
                output_path.write_bytes(
                    generate_image_bytes(spec.prompt, size=spec.size)
                )
            replacement = f"![{spec.alt}]({output_path})\n\n*{spec.caption}*"
        except Exception as exc:
            replacement = image_failure_blockquote(spec, str(exc))

        md = md.replace(spec.placeholder, replacement)

    Path(f"{slugify(plan.blog_title)}.md").write_text(md, encoding="utf-8")
    return {"final": md}
