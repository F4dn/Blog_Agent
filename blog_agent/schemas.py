from __future__ import annotations

import operator
from typing import Annotated, Literal, Optional, TypedDict

from pydantic import BaseModel, Field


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
