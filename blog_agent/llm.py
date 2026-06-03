from __future__ import annotations

import os
from typing import Any

from langchain_core.messages import SystemMessage
from langchain_openai import AzureChatOpenAI

try:
    from dotenv import load_dotenv
except ImportError:  # Optional dependency

    def load_dotenv() -> bool:
        return False


load_dotenv()


llm = AzureChatOpenAI(
    azure_endpoint="https://blogagent.cognitiveservices.azure.com/",
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version="2024-12-01-preview",
    deployment_name="gpt-5.4",
    temperature=0.3,
    max_retries=3,
)


def invoke_structured(llm_client: Any, schema: type, messages: list) -> Any:
    """Invoke an LLM and manually parse JSON into a Pydantic model."""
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
    raw = llm_client.invoke(messages)
    text = raw.content.strip()

    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    text = text.strip()

    return schema.model_validate_json(text)
