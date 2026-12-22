from __future__ import annotations

from contextlib import ExitStack
from urllib.parse import urlparse

from openai import OpenAI
from ragas.llms import llm_factory

from app.common.llm import LLMService


def create_ragas_llm(llm_service: LLMService, *, resources: ExitStack | None = None):
    local_qwen = (
        urlparse(llm_service.base_url).hostname in ("localhost", "127.0.0.1", "::1")
        and llm_service.model.lower().split(":")[0] == "qwen3"
    )
    client = OpenAI(
        base_url=llm_service.base_url,
        api_key=llm_service.api_key,
        timeout=llm_service.request_timeout,
        **({"max_retries": 0} if local_qwen else {}),
    )

    if resources is not None:
        resources.callback(client.close)

    return llm_factory(
        llm_service.model,
        provider="openai",
        client=client,
        temperature=0.0,
        top_p=0.95,
        max_tokens=1536 if local_qwen else 20_000,
        **({"max_retries": 0, "reasoning_effort": "none"} if local_qwen else {}),
    )
