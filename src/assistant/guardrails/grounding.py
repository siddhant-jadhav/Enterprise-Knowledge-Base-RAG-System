"""Grounded citation generation and anti-hallucination guardrails."""

import json
import re

from openai import OpenAI
from pydantic import BaseModel

from src.assistant.config import Settings, get_settings
from src.assistant.retrieval.vector_search import RetrievedChunk

_INSUFFICIENT_CONTEXT_ANSWER = (
    "I do not have enough information in the provided documents to answer that question."
)

_SYSTEM_PROMPT = """You are a strict, factual enterprise knowledge-base assistant.
Follow these rules without exception:
1. Answer ONLY using the provided context blocks. Never use outside knowledge, assumptions, or unstated facts.
2. Attach inline citations in the exact `[doc_id:chunk_id]` format immediately after every factual claim.
3. If the provided context does not contain enough information to answer the question, set `has_sufficient_context` to `false`, state clearly that the provided documents do not contain the answer, and set `citations` to `[]`.
4. Return ONLY valid JSON matching this schema:
{
  "answer": "string",
  "citations": ["doc_id:chunk_id"],
  "has_sufficient_context": true
}"""


class GroundedAnswer(BaseModel):
    """Structured LLM answer constrained to grounded PDF citations."""

    answer: str
    citations: list[str]
    has_sufficient_context: bool


def _format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into clearly labeled citation blocks."""
    blocks = [
        f"[Citation ID: {chunk.doc_id}:{chunk.chunk_id}] "
        f"(Page {chunk.page_number}): {chunk.text}"
        for chunk in chunks
    ]
    return "\n\n".join(blocks)


def _parse_grounded_response(raw_content: str) -> GroundedAnswer:
    """Parse JSON into GroundedAnswer, stripping markdown code fences if present."""
    text = raw_content.strip()
    try:
        return GroundedAnswer.model_validate_json(text)
    except Exception:
        pass

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        return GroundedAnswer.model_validate_json(fence_match.group(1))

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        data = json.loads(candidate)
        return GroundedAnswer.model_validate(data)

    raise ValueError(f"Model response was not valid GroundedAnswer JSON: {raw_content!r}")


class GroundedGenerator:
    """Generates citation-grounded answers using an OpenAI-compatible LLM client."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: OpenAI | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if client is not None:
            self.client = client
        else:
            if self.settings.LLM_API_KEY in ("", "your_groq_api_key_here"):
                raise ValueError("LLM_API_KEY is not set. Configure a valid key in .env.")
            self.client = OpenAI(
                api_key=self.settings.LLM_API_KEY,
                base_url=self.settings.LLM_BASE_URL,
            )

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GroundedAnswer:
        """Generate a grounded answer from retrieved chunks or refuse if chunks are empty."""
        if not chunks:
            return GroundedAnswer(
                answer=_INSUFFICIENT_CONTEXT_ANSWER,
                citations=[],
                has_sufficient_context=False,
            )

        context = _format_context(chunks)
        response = self.client.chat.completions.create(
            model=self.settings.LLM_MODEL,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {query}",
                },
            ],
        )

        raw_content = response.choices[0].message.content or ""
        return _parse_grounded_response(raw_content)
