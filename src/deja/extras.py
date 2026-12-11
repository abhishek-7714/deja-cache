"""Optional ready-made helpers. Each imports its library only when you call it, so deja itself
never depends on them.

    pip install "deja-cache[claude]"

    from deja.extras import claude_reworder
    Semantic(..., reword=claude_reworder(), embed=my_embed)
"""

from __future__ import annotations

import json
from collections.abc import Callable

REWORD_PROMPT = (
    "You rewrite search questions for a cache. Write different ways a person might ask the SAME "
    "question. Keep every name, number, date, negation (not, never, without) and scope (all, "
    "only, my, last) exactly as it is. Do not answer, broaden, narrow or add anything.")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["rewordings"],
          "properties": {"rewordings": {"type": "array", "items": {"type": "string"}}}}


def claude_reworder(model: str = "claude-haiku-5-5", n: int = 4, client=None,
                    max_tokens: int = 1000) -> Callable[[str], list[str]]:
    """``reword`` function backed by Claude. Uses ``ANTHROPIC_API_KEY`` unless you pass a
    client. Small changes only (synonyms, word order, length): those are safe to reuse."""
    if client is None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError('claude_reworder needs: pip install "deja-cache[claude]"') from exc
        client = anthropic.Anthropic()

    def reword(question: str) -> list[str]:
        response = client.messages.create(
            model=model, max_tokens=max_tokens, system=REWORD_PROMPT,
            output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": f"Question: {question}\n\nWrite {n} careful "
                       "rewordings: small changes only (synonyms, word order, shorter/longer)."}])
        text = next(b.text for b in response.content if b.type == "text")
        return [str(w) for w in json.loads(text)["rewordings"]][:n]

    return reword
