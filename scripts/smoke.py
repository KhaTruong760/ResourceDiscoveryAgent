"""Phase 0.2 smoke test: call each external API once and report OK / FAIL / SKIP.

Usage (from the project root): python -m scripts.smoke
"""

import os
import sys

import anthropic
from dotenv import load_dotenv

from discovery import config

load_dotenv()


def check_tavily() -> str:
    from tavily import TavilyClient

    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    res = client.search("React useEffect", max_results=3)
    return f"{len(res.get('results', []))} results"


def check_anthropic(model: str) -> str:
    client = anthropic.Anthropic()
    resp = client.messages.create(
        model=model,
        max_tokens=256,
        messages=[{"role": "user", "content": "Reply with the single word: ok"}],
    )
    text = next((b.text for b in resp.content if b.type == "text"), "")
    return f"{text.strip()!r} ({resp.usage.input_tokens} in / {resp.usage.output_tokens} out)"


def check_cohere() -> str:
    # Goes through the wrapper so the call is counted and cached: reruns cost no quota.
    import asyncio

    from discovery import rerank

    top = asyncio.run(
        rerank.rerank(
            "React useEffect cleanup",
            ["useEffect cleanup functions explained", "Baking sourdough bread"],
            top_n=1,
        )
    )
    budget = config.COHERE_MONTHLY_CALL_BUDGET
    return f"top index {top[0][0]} ({rerank.calls_this_month()}/{budget} calls this month)"


CHECKS = [
    ("Tavily", "TAVILY_API_KEY", check_tavily),
    (
        f"Anthropic query-gen ({config.QUERY_GEN_MODEL})",
        "ANTHROPIC_API_KEY",
        lambda: check_anthropic(config.QUERY_GEN_MODEL),
    ),
    (
        f"Anthropic judge ({config.JUDGE_MODEL})",
        "ANTHROPIC_API_KEY",
        lambda: check_anthropic(config.JUDGE_MODEL),
    ),
    ("Cohere rerank", "COHERE_API_KEY", check_cohere),
]


def main() -> int:
    failed = 0
    for name, env_var, fn in CHECKS:
        if not os.environ.get(env_var):
            print(f"SKIP  {name}: {env_var} not set")
            continue
        try:
            print(f"OK    {name}: {fn()}")
        except Exception as e:  # noqa: BLE001 - report any failure and keep going
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
