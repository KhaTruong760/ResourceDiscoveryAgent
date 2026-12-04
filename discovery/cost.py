"""LLM cost in USD from token usage, for RunLog.cost_usd.

Search (Tavily credits) and rerank (Cohere trial) calls are counted in RunLog but not priced.
"""

import logging

from discovery import config

log = logging.getLogger(__name__)


def _listed_model(model: str) -> str:
    """The priced alias for a dated id the API reports (claude-haiku-4-5-20251001)."""
    if model in config.LLM_PRICES_PER_MTOK:
        return model
    return next((m for m in config.LLM_PRICES_PER_MTOK if model.startswith(m + "-")), model)


def llm_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_write_tokens: int = 0,
    cache_read_tokens: int = 0,
) -> float:
    """Price one response. `input_tokens` is the uncached part, as the API reports it."""
    model = _listed_model(model)
    price = config.LLM_PRICES_PER_MTOK.get(model)
    if price is None:
        # e.g. a refusal fallback served by a model we haven't listed; overestimate, don't skip
        log.warning("no price for model %s; using the judge model's price", model)
        price = config.LLM_PRICES_PER_MTOK[config.JUDGE_MODEL]
    in_price, out_price = price
    read_ratio = config.CACHE_READ_PRICE_RATIO.get(model, 0.1)
    return (
        input_tokens * in_price
        + cache_write_tokens * in_price * config.CACHE_WRITE_PRICE_RATIO
        + cache_read_tokens * in_price * read_ratio
        + output_tokens * out_price
    ) / 1_000_000
