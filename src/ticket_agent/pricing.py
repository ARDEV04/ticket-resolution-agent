"""Token cost accounting. Prices are USD per one million tokens and come from the environment, never from a table
baked into the code, because provider prices change and free tiers cost nothing.

    LLM_PRICE_IN=0.15     # USD per 1M prompt tokens
    LLM_PRICE_OUT=0.60    # USD per 1M completion tokens

Unset means 0.0, which is the right number on a free tier. The token counts are real whenever the provider returns
usage; the rule-based baseline reports an estimate and marks it as such.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .llm import Usage


@dataclass(frozen=True)
class Pricing:
    input_per_million: float = 0.0
    output_per_million: float = 0.0

    @classmethod
    def from_env(cls) -> Pricing:
        return cls(float(os.environ.get("LLM_PRICE_IN", "0") or 0), float(os.environ.get("LLM_PRICE_OUT", "0") or 0))

    def cost(self, usage: Usage) -> float:
        return (usage.prompt_tokens * self.input_per_million + usage.completion_tokens * self.output_per_million) / 1e6
