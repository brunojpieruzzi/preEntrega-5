"""Configuración leída de variables de entorno (nunca se hardcodean API keys)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from dotenv import load_dotenv

Provider = Literal["anthropic", "openai", "offline"]

DEFAULT_MODELS: dict[str, str] = {
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-4o-mini",
    "offline": "modelo-guionado",
}


@dataclass(frozen=True, slots=True)
class Settings:
    provider: Provider
    model: str
    checkpoint_db: str
    recursion_limit: int
    max_context_tokens: int


def load_settings(provider_override: Provider | None = None) -> Settings:
    load_dotenv()
    provider = provider_override or os.getenv("LLM_PROVIDER", "anthropic").lower()
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"LLM_PROVIDER inválido: {provider!r} (usá anthropic u openai)")
    model = os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider]
    if provider == "offline":
        model = DEFAULT_MODELS["offline"]
    return Settings(
        provider=provider,  # type: ignore[arg-type]
        model=model,
        checkpoint_db=os.getenv("CHECKPOINT_DB", "data/checkpoints.sqlite"),
        recursion_limit=int(os.getenv("RECURSION_LIMIT", "10")),
        max_context_tokens=int(os.getenv("MAX_CONTEXT_TOKENS", "4000")),
    )
