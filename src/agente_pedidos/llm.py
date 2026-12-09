"""Fábrica del LLM (Anthropic u OpenAI) y un modelo guionado para tests/demo offline."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agente_pedidos.config import Settings


def create_llm(settings: Settings) -> BaseChatModel:
    """Crea el chat model del proveedor configurado. Las claves salen del entorno."""
    match settings.provider:
        case "anthropic":
            if not os.getenv("ANTHROPIC_API_KEY"):
                raise RuntimeError("Falta ANTHROPIC_API_KEY (definila en .env).")
            from langchain_anthropic import ChatAnthropic

            # Sin temperature: los modelos Claude actuales rechazan valores no default (400).
            # max_tokens holgado porque el razonamiento (thinking) también consume tokens.
            return ChatAnthropic(model=settings.model, max_tokens=16000)
        case "openai":
            if not os.getenv("OPENAI_API_KEY"):
                raise RuntimeError("Falta OPENAI_API_KEY (definila en .env).")
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(model=settings.model, temperature=0)
        case "offline":
            from agente_pedidos.demo_script import respuestas_guionadas

            return ScriptedChatModel(responses=respuestas_guionadas())
        case _:
            raise ValueError(f"Proveedor no soportado: {settings.provider}")


class ScriptedChatModel(BaseChatModel):
    """Chat model determinístico que devuelve respuestas pre-armadas en orden.

    Sirve para tests y para correr la demo sin API key. No "razona": las
    decisiones de herramientas están guionadas, pero el grafo, el ToolNode, las
    herramientas reales y el checkpointer se ejecutan exactamente igual.
    """

    responses: list[AIMessage]
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.calls >= len(self.responses):
            raise RuntimeError("El modelo guionado se quedó sin respuestas.")
        message = self.responses[self.calls].model_copy(deep=True)
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=message)])
