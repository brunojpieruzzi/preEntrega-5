"""Esquema del estado del grafo (Fase 2).

`MessagesState` ya define:
    messages: Annotated[list[AnyMessage], add_messages]
`add_messages` es el reducer que agrega (o reemplaza por id) mensajes en vez de
sobrescribir la lista. Sumamos un contador con el reducer `operator.add`: cada
nodo devuelve un incremento y LangGraph lo acumula en el estado persistido.
"""

from __future__ import annotations

import operator
from typing import Annotated

from langgraph.graph import MessagesState


class AgentState(MessagesState):
    """Estado del agente: historial de mensajes + métricas acumuladas por hilo."""

    llamadas_herramientas: Annotated[int, operator.add]
