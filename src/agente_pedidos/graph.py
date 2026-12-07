"""Definición del grafo ReAct (Fase 2) y del checkpointer (Fase 3).

    START ──► agente ──(tools_condition)──► herramientas
                ▲   └──────────► END            │
                └───────────────────────────────┘

El nodo `agente` llama al LLM con las herramientas vinculadas (`bind_tools`).
`tools_condition` decide la arista: si el último AIMessage trae tool_calls va a
`herramientas` (ToolNode); si no, termina. Tras ejecutar herramientas se vuelve
siempre al `agente`, que observa el resultado y decide si necesita otra
herramienta, reintentar con otra estrategia, pedir aclaración o responder.
No hay rutas manuales if/else: el LLM decide.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, trim_messages
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agente_pedidos.state import AgentState
from agente_pedidos.tools import TOOLS

SYSTEM_PROMPT = """Sos un asistente de atención al cliente de una tienda de tecnología.
Respondés en español rioplatense, de forma breve y precisa.

Cómo trabajar (ciclo ReAct):
- Pensá qué datos necesitás y usá las herramientas para obtenerlos. Nunca inventes datos.
- Podés encadenar varias herramientas: por ejemplo, buscar_pedidos para obtener los IDs
  y luego detalle_pedido para ver los productos de uno de ellos.
- Si una herramienta devuelve "error", leé la "sugerencia" y hacé un segundo intento con
  otra estrategia (por ejemplo, buscar_cliente por nombre). Si aun así no alcanza, o si
  hay varias coincidencias posibles, pedile al usuario una aclaración concreta.
- Usá el historial de la conversación: si el usuario dice "el último" o "ese cliente",
  resolvelo con lo que ya se habló. Si no hay contexto suficiente, preguntá.
- Los montos son en pesos argentinos: formatealos como $14.500.
"""


def build_graph(
    llm: BaseChatModel,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    tools: Sequence[BaseTool] = TOOLS,
    max_context_tokens: int = 4000,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Construye y compila el StateGraph del agente."""
    llm_con_herramientas = llm.bind_tools(list(tools))

    async def agente(state: AgentState) -> dict[str, Any]:
        # Evita el "estado sucio": el checkpoint guarda TODO el historial, pero al
        # LLM solo le mandamos la ventana más reciente, empezando en un mensaje
        # humano para no cortar un par tool_call / tool_result.
        historial: list[BaseMessage] = trim_messages(
            state["messages"],
            max_tokens=max_context_tokens,
            token_counter="approximate",
            strategy="last",
            start_on="human",
        )
        respuesta = await llm_con_herramientas.ainvoke(
            [SystemMessage(SYSTEM_PROMPT), *historial]
        )
        tool_calls = respuesta.tool_calls if isinstance(respuesta, AIMessage) else []
        return {"messages": [respuesta], "llamadas_herramientas": len(tool_calls)}

    builder = StateGraph(AgentState)
    builder.add_node("agente", agente)
    # handle_tool_errors=True: excepciones inesperadas o argumentos inválidos
    # vuelven al LLM como ToolMessage de error, para que pueda corregirse.
    builder.add_node("herramientas", ToolNode(tools, handle_tool_errors=True))
    builder.add_edge(START, "agente")
    builder.add_conditional_edges(
        "agente", tools_condition, {"tools": "herramientas", END: END}
    )
    builder.add_edge("herramientas", "agente")
    return builder.compile(checkpointer=checkpointer)


@asynccontextmanager
async def sqlite_checkpointer(db_path: str) -> AsyncIterator[AsyncSqliteSaver]:
    """Checkpointer SQLite asíncrono (variante async de SqliteSaver).

    Cada paso del grafo se persiste en el archivo bajo el `thread_id` de la
    invocación, así la memoria sobrevive entre ejecuciones del programa.
    """
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(db_path) as saver:
        yield saver
