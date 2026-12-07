"""Ejecución de un turno del agente con registro de la traza ReAct."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph


@dataclass(slots=True)
class Paso:
    paso: int
    nodo: str
    tipo: str  # razonamiento | accion | observacion | respuesta
    contenido: Any


@dataclass(slots=True)
class TrazaTurno:
    thread_id: str
    usuario: str
    descripcion: str = ""
    pasos: list[Paso] = field(default_factory=list)
    respuesta: str | None = None
    llamadas_herramientas_turno: int = 0
    llamadas_herramientas_acumuladas_hilo: int = 0
    mensajes_en_memoria: int = 0
    error: str | None = None


def _texto(message: BaseMessage) -> str:
    return str(message.text).strip()


def _parse(content: str) -> Any:
    try:
        return json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return content


async def run_turn(
    graph: CompiledStateGraph[Any, Any, Any, Any],
    thread_id: str,
    mensaje: str,
    recursion_limit: int = 10,
    descripcion: str = "",
) -> TrazaTurno:
    """Invoca el grafo para un mensaje y devuelve la traza paso a paso."""
    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": recursion_limit,
    }
    traza = TrazaTurno(thread_id=thread_id, usuario=mensaje, descripcion=descripcion)
    n = 0
    try:
        async for update in graph.astream(
            {"messages": [HumanMessage(mensaje)]}, config, stream_mode="updates"
        ):
            for nodo, delta in update.items():
                for msg in (delta or {}).get("messages", []):
                    n += 1
                    if isinstance(msg, AIMessage) and msg.tool_calls:
                        if pensamiento := _texto(msg):
                            traza.pasos.append(Paso(n, nodo, "razonamiento", pensamiento))
                        for tc in msg.tool_calls:
                            traza.llamadas_herramientas_turno += 1
                            traza.pasos.append(
                                Paso(n, nodo, "accion", {"herramienta": tc["name"], "args": tc["args"]})
                            )
                    elif isinstance(msg, ToolMessage):
                        traza.pasos.append(
                            Paso(n, nodo, "observacion",
                                 {"herramienta": msg.name, "status": msg.status,
                                  "resultado": _parse(_texto(msg))})
                        )
                    elif isinstance(msg, AIMessage):
                        traza.respuesta = _texto(msg)
                        traza.pasos.append(Paso(n, nodo, "respuesta", traza.respuesta))
    except GraphRecursionError:
        traza.error = f"Se alcanzó recursion_limit={recursion_limit} sin respuesta final."

    estado = await graph.aget_state(config)
    traza.mensajes_en_memoria = len(estado.values.get("messages", []))
    traza.llamadas_herramientas_acumuladas_hilo = estado.values.get("llamadas_herramientas", 0)
    return traza


def formatear_log(traza: TrazaTurno) -> str:
    """Representación legible estilo ReAct de un turno."""
    lineas = [f"[thread_id={traza.thread_id}] Usuario: \"{traza.usuario}\""]
    for p in traza.pasos:
        match p.tipo:
            case "razonamiento":
                lineas.append(f"  → El agente razona: {p.contenido}")
            case "accion":
                args = ", ".join(f"{k}={v!r}" for k, v in p.contenido["args"].items())
                lineas.append(f"  → El agente decide usar la herramienta: {p.contenido['herramienta']}({args})")
            case "observacion":
                res = json.dumps(p.contenido["resultado"], ensure_ascii=False)
                lineas.append(f"  → La herramienta devuelve: {res}")
            case "respuesta":
                lineas.append("  → El agente razona: no necesita más herramientas → responde.")
                lineas.append(f"  Respuesta: \"{p.contenido}\"")
    if traza.error:
        lineas.append(f"  ⚠ {traza.error}")
    lineas.append(
        f"  (herramientas en este turno: {traza.llamadas_herramientas_turno} · "
        f"acumuladas en el hilo: {traza.llamadas_herramientas_acumuladas_hilo} · "
        f"mensajes en memoria: {traza.mensajes_en_memoria})"
    )
    return "\n".join(lineas)


def traza_a_dict(traza: TrazaTurno) -> dict[str, Any]:
    return asdict(traza)


def ahora_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")
