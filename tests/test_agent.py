"""Tests del grafo con un modelo guionado (no requieren API key)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from agente_pedidos.graph import build_graph, sqlite_checkpointer
from agente_pedidos.llm import ScriptedChatModel
from agente_pedidos.state import AgentState
from agente_pedidos.tools import (
    buscar_cliente,
    buscar_pedidos,
    detalle_pedido,
    listar_saldos_pendientes,
)
from agente_pedidos.trace import run_turn


def call(nombre: str, args: dict[str, object], cid: str) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": nombre, "args": args, "id": cid, "type": "tool_call"}])


# ---------- herramientas ----------

async def test_buscar_pedidos_cliente_102() -> None:
    data = json.loads(await buscar_pedidos.ainvoke({"cliente_id": 102}))
    assert data["pedidos"] == 3
    assert data["total"] == 14500
    assert data["ultimo_pedido_id"] == 5012


async def test_buscar_pedidos_inexistente_devuelve_error_con_sugerencia() -> None:
    data = json.loads(await buscar_pedidos.ainvoke({"cliente_id": 999}))
    assert "error" in data and "buscar_cliente" in data["sugerencia"]


async def test_buscar_cliente_ignora_acentos_y_detecta_ambiguedad() -> None:
    data = json.loads(await buscar_cliente.ainvoke({"nombre": "martin perez"}))
    assert data["coincidencias"] == [{"cliente_id": 102, "nombre": "Martín Pérez"}]
    data = json.loads(await buscar_cliente.ainvoke({"nombre": "Gomez"}))
    assert data["cantidad"] == 2


async def test_detalle_pedido() -> None:
    data = json.loads(await detalle_pedido.ainvoke({"pedido_id": 5012}))
    assert data["estado"] == "en_camino" and data["total"] == 3500


async def test_saldos_pendientes_cuadran() -> None:
    for cliente_id in (101, 102, 103, 104):
        d = json.loads(await buscar_pedidos.ainvoke({"cliente_id": cliente_id}))
        assert d["pedidos"] >= 2
        assert d["total"] == d["total_pagado"] + d["saldo_pendiente"] + d["total_cancelado"]
    todos = json.loads(await listar_saldos_pendientes.ainvoke({}))
    assert todos["total_adeudado"] == sum(p["saldo_pendiente"] for p in todos["pedidos"])
    assert 5009 not in [p["pedido_id"] for p in todos["pedidos"]]  # cancelado no debe


def test_estado_hereda_de_messages_state() -> None:
    from langgraph.graph import MessagesState

    # TypedDict no admite issubclass: verificamos la herencia por MRO y las claves.
    assert MessagesState in AgentState.__orig_bases__
    assert {"messages", "llamadas_herramientas"} <= set(AgentState.__annotations__) | set(
        MessagesState.__annotations__
    )


# ---------- grafo ----------

async def test_razonamiento_multipaso_y_memoria(tmp_path: Path) -> None:
    llm = ScriptedChatModel(
        responses=[
            call("buscar_pedidos", {"cliente_id": 102}, "a"),
            call("detalle_pedido", {"pedido_id": 5012}, "b"),
            AIMessage("3 pedidos, total $14.500; el último incluye un pad y cables."),
            AIMessage("El último está en camino."),
        ]
    )
    db = str(tmp_path / "ckpt.sqlite")
    async with sqlite_checkpointer(db) as saver:
        graph = build_graph(llm, saver)
        t1 = await run_turn(graph, "hilo-1", "¿Pedidos del cliente 102 y qué tenía el último?")
        assert t1.llamadas_herramientas_turno == 2  # la herramienta se invoca ≥2 veces
        assert t1.respuesta and "14.500" in t1.respuesta

        t2 = await run_turn(graph, "hilo-1", "¿y el último?")
        assert t2.llamadas_herramientas_turno == 0
        assert t2.mensajes_en_memoria == 8  # recuerda el turno anterior

    # Persistencia real: nueva conexión al mismo archivo SQLite.
    async with sqlite_checkpointer(db) as saver:
        graph = build_graph(llm, saver)
        estado = await graph.aget_state({"configurable": {"thread_id": "hilo-1"}})
        assert len(estado.values["messages"]) == 8
        assert estado.values["llamadas_herramientas"] == 2
        otro = await graph.aget_state({"configurable": {"thread_id": "hilo-2"}})
        assert not otro.values  # los hilos están aislados


async def test_error_de_herramienta_vuelve_al_agente_y_reintenta(tmp_path: Path) -> None:
    llm = ScriptedChatModel(
        responses=[
            call("buscar_pedidos", {"cliente_id": 999}, "a"),
            call("buscar_cliente", {"nombre": "Martín Pérez"}, "b"),
            call("buscar_pedidos", {"cliente_id": 102}, "c"),
            AIMessage("Total $14.500."),
        ]
    )
    async with sqlite_checkpointer(str(tmp_path / "c.sqlite")) as saver:
        graph = build_graph(llm, saver)
        traza = await run_turn(graph, "h", "Total de Martín Pérez, cliente 999")
    observaciones = [p.contenido for p in traza.pasos if p.tipo == "observacion"]
    assert "error" in observaciones[0]["resultado"]
    assert observaciones[-1]["resultado"]["total"] == 14500


async def test_argumento_invalido_se_devuelve_como_tool_message_de_error(tmp_path: Path) -> None:
    llm = ScriptedChatModel(
        responses=[call("buscar_pedidos", {"cliente_id": "abc"}, "a"), AIMessage("¿Me confirmás el ID?")]
    )
    async with sqlite_checkpointer(str(tmp_path / "e.sqlite")) as saver:
        graph = build_graph(llm, saver)
        await run_turn(graph, "h", "pedidos del cliente abc")
        estado = await graph.aget_state({"configurable": {"thread_id": "h"}})
    tool_msgs = [m for m in estado.values["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs[0].status == "error"


async def test_recursion_limit_corta_bucles_infinitos(tmp_path: Path) -> None:
    bucle = [call("detalle_pedido", {"pedido_id": 5001}, f"id{i}") for i in range(50)]
    llm = ScriptedChatModel(responses=bucle)
    async with sqlite_checkpointer(str(tmp_path / "r.sqlite")) as saver:
        graph = build_graph(llm, saver)
        traza = await run_turn(graph, "h", "loop", recursion_limit=6)
        assert traza.error and "recursion_limit=6" in traza.error

        with pytest.raises(GraphRecursionError):
            await graph.ainvoke(
                {"messages": [("user", "loop")]},
                {"configurable": {"thread_id": "h2"}, "recursion_limit": 4},
            )
