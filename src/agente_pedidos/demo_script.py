"""Escenario de la demo y respuestas guionadas para el modo offline.

Con un LLM real (Anthropic/OpenAI) solo se usan los TURNOS: el modelo decide
por sí mismo qué herramientas llamar. Las respuestas guionadas existen para
poder correr la demo y los tests sin API key.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage


@dataclass(frozen=True, slots=True)
class Turno:
    thread_id: str
    descripcion: str
    mensaje: str


TURNOS: tuple[Turno, ...] = (
    Turno(
        "sesion-cliente-102",
        "Multi-paso: buscar_pedidos + detalle_pedido en la misma pregunta",
        "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total? "
        "Contame también qué incluía el último.",
    ),
    Turno(
        "sesion-cliente-102",
        "Memoria (mismo thread_id): 'el último' se resuelve con el contexto previo",
        "¿Y el último ya llegó?",
    ),
    Turno(
        "sesion-cliente-102",
        "Memoria + herramienta: usa el ID del primer pedido recordado",
        "¿Y qué compró en el primero?",
    ),
    Turno(
        "sesion-reintento",
        "Ciclo de retorno: la herramienta devuelve error y el agente reintenta",
        "Necesito el total gastado por Martín Perez, creo que es el cliente 999.",
    ),
    Turno(
        "sesion-ambigua",
        "Información incompleta: varias coincidencias → pide aclaración",
        "¿Cuánto gastó la clienta Gómez?",
    ),
    Turno(
        "sesion-ambigua",
        "Respuesta a la aclaración (mismo thread_id)",
        "Sofía.",
    ),
    Turno(
        "sesion-nueva",
        "Thread nuevo sin contexto: no hay memoria compartida entre hilos",
        "¿Y el último?",
    ),
)


def _call(nombre: str, args: dict[str, Any], call_id: str, texto: str = "") -> AIMessage:
    return AIMessage(
        content=texto,
        tool_calls=[{"name": nombre, "args": args, "id": call_id, "type": "tool_call"}],
    )


def respuestas_guionadas() -> list[AIMessage]:
    """Respuestas del LLM en el mismo orden en que el grafo las pedirá en TURNOS."""
    return [
        # Turno 1
        _call("buscar_pedidos", {"cliente_id": 102}, "call_t1_a",
              "Primero busco el resumen de pedidos del cliente 102."),
        _call("detalle_pedido", {"pedido_id": 5012}, "call_t1_b",
              "Tiene 3 pedidos y el último es el 5012; consulto su detalle."),
        AIMessage(
            "El cliente 102 (Martín Pérez) tuvo 3 pedidos por un total de $14.500. "
            "El último (#5012, del 28/11/2026) incluyó 1 pad de escritorio ($1.500) "
            "y 2 cables USB-C ($1.000 c/u), por $3.500."
        ),
        # Turno 2 (sin herramientas: lo resuelve con la memoria del hilo)
        AIMessage(
            "Todavía no: el pedido #5012 figura en estado «en camino»."
        ),
        # Turno 3
        _call("detalle_pedido", {"pedido_id": 5001}, "call_t3_a",
              "El primer pedido del cliente 102 es el 5001; consulto el detalle."),
        AIMessage(
            "En el primer pedido (#5001, del 14/08/2026) compró 1 teclado mecánico "
            "por $6.000. Ese pedido ya fue entregado."
        ),
        # Turno 4 (error → segundo intento con otra herramienta)
        _call("buscar_pedidos", {"cliente_id": 999}, "call_t4_a",
              "Pruebo con el ID que indicó el usuario."),
        _call("buscar_cliente", {"nombre": "Martín Perez"}, "call_t4_b",
              "El ID 999 no existe; reintento buscando por nombre."),
        _call("buscar_pedidos", {"cliente_id": 102}, "call_t4_c",
              "Encontré a Martín Pérez con ID 102; consulto sus pedidos."),
        AIMessage(
            "El ID 999 no existe, pero encontré a Martín Pérez con el ID 102: "
            "gastó un total de $14.500 en 3 pedidos."
        ),
        # Turno 5 (información incompleta → aclaración)
        _call("buscar_cliente", {"nombre": "Gómez"}, "call_t5_a",
              "Busco clientes con apellido Gómez."),
        AIMessage(
            "Hay dos clientas con apellido Gómez: Laura Gómez (ID 101) y "
            "Sofía Gómez (ID 103). ¿Cuál de las dos querés consultar?"
        ),
        # Turno 6
        _call("buscar_pedidos", {"cliente_id": 103}, "call_t6_a",
              "El usuario eligió a Sofía Gómez (ID 103)."),
        AIMessage(
            "Sofía Gómez (ID 103) tiene 3 pedidos por un total de $125.000. Pagó $65.500, "
            "debe $47.500 y hay $12.000 de un pedido cancelado."
        ),
        # Turno 7 (hilo nuevo sin contexto)
        AIMessage(
            "No tengo contexto previo en esta conversación. ¿De qué cliente querés "
            "consultar el último pedido? Pasame su ID o su nombre."
        ),
    ]
