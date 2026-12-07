"""Contrato de herramientas (Fase 1).

El LLM elige qué herramienta usar SOLO a partir del nombre, el docstring y los
tipos de los argumentos, por eso las descripciones son deliberadamente
explícitas: qué hace, cuándo usarla, qué devuelve y qué hacer ante un error.

Los errores de dominio (cliente o pedido inexistente) se devuelven como JSON
con la clave "error" y una "sugerencia", para que el agente pueda reintentar
con otra estrategia o pedir una aclaración al usuario.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import BaseTool, tool

from agente_pedidos import db


def _json(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False)


@tool
async def buscar_cliente(nombre: str) -> str:
    """Busca clientes por nombre y/o apellido (búsqueda parcial, ignora mayúsculas y acentos).

    Usala cuando el usuario identifica al cliente por su NOMBRE en lugar de por su
    ID numérico, o cuando otra herramienta respondió que un cliente_id no existe y
    el usuario mencionó un nombre.

    Args:
        nombre: Nombre, apellido o ambos. Ej.: "Martín Pérez" o "Gómez".

    Returns:
        JSON con "coincidencias" (lista de {"cliente_id", "nombre"}) y "cantidad".
        Si hay MÁS DE UNA coincidencia, NO elijas una al azar: pedile al usuario que
        aclare cuál de los clientes quiere consultar. Si no hay ninguna, devuelve
        "error" y una "sugerencia".
    """
    coincidencias = await db.buscar_clientes_por_nombre(nombre)
    if not coincidencias:
        return _json(
            {
                "error": f"No se encontró ningún cliente que coincida con '{nombre}'.",
                "sugerencia": "Pedile al usuario el ID del cliente o una variante del nombre.",
            }
        )
    return _json(
        {
            "cantidad": len(coincidencias),
            "coincidencias": [{"cliente_id": cid, "nombre": nom} for cid, nom in coincidencias],
        }
    )


@tool
async def buscar_pedidos(cliente_id: int) -> str:
    """Consulta el resumen de pedidos de UN cliente a partir de su ID numérico.

    Usala para responder cuántos pedidos tiene un cliente, cuánto gastó en total,
    o para obtener los IDs de sus pedidos (por ejemplo, el primero o el último).
    NO devuelve los productos: para eso usá luego `detalle_pedido` con el ID.

    Args:
        cliente_id: ID numérico del cliente (ej.: 102).

    Returns:
        JSON con "cliente_id", "cliente" (nombre), "pedidos" (cantidad), "total"
        (suma en pesos de todos los pedidos, incluidos cancelados),
        "pedidos_ids" (ordenados del más antiguo al más reciente),
        "primer_pedido_id" y "ultimo_pedido_id".
        Si el cliente no existe devuelve "error" y una "sugerencia": en ese caso
        probá `buscar_cliente` si el usuario dio un nombre, o pedile que confirme el ID.
    """
    nombre = await db.obtener_cliente(cliente_id)
    if nombre is None:
        return _json(
            {
                "error": f"El cliente con ID {cliente_id} no existe.",
                "sugerencia": "Si el usuario mencionó un nombre, usá buscar_cliente; "
                "si no, pedile que confirme el ID.",
            }
        )
    pedidos = await db.obtener_pedidos_de_cliente(cliente_id)
    ids = [p.id for p in pedidos]
    return _json(
        {
            "cliente_id": cliente_id,
            "cliente": nombre,
            "pedidos": len(pedidos),
            "total": sum(p.total for p in pedidos),
            "pedidos_ids": ids,
            "primer_pedido_id": ids[0] if ids else None,
            "ultimo_pedido_id": ids[-1] if ids else None,
        }
    )


@tool
async def detalle_pedido(pedido_id: int) -> str:
    """Devuelve el detalle completo de UN pedido a partir de su ID numérico.

    Usala cuando el usuario pregunta qué productos incluía un pedido, su fecha,
    su estado de envío (entregado, en_camino, cancelado) o su importe. Si no
    conocés el ID del pedido, primero obtenelo con `buscar_pedidos`.

    Args:
        pedido_id: ID numérico del pedido (ej.: 5012).

    Returns:
        JSON con "pedido_id", "cliente_id", "fecha" (AAAA-MM-DD), "estado",
        "items" (lista de {"producto", "cantidad", "precio_unitario", "subtotal"})
        y "total". Si el pedido no existe devuelve "error" y una "sugerencia".
    """
    pedido = await db.obtener_pedido(pedido_id)
    if pedido is None:
        return _json(
            {
                "error": f"El pedido {pedido_id} no existe.",
                "sugerencia": "Obtené los IDs válidos con buscar_pedidos(cliente_id).",
            }
        )
    return _json(
        {
            "pedido_id": pedido.id,
            "cliente_id": pedido.cliente_id,
            "fecha": pedido.fecha,
            "estado": pedido.estado,
            "items": [
                {
                    "producto": i.producto,
                    "cantidad": i.cantidad,
                    "precio_unitario": i.precio_unitario,
                    "subtotal": i.subtotal,
                }
                for i in pedido.items
            ],
            "total": pedido.total,
        }
    )


TOOLS: list[BaseTool] = [buscar_cliente, buscar_pedidos, detalle_pedido]
