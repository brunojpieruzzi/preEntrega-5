"""API mínima: una sesión nueva por usuario, con su propio `thread_id`.

    uvicorn api:app

PROTOTIPO: el usuario se identifica con el header `X-Usuario`, que NO es
autenticación. Antes de exponerlo hay que reemplazarlo por un login real.
Pensado para un solo proceso (el candado por sesión vive en memoria).
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Request
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from agente_pedidos.config import Settings, load_settings
from agente_pedidos.graph import build_graph, sqlite_checkpointer
from agente_pedidos.llm import create_llm
from agente_pedidos.sesiones import RegistroSesiones, Sesion
from agente_pedidos.trace import run_turn

Usuario = Annotated[str, Header(alias="X-Usuario", pattern=r"^[A-Za-z0-9_.-]{1,64}$")]


class Mensaje(BaseModel):
    mensaje: str = Field(min_length=1, max_length=2000)


class Respuesta(BaseModel):
    thread_id: str
    respuesta: str
    herramientas_usadas: int


def create_app(settings: Settings | None = None, llm: BaseChatModel | None = None) -> FastAPI:
    """Fábrica de la app. `settings` y `llm` se pueden inyectar en los tests."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = settings or load_settings()
        async with sqlite_checkpointer(cfg.checkpoint_db) as checkpointer:
            app.state.grafo = build_graph(
                llm or create_llm(cfg), checkpointer, max_context_tokens=cfg.max_context_tokens
            )
            app.state.registro = RegistroSesiones(
                str(Path(cfg.checkpoint_db).with_name("sesiones.sqlite"))
            )
            app.state.recursion_limit = cfg.recursion_limit
            # Dos mensajes simultáneos a la misma sesión se procesan de a uno.
            app.state.candados = defaultdict(asyncio.Lock)
            yield

    app = FastAPI(title="Agente de pedidos", lifespan=lifespan)

    @app.post("/sesiones", status_code=201)
    async def crear_sesion(request: Request, usuario: Usuario) -> Sesion:
        return await request.app.state.registro.crear(usuario)

    @app.get("/sesiones")
    async def listar_sesiones(request: Request, usuario: Usuario) -> list[Sesion]:
        return await request.app.state.registro.listar(usuario)

    @app.post("/sesiones/{thread_id}/mensajes")
    async def enviar(
        thread_id: str, cuerpo: Mensaje, request: Request, usuario: Usuario
    ) -> Respuesta:
        estado = request.app.state
        # 404 también si la sesión es de otro usuario: no revelamos que existe.
        if not await estado.registro.pertenece(thread_id, usuario):
            raise HTTPException(404, "Sesión inexistente")
        try:
            async with estado.candados[thread_id]:
                traza = await run_turn(
                    estado.grafo, thread_id, cuerpo.mensaje, estado.recursion_limit
                )
        except Exception:
            logging.exception("Falló el agente en %s", thread_id)
            raise HTTPException(502, "No se pudo consultar al modelo") from None
        if traza.respuesta is None:
            raise HTTPException(500, traza.error or "El agente no respondió")
        return Respuesta(
            thread_id=thread_id,
            respuesta=traza.respuesta,
            herramientas_usadas=traza.llamadas_herramientas_turno,
        )

    return app


app = create_app()
