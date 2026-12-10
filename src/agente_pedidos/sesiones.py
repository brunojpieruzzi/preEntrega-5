"""Generación automática de `thread_id` y registro de a qué usuario pertenece cada uno.

El `thread_id` lo genera SIEMPRE el servidor (aleatorio, no adivinable) y se guarda
junto a su dueño. Así un usuario no puede leer la memoria de otro inventando o
probando identificadores. El registro vive en SQLite para sobrevivir reinicios.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import aiosqlite


def nuevo_thread_id() -> str:
    return f"s-{uuid4().hex}"


@dataclass(frozen=True, slots=True)
class Sesion:
    thread_id: str
    usuario: str
    creada: str  # ISO 8601 (UTC)


class RegistroSesiones:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    @asynccontextmanager
    async def _conexion(self) -> AsyncIterator[aiosqlite.Connection]:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "CREATE TABLE IF NOT EXISTS sesiones "
                "(thread_id TEXT PRIMARY KEY, usuario TEXT NOT NULL, creada TEXT NOT NULL)"
            )
            yield db
            await db.commit()

    async def crear(self, usuario: str) -> Sesion:
        sesion = Sesion(nuevo_thread_id(), usuario, datetime.now(UTC).isoformat())
        async with self._conexion() as db:
            await db.execute(
                "INSERT INTO sesiones VALUES (?, ?, ?)",
                (sesion.thread_id, sesion.usuario, sesion.creada),
            )
        return sesion

    async def listar(self, usuario: str) -> list[Sesion]:
        async with self._conexion() as db:
            filas = await db.execute_fetchall(
                "SELECT thread_id, usuario, creada FROM sesiones "
                "WHERE usuario = ? ORDER BY creada",
                (usuario,),
            )
        return [Sesion(*fila) for fila in filas]

    async def pertenece(self, thread_id: str, usuario: str) -> bool:
        async with self._conexion() as db:
            filas = await db.execute_fetchall(
                "SELECT 1 FROM sesiones WHERE thread_id = ? AND usuario = ?",
                (thread_id, usuario),
            )
        return bool(list(filas))
