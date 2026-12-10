"""Tests de la API de sesiones con modelo guionado (sin API key)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from agente_pedidos.config import Settings
from agente_pedidos.llm import ScriptedChatModel
from api import create_app


def test_cada_sesion_tiene_thread_id_propio_y_aislado(tmp_path: Path) -> None:
    cfg = Settings("offline", "x", str(tmp_path / "c.sqlite"), 10, 4000)
    llm = ScriptedChatModel(responses=[AIMessage("hola"), AIMessage("sigo")])
    ana, beto = {"X-Usuario": "ana"}, {"X-Usuario": "beto"}

    with TestClient(create_app(cfg, llm)) as cliente:
        s1 = cliente.post("/sesiones", headers=ana).json()["thread_id"]
        s2 = cliente.post("/sesiones", headers=ana).json()["thread_id"]
        assert s1 != s2

        ruta = f"/sesiones/{s1}/mensajes"
        assert cliente.post(ruta, headers=ana, json={"mensaje": "hola"}).json()["respuesta"] == "hola"
        # Otro usuario no puede usar la sesión de ana, ni uno puede inventar un thread_id.
        assert cliente.post(ruta, headers=beto, json={"mensaje": "x"}).status_code == 404
        assert cliente.post("/sesiones/inventada/mensajes", headers=ana,
                            json={"mensaje": "x"}).status_code == 404
        assert cliente.get("/sesiones", headers=beto).json() == []
        assert cliente.post("/sesiones").status_code == 422  # falta el usuario

    # Tras "reiniciar" el servidor, la sesión sigue existiendo y siendo de ana.
    with TestClient(create_app(cfg, llm)) as cliente:
        assert [s["thread_id"] for s in cliente.get("/sesiones", headers=ana).json()] == [s1, s2]
        assert cliente.post(ruta, headers=ana, json={"mensaje": "y?"}).status_code == 200
