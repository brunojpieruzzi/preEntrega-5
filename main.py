"""Punto de entrada.

    python main.py                   # charla directa (solo las respuestas)
    python main.py demo              # corre el escenario completo y guarda la traza
    python main.py demo --offline    # idem, con modelo guionado (sin API key)
    python main.py chat --thread mi-sesion   # chat interactivo con memoria persistente
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from agente_pedidos.config import Settings, load_settings
from agente_pedidos.demo_script import TURNOS
from agente_pedidos.graph import build_graph, sqlite_checkpointer
from agente_pedidos.llm import create_llm
from agente_pedidos.sesiones import nuevo_thread_id
from agente_pedidos.trace import ahora_iso, formatear_log, run_turn, traza_a_dict

TRACES_DIR = Path("traces")


async def demo(settings: Settings) -> None:
    llm = create_llm(settings)
    db_path = settings.checkpoint_db
    if settings.provider == "offline":
        db_path = str(Path(db_path).with_name("checkpoints_offline.sqlite"))
    # La demo arranca de cero para que la traza sea reproducible.
    for sufijo in ("", "-shm", "-wal"):
        Path(db_path + sufijo).unlink(missing_ok=True)

    turnos: list[dict[str, Any]] = []
    logs: list[str] = []
    async with sqlite_checkpointer(db_path) as checkpointer:
        graph = build_graph(llm, checkpointer, max_context_tokens=settings.max_context_tokens)
        for i, turno in enumerate(TURNOS, start=1):
            traza = await run_turn(
                graph, turno.thread_id, turno.mensaje, settings.recursion_limit, turno.descripcion
            )
            bloque = f"── Turno {i}: {turno.descripcion}\n{formatear_log(traza)}"
            print(bloque, end="\n\n")
            logs.append(bloque)
            turnos.append({"turno": i, **traza_a_dict(traza)})

    # Prueba de persistencia: abrimos una conexión NUEVA al mismo archivo SQLite
    # y leemos el estado del hilo, como si el proceso se hubiera reiniciado.
    async with sqlite_checkpointer(db_path) as checkpointer:
        graph = build_graph(llm, checkpointer)
        estado = await graph.aget_state({"configurable": {"thread_id": "sesion-cliente-102"}})
        persistencia = {
            "thread_id": "sesion-cliente-102",
            "mensajes_recuperados_desde_sqlite": len(estado.values["messages"]),
            "llamadas_herramientas_acumuladas": estado.values["llamadas_herramientas"],
        }

    sufijo = "_offline" if settings.provider == "offline" else ""
    salida = {
        "generado": ahora_iso(),
        "proveedor": settings.provider,
        "modelo": settings.model,
        "recursion_limit": settings.recursion_limit,
        "checkpointer": f"AsyncSqliteSaver ({Path(db_path).as_posix()})",
        "turnos": turnos,
        "verificacion_persistencia": persistencia,
    }
    TRACES_DIR.mkdir(exist_ok=True)
    json_path = TRACES_DIR / f"traza_ejemplo{sufijo}.json"
    log_path = TRACES_DIR / f"traza_ejemplo{sufijo}.log"
    json_path.write_text(json.dumps(salida, ensure_ascii=False, indent=2), encoding="utf-8")
    encabezado = (
        f"Traza ReAct · proveedor={settings.provider} · modelo={settings.model} · "
        f"recursion_limit={settings.recursion_limit} · {salida['generado']}\n\n"
    )
    log_path.write_text(encabezado + "\n\n".join(logs) + "\n", encoding="utf-8")
    print(f"Persistencia verificada: {persistencia}")
    print(f"Traza guardada en {json_path} y {log_path}")


async def chat(settings: Settings, thread_id: str, ver_pasos: bool = True) -> None:
    llm = create_llm(settings)
    async with sqlite_checkpointer(settings.checkpoint_db) as checkpointer:
        graph = build_graph(llm, checkpointer, max_context_tokens=settings.max_context_tokens)
        print("Escribí tu consulta ('salir' para terminar).")
        while True:
            try:
                mensaje = (await asyncio.to_thread(input, "\nVos: ")).strip()
            except EOFError:
                break
            if mensaje.lower() in {"salir", "exit", "quit"}:
                break
            if not mensaje:
                continue
            traza = await run_turn(graph, thread_id, mensaje, settings.recursion_limit)
            if ver_pasos:
                print(formatear_log(traza))
            else:
                print(f"\nAgente: {traza.respuesta or traza.error}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Agente ReAct de pedidos con memoria")
    sub = parser.add_subparsers(dest="modo")
    p_demo = sub.add_parser("demo", help="Corre el escenario y guarda la traza")
    p_demo.add_argument("--offline", action="store_true", help="Modelo guionado, sin API key")
    p_chat = sub.add_parser("chat", help="Chat interactivo")
    p_hilo = p_chat.add_mutually_exclusive_group()
    p_hilo.add_argument("--nueva", action="store_true", help="Genera un thread_id nuevo")
    p_hilo.add_argument("--thread", default="sesion-interactiva", help="thread_id de la sesión")
    args = parser.parse_args()

    settings = load_settings("offline" if getattr(args, "offline", False) else None)
    try:
        if args.modo == "demo":
            asyncio.run(demo(settings))
        elif args.modo == "chat":
            hilo = nuevo_thread_id() if args.nueva else args.thread
            if args.nueva:
                print(f"Para retomarla: python main.py chat --thread {hilo}")
            asyncio.run(chat(settings, hilo))
        else:  # sin argumentos: charla directa, solo respuestas
            asyncio.run(chat(settings, "charla", ver_pasos=False))
    except RuntimeError as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
