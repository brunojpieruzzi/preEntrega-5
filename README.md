# Pre-entrega 5 · Agente de razonamiento cíclico con memoria persistente

Agente ReAct construido con **LangGraph** que responde consultas sobre clientes y pedidos de
una tienda. El LLM decide por sí mismo qué herramienta usar (sin rutas `if/else`), encadena
varias llamadas cuando hace falta, reintenta ante errores y recuerda la conversación por
`thread_id` gracias a un checkpointer **SQLite**.

- Python 3.12 · type hints · `asyncio` de punta a punta (nodos, herramientas y checkpointer).
- LLM configurable: **Anthropic** (por defecto) u **OpenAI**, vinculado con `llm.bind_tools()`.
- API keys solo por variables de entorno (`.env`, ignorado por git).

## Arquitectura

```
START ──► agente ──(tools_condition)──► herramientas (ToolNode)
            ▲   └──────────► END              │
            └─────────────────────────────────┘
```

| Pieza | Archivo | Detalle |
|---|---|---|
| Herramientas (`@tool`) | [src/agente_pedidos/tools.py](src/agente_pedidos/tools.py) | `buscar_cliente`, `buscar_pedidos`, `detalle_pedido`, asíncronas, con docstrings detallados (cuándo usarlas, qué devuelven, qué hacer ante error). |
| Base simulada | [src/agente_pedidos/db.py](src/agente_pedidos/db.py) | Clientes y pedidos en memoria con latencia simulada. |
| Estado | [src/agente_pedidos/state.py](src/agente_pedidos/state.py) | `AgentState(MessagesState)`: `messages` (reducer `add_messages`) + `llamadas_herramientas` (reducer `operator.add`). |
| Grafo | [src/agente_pedidos/graph.py](src/agente_pedidos/graph.py) | `StateGraph`, nodo `agente` (LLM + `bind_tools`), nodo `herramientas` (`ToolNode`), arista condicional `tools_condition`, recorte de contexto con `trim_messages`. |
| Persistencia | [src/agente_pedidos/graph.py](src/agente_pedidos/graph.py) | `AsyncSqliteSaver` (variante asíncrona de `SqliteSaver`, del paquete `langgraph-checkpoint-sqlite`) en `data/checkpoints.sqlite`. |
| Traza | [src/agente_pedidos/trace.py](src/agente_pedidos/trace.py) | Recorre `graph.astream(stream_mode="updates")` y registra razonamiento → acción → observación → respuesta. |
| Escenario | [src/agente_pedidos/demo_script.py](src/agente_pedidos/demo_script.py) | Turnos de la demo (y respuestas guionadas para el modo offline). |

### Cómo cumple cada criterio

- **Autonomía**: no hay ruteo manual; `tools_condition` solo mira si el LLM pidió herramientas.
- **Ciclo de retorno**: los errores de dominio vuelven como JSON con `error` + `sugerencia`; las
  excepciones/argumentos inválidos vuelven como `ToolMessage` de error (`ToolNode(handle_tool_errors=True)`).
  En ambos casos el grafo vuelve al nodo `agente`, que reintenta con otra herramienta o pide aclaración.
- **Resiliencia de estado**: cada paso se guarda en SQLite bajo el `thread_id`; la demo reabre la
  base en una conexión nueva y recupera el hilo completo.
- **Límite de recursión**: toda invocación lleva `recursion_limit` (10 por defecto, `RECURSION_LIMIT`);
  si se alcanza se captura `GraphRecursionError`.
- **Estado sucio**: el checkpoint guarda todo el historial, pero al LLM solo se le envía la ventana más
  reciente (`trim_messages`, `MAX_CONTEXT_TOKENS`), empezando en un mensaje humano para no romper pares
  llamada/resultado de herramienta.

## Cómo levantar el entorno

Requisitos: Python 3.12+.

```powershell
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
copy .env.example .env          # Linux/macOS: cp .env.example .env
```

Editá `.env` y completá `ANTHROPIC_API_KEY` (o poné `LLM_PROVIDER=openai` y `OPENAI_API_KEY`).

> Con [uv](https://docs.astral.sh/uv/): `uv venv --python 3.12` y `uv pip install -r requirements.txt -e .`

## Uso

```powershell
# Escenario completo con el LLM real → genera traces/traza_ejemplo.json y .log
python main.py demo

# Mismo escenario sin API key (modelo guionado; grafo, herramientas y SQLite reales)
python main.py demo --offline

# Chat interactivo; la memoria persiste entre ejecuciones para el mismo thread_id
python main.py chat --thread cliente-102

# Tests (no requieren API key)
python -m pytest
```

## Traza de ejecución

La demo recorre 7 turnos en 4 hilos: razonamiento multi-paso (`buscar_pedidos` → `detalle_pedido`),
memoria dentro del mismo `thread_id` («¿y el último?»), reintento tras un error de herramienta,
pedido de aclaración ante datos ambiguos y un hilo nuevo sin contexto.

- [traces/traza_ejemplo_offline.json](traces/traza_ejemplo_offline.json) / [.log](traces/traza_ejemplo_offline.log): generada con `--offline`.
- [traces/traza_ejemplo.json](traces/traza_ejemplo.json) / [.log](traces/traza_ejemplo.log): ejecución real con `claude-sonnet-5-5` (se regenera con `python main.py demo`).

Extracto (turnos 1 y 2, mismo `thread_id`):

```
[thread_id=sesion-cliente-102] Usuario: "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total? Contame también qué incluía el último."
  → El agente decide usar la herramienta: buscar_pedidos(cliente_id=102)
  → La herramienta devuelve: {"cliente_id": 102, "cliente": "Martín Pérez", "pedidos": 3, "total": 14500, ... "ultimo_pedido_id": 5012}
  → El agente decide usar la herramienta: detalle_pedido(pedido_id=5012)
  → La herramienta devuelve: {"pedido_id": 5012, "estado": "en_camino", "items": [...], "total": 3500}
  → El agente razona: no necesita más herramientas → responde.
  Respuesta: "El cliente 102 (Martín Pérez) tuvo 3 pedidos por un total de $14.500. ..."

[thread_id=sesion-cliente-102] Usuario: "¿Y el último ya llegó?"
  Respuesta: "Todavía no: el pedido #5012 figura en estado «en camino»."
```

## Estructura

```
├── main.py                     # CLI: demo / chat
├── src/agente_pedidos/         # paquete del agente
├── tests/test_agent.py         # tests con modelo guionado
├── traces/                     # trazas ReAct (.json y .log)
├── pyproject.toml · requirements.txt
└── .env.example                # plantilla de variables (sin claves)
```
