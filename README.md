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
| Herramientas (`@tool`) | [src/agente_pedidos/tools.py](src/agente_pedidos/tools.py) | `buscar_cliente`, `buscar_pedidos`, `detalle_pedido`, `listar_saldos_pendientes`, asíncronas, con docstrings detallados (cuándo usarlas, qué devuelven, qué hacer ante error). |
| Base simulada | [src/agente_pedidos/db.py](src/agente_pedidos/db.py) | Clientes, pedidos, pagos y saldos pendientes en memoria, con latencia simulada. |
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

Todos los comandos se ejecutan **desde la carpeta del proyecto** y con el entorno virtual activado
(`.venv\Scripts\activate`). Sin activarlo, reemplazá `python` por `.venv\Scripts\python`.

### Charla directa (lo más simple)

```powershell
python main.py
```

Escribís tu consulta, apretás Enter y ves **solo la respuesta**. Para terminar, `salir`.
La conversación se recuerda la próxima vez que entres.

### Qué hace cada comando

| Comando | Para qué sirve | Qué muestra | ¿Usa API key? |
|---|---|---|---|
| `python main.py` | Charlar con el agente | Solo las respuestas | Sí (consume crédito) |
| `python main.py chat --thread nombre` | Charlar viendo cómo razona | Herramientas usadas, resultados y respuesta | Sí (consume crédito) |
| `python main.py demo` | Correr las 7 preguntas fijas y guardar la traza | Traza completa; genera `traces/traza_ejemplo.*` | Sí (consume crédito) |
| `python main.py demo --offline` | Lo mismo con respuestas guionadas | Traza; genera `traces/traza_ejemplo_offline.*` | No |
| `python -m pytest` | Verificar que el código funciona | Resultado de los tests | No |

### Un `thread_id` automático por sesión (prototipo)

En el chat, `--nueva` genera un identificador y muestra cómo retomarlo:

```powershell
python main.py chat --nueva
```

[api.py](api.py) hace lo mismo por HTTP: cada `POST /sesiones` crea un `thread_id` aleatorio y lo
asocia al usuario ([sesiones.py](src/agente_pedidos/sesiones.py), guardado en `data/sesiones.sqlite`).
Un usuario no puede usar la sesión de otro.

```powershell
uvicorn api:app
```

Con el servidor corriendo, abrí http://127.0.0.1:8000/docs para probarlo desde el navegador.

| Método y ruta | Qué hace |
|---|---|
| `POST /sesiones` | Crea una sesión y devuelve su `thread_id` |
| `GET /sesiones` | Lista las sesiones del usuario |
| `POST /sesiones/{thread_id}/mensajes` | Envía `{"mensaje": "..."}` y devuelve la respuesta |

**Limitaciones:** el usuario va en el header `X-Usuario`, que **no es autenticación**; no hay que
exponerlo a internet así. El candado por sesión sirve para un solo proceso, y las sesiones no vencen.

### Memoria de las conversaciones

- Cada conversación tiene un nombre (`thread_id`). Con el mismo nombre el agente recuerda lo anterior;
  con uno nuevo (`--thread otro`) empieza de cero. La charla directa usa siempre `charla`.
- Se guarda en `data/checkpoints.sqlite`.
- **Atención:** `python main.py demo` borra ese archivo antes de empezar, así que se pierden las
  conversaciones guardadas. `demo --offline` usa otro archivo y no las toca.

### Datos que puede consultar

Son datos simulados, definidos en [db.py](src/agente_pedidos/db.py). Montos en pesos.

| Cliente | ID | Pedidos | Total | Pagado | Debe | Cancelado |
|---|---|---|---|---|---|---|
| Laura Gómez | 101 | 5003, 5016, 5021 | $223.000 | $180.000 | $43.000 | — |
| Martín Pérez | 102 | 5001, 5007, 5012 | $14.500 | $12.500 | $2.000 | — |
| Sofía Gómez | 103 | 5009, 5014, 5018 | $125.000 | $65.500 | $47.500 | $12.000 |
| Diego Ruiz | 104 | 5010, 5019 | $175.000 | $105.000 | $70.000 | — |

El total incluye los pedidos cancelados, que no generan deuda.

Preguntas de ejemplo: «¿Cuántos pedidos tuvo el cliente 102?», «¿Y el último?», «¿Quiénes deben
plata?», «¿Hay pagos vencidos?», «¿Cuánto debe Sofía?».

### Problemas frecuentes

| Mensaje o síntoma | Solución |
|---|---|
| `El sistema no puede encontrar la ruta especificada` | No estás en la carpeta del proyecto: entrá con `cd`. |
| `Falta ANTHROPIC_API_KEY` | Completá la clave en `.env`. |
| `No module named 'agente_pedidos'` | Falta `pip install -e .`, o no está activado el entorno virtual. |
| El agente arrastra respuestas viejas | Usá un `--thread` nuevo. |

## Traza de ejecución

La demo recorre 7 turnos en 4 hilos: razonamiento multi-paso (`buscar_pedidos` → `detalle_pedido`),
memoria dentro del mismo `thread_id` («¿y el último?»), reintento tras un error de herramienta,
pedido de aclaración ante datos ambiguos y un hilo nuevo sin contexto.

- [traces/traza_ejemplo_offline.json](traces/traza_ejemplo_offline.json) / [.log](traces/traza_ejemplo_offline.log): generada con `--offline`.
- [traces/traza_ejemplo.json](traces/traza_ejemplo.json) / [.log](traces/traza_ejemplo.log): ejecución real con `claude-sonnet-5-5` (se regenera con `python main.py demo`). Se generó con un conjunto de datos anterior, más chico: los importes y herramientas de hoy pueden diferir.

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
├── main.py                     # CLI: charla directa / chat / demo
├── src/agente_pedidos/         # paquete del agente
├── tests/test_agent.py         # tests con modelo guionado
├── traces/                     # trazas ReAct (.json y .log)
├── pyproject.toml · requirements.txt
└── .env.example                # plantilla de variables (sin claves)
```
