"""Base de datos simulada de clientes y pedidos.

Simula un backend asíncrono (con latencia) para que las herramientas se
comporten como una consulta real a base de datos.
"""

from __future__ import annotations

import asyncio
import unicodedata
from dataclasses import dataclass, field
from datetime import date

LATENCIA_SIMULADA_S: float = 0.05


@dataclass(frozen=True, slots=True)
class Item:
    producto: str
    cantidad: int
    precio_unitario: int

    @property
    def subtotal(self) -> int:
        return self.cantidad * self.precio_unitario


@dataclass(frozen=True, slots=True)
class Pedido:
    id: int
    cliente_id: int
    fecha: str  # ISO 8601
    estado: str  # entregado | en_camino | en_preparacion | cancelado
    items: tuple[Item, ...] = field(default_factory=tuple)
    pagado: int = 0
    medio_pago: str = "transferencia"
    vencimiento: str | None = None  # fecha límite para pagar el saldo (ISO 8601)

    @property
    def total(self) -> int:
        return sum(item.subtotal for item in self.items)

    @property
    def saldo_pendiente(self) -> int:
        """Lo que falta pagar. Un pedido cancelado no genera deuda."""
        return 0 if self.estado == "cancelado" else self.total - self.pagado

    @property
    def vencido(self) -> bool:
        if self.saldo_pendiente <= 0 or self.vencimiento is None:
            return False
        return date.fromisoformat(self.vencimiento) < date.today()


CLIENTES: dict[int, str] = {
    101: "Laura Gómez",
    102: "Martín Pérez",
    103: "Sofía Gómez",
    104: "Diego Ruiz",
}

PEDIDOS: tuple[Pedido, ...] = (
    # Martín Pérez (102)
    Pedido(5001, 102, "2026-08-14", "entregado", (Item("Teclado mecánico", 1, 6000),),
           pagado=6000, medio_pago="tarjeta_debito"),
    Pedido(5007, 102, "2026-10-02", "entregado", (Item("Mouse inalámbrico", 2, 2500),),
           pagado=5000, medio_pago="efectivo"),
    Pedido(5012, 102, "2026-11-28", "en_camino",
           (Item("Pad de escritorio", 1, 1500), Item("Cable USB-C", 2, 1000)),
           pagado=1500, medio_pago="tarjeta_credito", vencimiento="2026-12-28"),
    # Laura Gómez (101)
    Pedido(5003, 101, "2026-09-10", "entregado", (Item("Monitor 27''", 1, 85000),),
           pagado=60000, medio_pago="tarjeta_credito", vencimiento="2026-11-10"),
    Pedido(5016, 101, "2026-11-05", "entregado", (Item("Silla gamer", 1, 120000),),
           pagado=120000),
    Pedido(5021, 101, "2026-12-03", "en_preparacion", (Item("Soporte para notebook", 2, 9000),),
           pagado=0, vencimiento="2027-01-03"),
    # Sofía Gómez (103)
    Pedido(5009, 103, "2026-10-21", "cancelado", (Item("Auriculares bluetooth", 1, 12000),),
           medio_pago="tarjeta_credito"),
    Pedido(5014, 103, "2026-11-30", "entregado", (Item("Webcam HD", 1, 18000),),
           pagado=18000, medio_pago="efectivo"),
    Pedido(5018, 103, "2026-12-01", "en_camino", (Item("Disco SSD 1TB", 1, 95000),),
           pagado=47500, vencimiento="2027-01-01"),
    # Diego Ruiz (104)
    Pedido(5010, 104, "2026-09-25", "entregado", (Item("Router WiFi 6", 1, 35000),),
           pagado=35000, medio_pago="tarjeta_debito"),
    Pedido(5019, 104, "2026-11-20", "entregado",
           (Item("Impresora láser", 1, 110000), Item("Tóner", 2, 15000)),
           pagado=70000, medio_pago="tarjeta_credito", vencimiento="2026-12-05"),
)


def _normalizar(texto: str) -> str:
    """Minúsculas y sin acentos, para búsquedas tolerantes."""
    sin_acentos = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return " ".join(sin_acentos.lower().split())


async def buscar_clientes_por_nombre(nombre: str) -> list[tuple[int, str]]:
    await asyncio.sleep(LATENCIA_SIMULADA_S)
    consulta = _normalizar(nombre)
    return [
        (cid, cnombre)
        for cid, cnombre in CLIENTES.items()
        if all(parte in _normalizar(cnombre) for parte in consulta.split())
    ]


async def obtener_cliente(cliente_id: int) -> str | None:
    await asyncio.sleep(LATENCIA_SIMULADA_S)
    return CLIENTES.get(cliente_id)


async def obtener_pedidos_de_cliente(cliente_id: int) -> list[Pedido]:
    await asyncio.sleep(LATENCIA_SIMULADA_S)
    return sorted((p for p in PEDIDOS if p.cliente_id == cliente_id), key=lambda p: p.fecha)


async def obtener_pedido(pedido_id: int) -> Pedido | None:
    await asyncio.sleep(LATENCIA_SIMULADA_S)
    return next((p for p in PEDIDOS if p.id == pedido_id), None)


async def obtener_pedidos_con_saldo() -> list[Pedido]:
    await asyncio.sleep(LATENCIA_SIMULADA_S)
    return sorted((p for p in PEDIDOS if p.saldo_pendiente > 0), key=lambda p: p.fecha)
