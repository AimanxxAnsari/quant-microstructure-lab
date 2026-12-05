"""A level-2 order book: total size at each price, exact decimals.

Prices and sizes are ``Decimal`` parsed from the exchange's text, so levels match exactly and
checksums can be recomputed. A size of zero deletes the level. ``top`` returns bids highest
first and asks lowest first.
"""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from quant_micro.errors import DataInputError, InvalidParameterError

Level = tuple[Decimal, Decimal]  # (price, size)


class Side(StrEnum):
    BID = "bid"
    ASK = "ask"


class L2Book:
    def __init__(self) -> None:
        self._levels: dict[Side, dict[Decimal, Decimal]] = {Side.BID: {}, Side.ASK: {}}

    def clear(self) -> None:
        for side in Side:
            self._levels[side].clear()

    def apply(self, side: Side, price: Decimal, size: Decimal) -> None:
        """Set the size at a price; zero removes the level."""
        if not isinstance(price, Decimal) or not isinstance(size, Decimal):
            raise DataInputError(
                "prices and sizes must be Decimal (parse with parse_float=Decimal)"
            )
        if not price.is_finite() or price <= 0 or not size.is_finite() or size < 0:
            raise DataInputError(f"bad level: price {price}, size {size}")
        if size == 0:
            self._levels[side].pop(price, None)
        else:
            self._levels[side][price] = size

    def top(self, side: Side, n: int | None = None) -> list[Level]:
        """Levels best first: bids high to low, asks low to high."""
        if n is not None and n < 0:
            raise InvalidParameterError("n must be non-negative")
        levels = sorted(self._levels[side].items(), reverse=side is Side.BID)
        return levels if n is None else levels[:n]

    def truncate(self, depth: int) -> None:
        """Keep only the best ``depth`` levels on each side."""
        if depth < 1:
            raise InvalidParameterError("depth must be at least 1")
        for side in Side:
            keep = dict(self.top(side, depth))
            self._levels[side] = keep

    def best(self, side: Side) -> Level | None:
        top = self.top(side, 1)
        return top[0] if top else None

    def crossed(self) -> bool:
        """True if the best bid is at or above the best ask (a broken book)."""
        bid, ask = self.best(Side.BID), self.best(Side.ASK)
        return bid is not None and ask is not None and bid[0] >= ask[0]

    def depth(self, side: Side) -> int:
        return len(self._levels[side])
