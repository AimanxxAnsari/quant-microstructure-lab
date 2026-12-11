"""ITCH 5.0 parsing on synthetic files built byte by byte from the specification's offsets:
the stock directory, every order message's effect on the book, the checks (unknown orders,
crossed books in market hours), and loud failures on bad lengths and truncated files."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from quant_micro.errors import DataInputError
from quant_micro.itch import OrderBook, scan


def _hdr(kind: str, locate: int, ts: int = 0) -> bytes:
    # offset 0 type, 1 stock locate (2), 3 tracking number (2), 5 timestamp (6)
    return kind.encode() + locate.to_bytes(2, "big") + b"\x00\x00" + ts.to_bytes(6, "big")


def _u(n: int, width: int) -> bytes:
    return n.to_bytes(width, "big")


def system(code: str, ts: int = 0) -> bytes:
    return _hdr("S", 0, ts) + code.encode()  # 12 bytes


def directory(locate: int, stock: str, etp: str = "N", classification: str = "C") -> bytes:
    # stock at 11 (8), market category 19, financial status 20, round lot 21 (4), round lots
    # only 25, issue classification 26, subtype 27 (2), authenticity 29, short sale 30, IPO
    # 31, LULD tier 32, ETP flag 33, leverage 34 (4), inverse 38: 39 bytes in all
    return (_hdr("R", locate) + stock.ljust(8).encode() + b"Q" + b"N" + _u(100, 4) + b"N"
            + classification.encode() + b"Z " + b"P" + b"N" + b" " + b"1" + etp.encode()
            + _u(0, 4) + b"N")  # fmt: skip


def add(
    locate: int, ref: int, side: str, shares: int, stock: str, price: int, ts: int = 0
) -> bytes:
    return (_hdr("A", locate, ts) + _u(ref, 8) + side.encode() + _u(shares, 4)
            + stock.ljust(8).encode() + _u(price, 4))  # fmt: skip


def execute(locate: int, ref: int, shares: int, ts: int = 0) -> bytes:
    return _hdr("E", locate, ts) + _u(ref, 8) + _u(shares, 4) + _u(1, 8)


def execute_price(
    locate: int, ref: int, shares: int, printable: bool, price: int, ts: int = 0
) -> bytes:
    return (_hdr("C", locate, ts) + _u(ref, 8) + _u(shares, 4) + _u(2, 8)
            + (b"Y" if printable else b"N") + _u(price, 4))  # fmt: skip


def cancel(locate: int, ref: int, shares: int, ts: int = 0) -> bytes:
    return _hdr("X", locate, ts) + _u(ref, 8) + _u(shares, 4)


def delete(locate: int, ref: int, ts: int = 0) -> bytes:
    return _hdr("D", locate, ts) + _u(ref, 8)


def replace(locate: int, old: int, new: int, shares: int, price: int, ts: int = 0) -> bytes:
    return _hdr("U", locate, ts) + _u(old, 8) + _u(new, 8) + _u(shares, 4) + _u(price, 4)


def cross(locate: int, shares: int, stock: str, price: int, kind: str) -> bytes:
    return (_hdr("Q", locate) + _u(shares, 8) + stock.ljust(8).encode() + _u(price, 4)
            + _u(3, 8) + kind.encode())  # fmt: skip


def write(path: Path, msgs: list[bytes]) -> Path:
    with gzip.open(path, "wb") as f:
        for m in msgs:
            f.write(len(m).to_bytes(2, "big") + m)
    return path


def test_message_lengths_match_the_spec() -> None:
    sizes = {
        "S": system("O"),
        "R": directory(1, "X"),
        "A": add(1, 1, "B", 1, "X", 1),
        "E": execute(1, 1, 1),
        "C": execute_price(1, 1, 1, True, 1),
        "X": cancel(1, 1, 1),
        "D": delete(1, 1),
        "U": replace(1, 1, 2, 1, 1),
        "Q": cross(1, 1, "X", 1, "O"),
    }
    want = {"S": 12, "R": 39, "A": 36, "E": 31, "C": 36, "X": 23, "D": 19, "U": 35, "Q": 40}
    assert {k: len(v) for k, v in sizes.items()} == want


def test_book_follows_every_order_message(tmp_path: Path) -> None:
    msgs = [system("O"), directory(7, "AAPL"), directory(8, "MSFT"), system("Q", 1)]
    msgs += [
        add(7, 1, "B", 300, "AAPL", 2_000_000),
        add(7, 2, "B", 200, "AAPL", 2_000_000),
        add(7, 3, "S", 500, "AAPL", 2_001_000),
        add(8, 9, "B", 999, "MSFT", 1_000_000),  # another stock: ignored
    ]
    msgs += [execute(7, 1, 100), execute_price(7, 2, 50, False, 1_999_900), cancel(7, 3, 200)]
    msgs += [replace(7, 3, 4, 100, 2_002_000), delete(7, 2)]
    msgs += [cross(7, 12_345, "AAPL", 2_000_500, "C"), system("M", 2)]
    res = scan(write(tmp_path / "t.gz", msgs), ("AAPL",))
    book = res.books["AAPL"]
    assert book.levels["B"] == {2_000_000: 200}  # 300 - 100 executed; order 2 deleted
    assert book.levels["S"] == {2_002_000: 100}  # replaced: old level gone, new one added
    assert set(book.orders) == {1, 4}
    assert book.executed_shares == 100  # the non-printable C is not counted
    assert book.crosses == [("C", 2_000_500, 12_345)]
    assert not book.problems and book.crossed_events == 0
    assert res.messages == len(msgs) and res.by_type["A"] == 4
    assert [c for _, c in res.system_events] == ["O", "Q", "M"]


def test_problems_and_crossed_books_are_counted() -> None:
    b = OrderBook("X")
    b.on_message(execute(1, 42, 10))  # no such order
    b.add(1, "B", 100, 1_000)
    b.add(2, "S", 100, 990)  # crosses, but outside market hours: not counted
    assert b.crossed_events == 0
    b.in_market_hours = True
    b.add(3, "S", 100, 980)
    assert b.crossed_events == 1
    b.on_message(cancel(1, 1, 500))  # more than the order has
    assert b.problems == {"execution of an unknown order": 1,
                          "cancel of more shares than the order has": 1}  # fmt: skip
    assert b.best("B") is None and b.best("S") == 980


def test_bad_files_fail_loudly(tmp_path: Path) -> None:
    short_add = add(7, 1, "B", 1, "AAPL", 1)[:-1]
    with pytest.raises(DataInputError, match="spec says 36"):
        scan(write(tmp_path / "a.gz", [directory(7, "AAPL"), short_add]), ("AAPL",))
    with pytest.raises(DataInputError, match="not in the Stock Directory"):
        scan(write(tmp_path / "b.gz", [directory(7, "AAPL")]), ("MSFT",))
    path = tmp_path / "c.gz"
    with gzip.open(path, "wb") as f:
        f.write((36).to_bytes(2, "big") + b"A" * 10)  # cut off mid-message
    with pytest.raises(DataInputError, match="ends inside a message"):
        scan(path, ("AAPL",))


def test_order_events_for_exact_queues(tmp_path: Path) -> None:
    from quant_micro.itch import ADD, CANCEL, EXEC
    from quant_micro.tape import extract, load_orders

    msgs = [system("Q", 1), directory(7, "AAPL")]
    msgs += [add(7, 1, "B", 300, "AAPL", 2_000_000), add(7, 2, "B", 200, "AAPL", 2_000_000)]
    msgs += [execute(7, 1, 100), cancel(7, 2, 50), replace(7, 2, 5, 80, 2_000_000)]
    msgs += [execute_price(7, 1, 20, False, 1_999_900), delete(7, 1), system("M", 9)]
    extract(write(tmp_path / "d.gz", msgs), ("AAPL",), tmp_path / "tape")
    o = load_orders(tmp_path / "tape", "AAPL")
    rows = list(zip(o["kind"].tolist(), o["ref"].tolist(), o["shares"].tolist(), strict=True))
    # adds; an execution; a cancel of 50; the replace removes the remaining 150 and adds order
    # 5 at the back; a non-printable execution still empties the queue; the delete removes 180
    assert rows == [(ADD, 1, 300), (ADD, 2, 200), (EXEC, 1, 100), (CANCEL, 2, 50),
                    (CANCEL, 2, 150), (ADD, 5, 80), (EXEC, 1, 20), (CANCEL, 1, 180)]  # fmt: skip
    assert set(o["side"].tolist()) == {1} and set(o["price"].tolist()) == {2_000_000}
    seq = o["seq"].tolist()
    assert seq[4] == seq[5] and seq == sorted(seq)  # a replace is one message, two events
