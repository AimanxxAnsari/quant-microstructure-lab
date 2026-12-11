"""The C++ book (quant_micro._cpp) against the Python book (itch.OrderBook), message by message.

Hypothesis builds random ITCH message streams over a few order references and prices, so
streams are full of collisions: executions of unknown orders, cancels larger than the order,
adds of a reference already on the book, zero-share orders, a price of zero, replaces onto a
live reference, and market hours switching on and off. After every message both books must
hold the same orders, levels, best prices, counters and crosses; at the end, the same tape.
Whole-file scans are compared the same way, and bad files must fail with the same error.
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from quant_micro import _cpp
from quant_micro.errors import DataInputError, InvalidParameterError
from quant_micro.itch import BACKENDS, ORDER_COLS, Backend, OrderBook, Tape, scan
from tests.test_itch import (
    _hdr,
    _u,
    add,
    cancel,
    cross,
    delete,
    directory,
    execute,
    execute_price,
    replace,
    system,
    write,
)

LOC = 7
REFS = st.integers(1, 12)  # few references, so messages often hit the same order
PRICES = st.sampled_from([0, 9_990, 9_995, 10_000, 10_005, 10_010])
SHARES = st.integers(0, 400)
SIDES = st.sampled_from("BS")


def add_mpid(locate: int, ref: int, side: str, shares: int, price: int) -> bytes:
    # F is A plus a 4-byte attribution
    return b"F" + add(locate, ref, side, shares, "AAPL", price)[1:] + b"ABCD"


def hidden(locate: int, shares: int, price: int) -> bytes:
    return (_hdr("P", locate) + _u(0, 8) + b"B" + _u(shares, 4) + b"AAPL    " + _u(price, 4)
            + _u(4, 8))  # fmt: skip


def trading_action(locate: int) -> bytes:
    return _hdr("H", locate) + b"AAPL    " + b"T" + b"\x00" + b"    "  # ignored by the book


MESSAGES = st.one_of(
    st.builds(lambda r, s, n, p: add(LOC, r, s, n, "AAPL", p), REFS, SIDES, SHARES, PRICES),
    st.builds(lambda r, s, n, p: add_mpid(LOC, r, s, n, p), REFS, SIDES, SHARES, PRICES),
    st.builds(lambda r, n: execute(LOC, r, n), REFS, SHARES),
    st.builds(
        lambda r, n, y, p: execute_price(LOC, r, n, y, p), REFS, SHARES, st.booleans(), PRICES
    ),  # fmt: skip
    st.builds(lambda r, n: cancel(LOC, r, n), REFS, SHARES),
    st.builds(lambda r: delete(LOC, r), REFS),
    st.builds(lambda o, n, k, p: replace(LOC, o, n, k, p), REFS, REFS, SHARES, PRICES),
    st.builds(lambda n, p: hidden(LOC, n, p), SHARES, PRICES),
    st.builds(lambda n, p, k: cross(LOC, n, "AAPL", p, k), SHARES, PRICES, st.sampled_from("OCH")),
    st.just(trading_action(LOC)),
    st.sampled_from(["open", "close"]),  # market hours start or end
)
STREAMS = st.lists(MESSAGES, min_size=30, max_size=150)  # short lists test little


CPP_BOOKS = (_cpp.ReferenceBook, _cpp.FastBook)
CPP_BACKENDS: tuple[Backend, ...] = ("cpp", "cpp-reference")


def state(book: OrderBook | _cpp.CppBook) -> dict[str, Any]:
    """Everything a book knows, in plain Python types."""
    if isinstance(book, OrderBook):
        orders = {r: (o.side, o.price, o.shares) for r, o in book.orders.items()}
        levels = {s: dict(book.levels[s]) for s in "BS"}
    else:
        orders = book.orders
        levels = {s: book.levels(s) for s in "BS"}
    return {"orders": orders, "levels": levels, "best": (book.best("B"), book.best("S")),
            "problems": dict(book.problems), "counts": dict(book.counts),
            "crossed": book.crossed_events, "executed": book.executed_shares,
            "hidden": book.hidden_shares, "crosses": list(book.crosses)}  # fmt: skip


def tape_of(book: OrderBook | _cpp.CppBook) -> dict[str, Any]:
    if isinstance(book, OrderBook):
        t = book.tape
        assert t is not None
        orders = [list(r) for r in zip(*(t.orders[c] for c in ORDER_COLS), strict=True)]
        return {"quotes": [list(q) for q in t.quotes], "trades": [list(x) for x in t.trades],
                "orders": orders, "seq": t.seq}  # fmt: skip
    return {"quotes": book.tape_quotes().tolist(), "trades": book.tape_trades().tolist(),
            "orders": book.tape_orders().tolist(), "seq": book.tape_seq}  # fmt: skip


@settings(max_examples=400, derandomize=True, deadline=None)
@given(STREAMS)
def test_books_agree_after_every_message(stream: list[bytes | str]) -> None:
    py = OrderBook("AAPL", tape=Tape())
    cpps = [cls("AAPL", tape=True) for cls in CPP_BOOKS]
    for i, msg in enumerate(stream):
        if isinstance(msg, str):
            py.in_market_hours = msg == "open"
            for c in cpps:
                c.in_market_hours = py.in_market_hours
            continue
        py.on_message(msg)
        want = state(py)
        for c in cpps:
            c.on_message(msg)
            assert state(c) == want, f"{type(c).__name__} differs after message {i}: {msg!r}"
    for c in cpps:
        assert tape_of(c) == tape_of(py)


def _as_file(tmp: Path, stream: list[bytes | str]) -> Path:
    msgs = [system("O"), directory(LOC, "AAPL"), directory(LOC + 1, "MSFT")]
    for m in stream:
        msgs.append(system("Q" if m == "open" else "M") if isinstance(m, str) else m)
    msgs.append(add(LOC + 1, 99, "B", 100, "MSFT", 10_000))  # another symbol
    return write(tmp / "s.gz", msgs)


@settings(max_examples=60, derandomize=True, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])  # fmt: skip
@given(STREAMS)
def test_whole_file_scans_agree(tmp_path: Path, stream: list[bytes | str]) -> None:
    path = _as_file(tmp_path, stream)
    py = scan(path, ("AAPL", "MSFT"), tape=True, backend="python")
    for backend, workers in [(b, w) for b in CPP_BACKENDS for w in (0, 2)]:
        cpp = scan(path, ("AAPL", "MSFT"), tape=True, backend=backend, workers=workers)
        assert (cpp.messages, cpp.by_type, cpp.system_events) == (
            py.messages, py.by_type, py.system_events)  # fmt: skip
        for s in ("AAPL", "MSFT"):
            a, b = cpp.books[s], py.books[s]
            assert state(a) == state(b)
            assert a.in_market_hours == b.in_market_hours
            assert tape_of(a) == tape_of(b)
            assert a.tape is not None and b.tape is not None and a.tape._top == b.tape._top


@settings(max_examples=30, derandomize=True, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])  # fmt: skip
@given(STREAMS)
def test_whole_market_scans_agree(tmp_path: Path, stream: list[bytes | str]) -> None:
    path = _as_file(tmp_path, stream)
    py = scan(path, (), backend="python")
    for backend in CPP_BACKENDS:
        for workers in (0, 1, 3):
            cpp = scan(path, (), backend=backend, workers=workers)
            assert list(cpp.books) == list(py.books) == ["AAPL", "MSFT"]
            for s in py.books:
                assert state(cpp.books[s]) == state(py.books[s])
                assert cpp.books[s].in_market_hours == py.books[s].in_market_hours


@settings(max_examples=20, derandomize=True, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])  # fmt: skip
@given(STREAMS)
def test_whole_market_statistics_agree(tmp_path: Path, stream: list[bytes | str]) -> None:
    # The H6 statistics through whole scans: finished at the end, the same whichever book and
    # however many workers.
    path = _as_file(tmp_path, stream)
    py = scan(path, (), backend="python", stats=True)
    for backend, workers in [(b, w) for b in CPP_BACKENDS for w in (0, 2)]:
        cpp = scan(path, (), backend=backend, workers=workers, stats=True)
        assert cpp.directory == py.directory
        for s in py.books:
            a, b = cpp.books[s].stats, py.books[s].stats
            assert a is not None and b is not None and a.state() == b.state()
            assert a.run is None  # finished


def test_directory_fields(tmp_path: Path) -> None:
    msgs = [directory(3, "SPY", etp="Y", classification="Q"), directory(4, "AAPL")]
    path = write(tmp_path / "d.gz", msgs)
    for backend in BACKENDS:
        res = scan(path, (), backend=backend)
        assert res.directory == {"SPY": ("Q", "Y"), "AAPL": ("C", "N")}
    assert scan(path, ("AAPL",), backend="cpp").directory == {"AAPL": ("C", "N")}


def test_whole_market_names_order_and_hours(tmp_path: Path) -> None:
    # A symbol listed after the open starts in market hours; one listed twice keeps its book.
    msgs = [directory(3, "ZZZ"), directory(4, "AB"), system("Q", 1), directory(5, "LATE"),
            directory(6, "AB"), add(5, 1, "B", 10, "LATE", 100), add(5, 2, "S", 10, "LATE", 99),
            add(6, 3, "B", 7, "AB", 50)]  # fmt: skip
    path = write(tmp_path / "m.gz", msgs)
    for backend in BACKENDS:
        res = scan(path, (), backend=backend)
        assert list(res.books) == ["ZZZ", "AB", "LATE"]
        assert res.books["LATE"].crossed_events == 1
        assert res.books["AB"].levels["B"] == {50: 7}


def test_converted_book_keeps_working(tmp_path: Path) -> None:
    # A book handed back by the C++ scan can take more messages, like a Python one.
    path = write(tmp_path / "c.gz", [directory(LOC, "AAPL"), add(LOC, 1, "B", 5, "AAPL", 100),
                                     add(LOC, 2, "B", 5, "AAPL", 101)])  # fmt: skip
    book = scan(path, ("AAPL",), backend="cpp").books["AAPL"]
    book.on_message(delete(LOC, 2))
    assert book.best("B") == 100 and book.levels["B"] == {100: 5}


def _same_error(path: Path, symbols: tuple[str, ...]) -> str:
    messages = []
    for backend in BACKENDS:
        with pytest.raises(DataInputError) as err:
            scan(path, symbols, backend=backend)
        messages.append(str(err.value))
    assert len(set(messages)) == 1
    return messages[0]


def test_bad_files_fail_the_same_way(tmp_path: Path) -> None:
    short = add(LOC, 1, "B", 1, "AAPL", 1)[:-1]
    assert "spec says 36" in _same_error(write(tmp_path / "a.gz", [directory(LOC, "AAPL"),
                                                                   short]), ("AAPL",))  # fmt: skip
    assert "MSFT" in _same_error(write(tmp_path / "b.gz", [directory(LOC, "AAPL")]), ("MSFT",))
    cut = tmp_path / "c.gz"
    with gzip.open(cut, "wb") as f:
        f.write((36).to_bytes(2, "big") + b"A" * 10)
    assert "ends inside a message" in _same_error(cut, ("AAPL",))
    with pytest.raises(FileNotFoundError):
        scan(tmp_path / "missing.gz", ("AAPL",), backend="cpp")
    with pytest.raises(InvalidParameterError):
        scan(cut, ("AAPL",), backend="rust")  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        scan(cut, ("AAPL",), backend="python", workers=2)
    with pytest.raises(InvalidParameterError):
        scan(cut, ("AAPL",), backend="cpp", workers=-1)
    for workers in (1, 4):  # the parallel scan fails with the same messages, without hanging
        with pytest.raises(DataInputError, match="ends inside a message"):
            scan(cut, ("AAPL",), backend="cpp", workers=workers)


def test_cpp_book_rejects_what_python_cannot_parse() -> None:
    # Stricter than Python on input Python would crash on or misread: a bad side or length.
    for cls in CPP_BOOKS:
        book = cls("AAPL")
        with pytest.raises(DataInputError):
            book.on_message(add(LOC, 1, "Z", 1, "AAPL", 1))
        with pytest.raises(DataInputError):
            book.on_message(add(LOC, 1, "B", 1, "AAPL", 1)[:-1])
        with pytest.raises(DataInputError):
            book.add(1, "X", 1, 1)


def test_count_messages(tmp_path: Path) -> None:
    path = write(tmp_path / "n.gz", [system("O"), directory(LOC, "AAPL"), system("C")])
    assert _cpp.count_messages(str(path)) == 3
    assert np.asarray(_cpp.ReferenceBook("X", tape=True).tape_quotes()).shape == (0, 6)
