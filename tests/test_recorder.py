"""The recorder offline: scripted sockets with a forced disconnect and a bad checksum, a fake
snapshot fetch, the Parquet sink and the event log, and the Binance Tracker's snapshot check."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from decimal import Decimal
from pathlib import Path

import pytest

from quant_micro import binance
from quant_micro.binance import Comparison, Snapshot, Tracker
from quant_micro.recorder import Recorder
from quant_micro.storage import EventLog, ParquetSink, read_raw
from tests.test_kraken import EXAMPLE, _update

D = Decimal


class FakeSocket:
    def __init__(self, script: list[str | Exception], done: asyncio.Event) -> None:
        self.script, self.done = list(script), done
        self.sent: list[str] = []

    async def send(self, message: str) -> None:
        self.sent.append(message)

    async def recv(self) -> str:
        if not self.script:
            self.done.set()  # scripted session over: let the test stop the recorder
            await asyncio.Event().wait()
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeConnect:
    """Hands out one scripted socket per connection, by venue; ``finished`` is set when the
    venue's last scripted session has played out."""

    def __init__(self, sessions: dict[str, list[list[str | Exception]]]) -> None:
        self.sessions = sessions
        self.opened = {"kraken": 0, "binance": 0}
        self.finished = {"kraken": asyncio.Event(), "binance": asyncio.Event()}

    def __call__(self, url: str):  # noqa: ANN204 (returns an async context manager)
        venue = "kraken" if "kraken" in url else "binance"
        queue = self.sessions.get(venue, [])
        script = queue.pop(0) if queue else []
        self.opened[venue] += 1
        done = self.finished[venue] if not queue else asyncio.Event()

        @asynccontextmanager
        async def cm() -> AsyncIterator[FakeSocket]:
            yield self.socket(script, done)

        return cm()

    def socket(self, script: list[str | Exception], done: asyncio.Event) -> FakeSocket:
        return FakeSocket(script, done)


async def _run(rec: Recorder, conn: FakeConnect, venue: str) -> None:
    async def stopper() -> None:
        await conn.finished[venue].wait()
        rec.stop.set()

    await asyncio.wait_for(asyncio.gather(rec.run(), stopper()), timeout=10)


def _recorder(tmp_path: Path, conn: FakeConnect, **kw: object) -> Recorder:
    async def no_fetch(symbol: str) -> bytes:
        await asyncio.Event().wait()
        return b""

    async def clock() -> float | None:
        return 12.5

    fetch = kw.pop("fetch", no_fetch)
    return Recorder(ParquetSink(tmp_path, 3600), EventLog(tmp_path), connect=conn,
                    fetch=fetch, clock_probe=clock, max_backoff=0.01, **kw)  # type: ignore[arg-type]  # fmt: skip


def test_kraken_disconnect_is_logged_and_reconnected_never_filled(tmp_path: Path) -> None:
    crc = json.loads(EXAMPLE)["data"][0]["checksum"]
    conn = FakeConnect({"kraken": [[EXAMPLE, _update([], [], crc), OSError("dropped")],
                                   [EXAMPLE]]})  # fmt: skip
    rec = _recorder(tmp_path, conn, binance_symbols=(), kraken_symbols=("BTC/USD",))
    asyncio.run(_run(rec, conn, "kraken"))
    assert conn.opened["kraken"] == 2
    assert rec.log.count("connect") >= 2 and rec.log.count("disconnect") >= 1
    assert rec.log.count("checksum_mismatch") == 0
    assert rec.log.count("start") == 1 and rec.log.count("stop") == 1
    clocks = [e for e in rec.log.events if e["kind"] == "clock"]
    assert clocks and clocks[0]["offset_ms"] == 12.5
    rows = read_raw(rec.sink.written).to_pylist()
    kraken_rows = [r for r in rows if r["venue"] == "kraken"]
    assert [r["channel"] for r in kraken_rows] == ["book", "book", "book"]  # 2 sessions, raw
    assert kraken_rows[0]["payload"] == EXAMPLE
    assert [r["recv_ns"] for r in rows] == sorted(r["recv_ns"] for r in rows)


def test_kraken_bad_checksum_forces_a_resync(tmp_path: Path) -> None:
    conn = FakeConnect({"kraken": [[EXAMPLE, _update([("45283.5", "0.20000000")], [], 1)],
                                   [EXAMPLE]]})  # fmt: skip
    rec = _recorder(tmp_path, conn, binance_symbols=(), kraken_symbols=("BTC/USD",))
    asyncio.run(_run(rec, conn, "kraken"))
    assert rec.log.count("checksum_mismatch") == 1
    assert conn.opened["kraken"] == 2


def _depth(symbol: str, first: int, final: int, bids: dict[str, str]) -> str:
    data = {"e": "depthUpdate", "E": 1, "s": symbol, "U": first, "u": final,
            "b": [[p, q] for p, q in bids.items()], "a": []}  # fmt: skip
    return json.dumps({"stream": f"{symbol.lower()}@depth@100ms", "data": data})


def test_binance_gap_is_logged_and_resynced(tmp_path: Path) -> None:
    snaps = iter([100, 200])

    async def fetch(symbol: str) -> bytes:
        await asyncio.sleep(0.05)  # arrives after the first event is buffered
        return json.dumps({"lastUpdateId": next(snaps), "bids": [["99", "1"]],
                           "asks": [["101", "1"]]}).encode()  # fmt: skip

    trade = json.dumps({"stream": "btcusdt@trade", "data": {"e": "trade", "s": "BTCUSDT"}})
    script: list[str | Exception] = [_depth("BTCUSDT", 101, 101, {"98": "2"}), trade]
    script += [_depth("BTCUSDT", 102, 102, {"97": "1"}) for _ in range(1)]
    script += [_depth("BTCUSDT", 150, 151, {"96": "1"})]  # gap: 103 to 149 missing
    script += [_depth("BTCUSDT", 199, 201, {"95": "1"}), _depth("BTCUSDT", 202, 202, {})]

    class SlowSocket(FakeSocket):
        async def recv(self) -> str:
            await asyncio.sleep(0.1)  # leaves time for the snapshot fetches
            return await super().recv()

    class SlowConnect(FakeConnect):
        def socket(self, script: list[str | Exception], done: asyncio.Event) -> FakeSocket:
            return SlowSocket(script, done)

    conn = SlowConnect({"binance": [script]})
    rec = _recorder(tmp_path, conn, kraken_symbols=(), binance_symbols=("BTCUSDT",),
                    fetch=fetch)  # fmt: skip
    asyncio.run(_run(rec, conn, "binance"))
    kinds = [e["kind"] for e in rec.log.events if e["venue"] == "binance"]
    assert kinds.count("gap") == 1 and kinds.count("synced") == 2
    channels = [r["channel"] for r in read_raw(rec.sink.written).to_pylist()]
    assert channels.count("snapshot:BTCUSDT") == 2 and "trade" in channels


def test_tracker_snapshot_check_compares_untouched_levels() -> None:
    tr = Tracker("BTCUSDT")
    tr.on_event(binance.DepthEvent("BTCUSDT", 101, 101, 0, ((D("98"), D("2")),), ()))
    assert tr.on_snapshot(Snapshot(100, ((D("99"), D("1")),), ((D("101"), D("1")),))) == "synced"
    tr.begin_check()
    tr.on_event(binance.DepthEvent("BTCUSDT", 102, 105, 0, ((D("97"), D("3")),), ()))
    tr.on_event(binance.DepthEvent("BTCUSDT", 106, 106, 0, ((D("96"), D("1")),), ()))
    # the snapshot was taken at 103, inside the event 102-105 (which touched 97)
    snap = Snapshot(103, ((D("99"), D("1")), (D("98"), D("2")), (D("97"), D("9"))),
                    ((D("101"), D("1")),))  # fmt: skip
    result = tr.on_snapshot(snap)
    assert isinstance(result, Comparison) and result.mismatched == 0 and result.compared == 2
    assert tr.bb.last_id == 106  # the held event after the snapshot was applied
    tr.begin_check()
    assert tr.on_snapshot(Snapshot(50, (), ())) == "skipped"  # older than the book


def test_sink_flushes_per_venue_and_reads_back_in_order(tmp_path: Path) -> None:
    sink = ParquetSink(tmp_path, 3600)
    sink.add("kraken", "book", "a", 2_000_000_000)
    sink.add("binance", "depth", "b", 1_000_000_000)
    sink.flush()
    sink.flush()  # nothing buffered: no new files
    assert len(sink.written) == 2
    rows = read_raw(sink.written).to_pylist()
    assert [r["payload"] for r in rows] == ["b", "a"]
    assert sink.written[0].parent.name == "00"  # hour folder
    with pytest.raises(ValueError):
        ParquetSink(tmp_path, 0)


def test_sntp_parsing_takes_only_the_offset_line() -> None:
    from quant_micro.recorder import parse_sntp

    assert parse_sntp("+0.092807 +/- 0.011651 time.apple.com 17.253.28.45\n") == pytest.approx(
        92.807
    )
    assert parse_sntp("-0.014043 +/- 0.003 host addr") == pytest.approx(-14.043)
    # failures carry numbers that are not offsets (issue #3: these were logged as 6000 ms)
    assert parse_sntp("sntp: Exchange failed: Timeout after 6 s\n") is None
    assert parse_sntp("sntp: Exchange failed: DNS lookup failure") is None
    assert parse_sntp("") is None
