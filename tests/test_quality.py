"""Data-quality checks on a synthetic recording written with the real sink and event log:
checksums re-verified (a tampered one caught), Binance replayed with a gap, trade ids,
silences and their causes, and delays corrected by the logged clock offset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from quant_micro import quality as Q
from quant_micro.storage import EventLog, ParquetSink
from tests.test_kraken import EXAMPLE, _update

S = 1_000_000_000  # ns per second
T0 = 1_796_000_000 * S


def _kraken_trade(tid: int) -> str:
    return json.dumps({"channel": "trade", "type": "update", "data": [
        {"symbol": "BTC/USD", "side": "buy", "price": 1.0, "qty": 1.0, "trade_id": tid,
         "timestamp": "2026-12-01T00:00:00Z"}]})  # fmt: skip


def _binance(kind: str, **data: object) -> str:
    return json.dumps({"stream": "x", "data": {"e": kind, "s": "BTCUSDT", **data}})


def _recording(root: Path) -> list[dict[str, Any]]:
    sink = ParquetSink(root, 3600)
    crc = json.loads(EXAMPLE)["data"][0]["checksum"]
    sink.add("kraken", "book", EXAMPLE, T0)
    sink.add("kraken", "book", _update([], [], crc), T0 + 1 * S)  # verifies
    sink.add("kraken", "book", _update([], [], crc + 1), T0 + 2 * S)  # tampered
    for i, tid in enumerate((10, 11, 13)):  # 12 missing
        sink.add("kraken", "trade", _kraken_trade(tid), T0 + (3 + i) * S)
    sink.add(
        "kraken", "book", EXAMPLE, T0 + 30 * S
    )  # after a 25 s silence (last trade at 5 s): resubscribed
    sink.add("kraken", "trade", _kraken_trade(20), T0 + 31 * S)  # jump across the break
    snap = json.dumps({"lastUpdateId": 100, "bids": [["99", "1"]], "asks": [["101", "1"]]})
    depth = {"E": (T0 + 1 * S) // 1_000_000 - 50, "b": [["98", "2"]], "a": []}
    sink.add("binance", "depth", _binance("depthUpdate", U=101, u=101, **depth), T0 + 1 * S)
    sink.add("binance", "snapshot:BTCUSDT", snap, T0 + 2 * S)
    sink.add("binance", "depth", _binance("depthUpdate", U=102, u=103, **depth), T0 + 3 * S)
    sink.add("binance", "depth", _binance("depthUpdate", U=110, u=111, **depth), T0 + 4 * S)
    sink.add("binance", "trade", _binance("trade", t=5), T0 + 5 * S)
    sink.add("binance", "trade", _binance("trade", t=6), T0 + 6 * S)
    sink.flush()
    evs: list[dict[str, Any]] = [
        {"ns": T0 - S, "venue": "binance", "kind": "connect"},
        {"ns": T0 - S, "venue": "kraken", "kind": "connect"},
        {"ns": T0 + 20 * S, "venue": "kraken", "kind": "disconnect"},
        {"ns": T0 + 29 * S, "venue": "kraken", "kind": "connect"},
        {"ns": T0, "venue": "recorder", "kind": "clock", "offset_ms": 93.0},
    ]
    return evs


def test_kraken_reverification_trades_and_silences(tmp_path: Path) -> None:
    evs = _recording(tmp_path)
    rep = Q.kraken_quality(tmp_path, Q.Clock.from_events(evs))
    assert rep.verified == 3 and rep.mismatched == 1 and rep.snapshots == 2
    assert rep.trades.missing == 1 and rep.trades.missing_across_breaks == 6
    assert len(rep.coverage.silences) == 1
    (sil,) = Q.silences_by_cause(rep.coverage, evs, "kraken")
    assert sil["cause"] == "disconnect" and sil["seconds"] == pytest.approx(25.0)


def test_binance_replay_finds_the_gap_and_corrects_delays(tmp_path: Path) -> None:
    evs = _recording(tmp_path)
    clock = Q.Clock.from_events(evs)
    rep = Q.binance_quality(tmp_path, Q.connects(evs, "binance"), clock)
    assert rep.syncs == 1 and rep.gaps == 1 and rep.sessions == 1
    assert rep.trades.trades == 2 and rep.trades.missing == 0
    # each event's raw delay is 50 ms (+ up to 3 s of arrival spacing), plus the 93 ms offset
    assert rep.delays.corrected == 3 and rep.delays.uncorrected == 0
    assert rep.delays.quantile(0.0) == pytest.approx(143.0)


def test_clock_and_delay_histogram() -> None:
    clock = Q.Clock([10, 20], [5.0, -3.0])
    assert clock.at(5) is None and clock.at(10) == 5.0 and clock.at(25) == -3.0
    d = Q.Delays()
    d.add(-70.0, 93.0)  # corrected to +23
    d.add(40.0, None)  # no offset yet: counted, flagged
    assert d.corrected == 1 and d.uncorrected == 1
    assert d.quantile(0.5) == 23.0
    d.add(-5000.0, None)  # below the histogram: kept, not lost
    assert d.n == 3


def test_event_summary_and_restart_cause(tmp_path: Path) -> None:
    log = EventLog(tmp_path)
    log.log("recorder", "start")
    log.log("binance", "check", "BTCUSDT", compared=100, mismatched=0)
    log.log("kraken", "disconnect", error="x", seconds_since_last_message=61.0)
    summary = Q.event_summary(Q.events(tmp_path))
    assert summary["checks"] == 1 and summary["levels_compared"] == 100
    assert summary["runs"] == 1 and len(summary["disconnects"]) == 1


def test_implausible_clock_readings_are_ignored() -> None:
    evs = [{"ns": 1, "kind": "clock", "offset_ms": 30.0},
           {"ns": 2, "kind": "clock", "offset_ms": 6000.0}]  # fmt: skip
    clock = Q.Clock.from_events(evs)
    assert clock.offsets == [30.0] and clock.at(5) == 30.0


def _crc_after(levels: list[tuple[str, str]]) -> int:
    """Kraken's checksum of the example book after adding these bids."""
    from decimal import Decimal

    from quant_micro.book import Side
    from quant_micro.kraken import checksum
    from tests.test_kraken import _synced

    kb = _synced()
    for p, q in levels:
        kb.book.apply(Side.BID, Decimal(p), Decimal(q))
    return checksum(kb.book)


def test_replay_keeps_arrival_order_when_the_clock_steps_back(tmp_path: Path) -> None:
    # two bids added in turn; the wall clock steps back 50 ms between them (issue #5)
    a, b = ("45283.6", "0.50000000"), ("45283.7", "0.25000000")
    sink = ParquetSink(tmp_path, 3600)
    sink.add("kraken", "book", EXAMPLE, T0)
    sink.add("kraken", "book", _update([a], [], _crc_after([a])), T0 + S)
    sink.add("kraken", "book", _update([b], [], _crc_after([a, b])), T0 + S - S // 20)
    sink.flush()
    rep = Q.kraken_quality(tmp_path)
    assert (rep.verified, rep.mismatched) == (3, 0)  # sorted by time, b came first and failed
    assert rep.coverage.clock_steps_back == 1
    assert rep.coverage.max_step_back_ms == pytest.approx(50.0)
    assert (rep.coverage.first_ns, rep.coverage.last_ns) == (T0, T0 + S)


def test_updates_after_a_mismatch_wait_for_the_next_snapshot(tmp_path: Path) -> None:
    crc = json.loads(EXAMPLE)["data"][0]["checksum"]
    sink = ParquetSink(tmp_path, 3600)
    sink.add("kraken", "book", EXAMPLE, T0)
    sink.add("kraken", "book", _update([], [], crc + 1), T0 + S)  # mismatch
    sink.add("kraken", "book", _update([], [], crc), T0 + 2 * S)  # before the resnapshot
    sink.add("kraken", "book", EXAMPLE, T0 + 3 * S)
    sink.add("kraken", "book", _update([], [], crc), T0 + 4 * S)
    sink.flush()
    rep = Q.kraken_quality(tmp_path)
    assert (rep.verified, rep.mismatched, rep.unverified) == (3, 1, 1)


def test_trades_skipped_at_a_reconnect_are_not_missing_in_session(tmp_path: Path) -> None:
    # the reconnect's first trade arrives before the book snapshot (issue #7)
    sink = ParquetSink(tmp_path, 3600)
    sink.add("kraken", "book", EXAMPLE, T0)
    sink.add("kraken", "trade", _kraken_trade(10), T0 + S)
    sink.add("kraken", "trade", _kraken_trade(40), T0 + 70 * S)  # reconnected at 69 s
    sink.add("kraken", "book", EXAMPLE, T0 + 71 * S)
    sink.add("kraken", "trade", _kraken_trade(42), T0 + 72 * S)  # one missing in session
    sink.flush()
    rep = Q.kraken_quality(tmp_path, connects=[T0 + 69 * S])
    assert (rep.trades.missing_across_breaks, rep.trades.missing) == (29, 1)


def test_a_silence_on_both_venues_is_local() -> None:
    cov = Q.Coverage()
    for ns in (0, 100 * S, 101 * S, 300 * S):
        cov.add(ns, "book")
    evs = [{"ns": 150 * S, "venue": "kraken", "kind": "disconnect"}]
    other = [(105 * S, 290 * S)]  # the other venue was quiet for most of the second silence
    causes = [x["cause"] for x in Q.silences_by_cause(cov, evs, "kraken", other)]
    assert causes == ["unexplained", "both venues"]


def test_a_cutoff_fixes_the_window(tmp_path: Path) -> None:
    _recording(tmp_path)
    rep = Q.kraken_quality(tmp_path, until_ns=T0 + 2 * S)  # snapshot and one update
    assert (rep.verified, rep.mismatched, rep.coverage.last_ns) == (2, 0, T0 + S)
    log = tmp_path / "events-x.jsonl"
    log.write_text("".join(json.dumps({"ns": n, "venue": "kraken", "kind": "connect"}) + "\n"
                           for n in (T0, T0 + 5 * S)))  # fmt: skip
    assert [e["ns"] for e in Q.events(tmp_path, T0 + S)] == [T0]
