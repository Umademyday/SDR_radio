"""The receive loop, driven with no dongle and no audio device.

Everything here was unreachable before the `IqSource` / `AudioSink` seam existed:
each test would have needed a real RTL-SDR on the USB bus and real speakers.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import RecordingSink, ScriptedSource, TunableScriptedSource
from play_fm import (
    BLOCK_DURATION_S,
    BLOCKS_DISCARDED_AFTER_RETUNE,
    READ_BLOCK_SAMPLE_MULTIPLE,
    READ_BLOCK_SAMPLES,
    FmReceiver,
    StopRequest,
    TuneRequest,
    receive_until_interrupted,
    require_valid_block_size,
    retune,
)
from tuning import Station

STATION = Station.from_mhz(88.2)
OTHER_STATION = Station.from_mhz(101.3)


def run_loop(source, sink, seconds=None, tune=None, on_block=None) -> FmReceiver:
    receiver = FmReceiver(volume=0.7)
    receive_until_interrupted(
        source,
        sink,
        receiver,
        seconds,
        StopRequest(),
        tune if tune is not None else TuneRequest(STATION),
        on_block,
    )
    return receiver


def test_every_block_is_played_then_the_stream_ends(synthetic_blocks, block_bytes) -> None:
    source = ScriptedSource(synthetic_blocks, block_bytes)
    sink = RecordingSink()

    run_loop(source, sink)

    assert len(sink.blocks) == len(synthetic_blocks)
    assert all(block.dtype == np.int16 for block in sink.blocks)


def test_both_ends_are_closed_on_the_way_out(synthetic_blocks, block_bytes) -> None:
    source = ScriptedSource(synthetic_blocks, block_bytes)
    sink = RecordingSink()

    run_loop(source, sink)

    assert source.closed and sink.closed


def test_teardown_closes_the_source_before_the_sink(synthetic_blocks, block_bytes) -> None:
    """The ordering learned from a real hang: break the blocked write first."""
    order: list[str] = []
    source = ScriptedSource(synthetic_blocks, block_bytes)
    sink = RecordingSink()
    source.close = lambda: order.append("source")  # type: ignore[method-assign]
    sink.close = lambda: order.append("sink")  # type: ignore[method-assign]

    run_loop(source, sink)

    assert order == ["source", "sink"]


def test_seconds_limit_is_quantised_up_to_whole_blocks(synthetic_blocks, block_bytes) -> None:
    """A block is ~41 ms and cannot be cut in half, so 50 ms means two blocks."""
    source = ScriptedSource(synthetic_blocks, block_bytes)
    sink = RecordingSink()

    run_loop(source, sink, seconds=0.050)

    assert len(sink.blocks) == 2
    assert BLOCK_DURATION_S < 0.050 < 2 * BLOCK_DURATION_S


def test_a_stop_request_ends_the_loop_before_the_first_block(synthetic_blocks, block_bytes) -> None:
    source = ScriptedSource(synthetic_blocks, block_bytes)
    sink = RecordingSink()
    stop = StopRequest()
    stop.request()

    receive_until_interrupted(
        source, sink, FmReceiver(volume=0.7), None, stop, TuneRequest(STATION)
    )

    assert sink.blocks == []
    assert source.closed and sink.closed


def test_each_block_is_decoded_once_and_published_as_the_array_that_was_played(
    synthetic_blocks, block_bytes
) -> None:
    """The oscilloscope must see exactly what is audible, not a second decode."""
    source = ScriptedSource(synthetic_blocks, block_bytes)
    sink = RecordingSink()
    published: list[np.ndarray] = []

    run_loop(source, sink, on_block=lambda iq, audio, station: published.append(audio))

    assert len(published) == len(sink.blocks) == len(synthetic_blocks)
    assert all(shown is played for shown, played in zip(published, sink.blocks))


def test_the_waterfall_is_shown_the_unfiltered_capture_rate_iq(
    synthetic_blocks, block_bytes
) -> None:
    """The RF picture must be of the whole band, not of the surviving station.

    If `on_block` were handed what `FmReceiver` works on internally, the
    waterfall would be a picture of 300 kS/s of already-filtered baseband: one
    station, every neighbour removed, which is the opposite of its job.
    """
    source = ScriptedSource(synthetic_blocks, block_bytes)
    published_iq: list[np.ndarray] = []

    run_loop(
        source,
        RecordingSink(),
        on_block=lambda iq, audio, station: published_iq.append(iq),
    )

    assert all(block.size == READ_BLOCK_SAMPLES for block in published_iq)
    assert all(np.iscomplexobj(block) for block in published_iq)


def test_a_published_block_carries_the_station_it_was_captured_on(
    synthetic_blocks, block_bytes
) -> None:
    """Every waterfall row is labelled by the tuner position that produced it."""
    source = TunableScriptedSource(synthetic_blocks, block_bytes)
    tune = TuneRequest(STATION)
    tune.request(OTHER_STATION)
    stations: list[Station] = []

    run_loop(
        source,
        RecordingSink(),
        tune=tune,
        on_block=lambda iq, audio, station: stations.append(station),
    )

    # The retune is taken before the first block is read, so every block that
    # survives the two discarded ones belongs to the new station.
    assert stations and set(stations) == {OTHER_STATION}


def test_a_retune_tunes_then_discards_two_blocks_then_resets_the_receiver(
    synthetic_blocks, block_bytes
) -> None:
    source = TunableScriptedSource(synthetic_blocks, block_bytes)
    receiver = FmReceiver(volume=0.7)
    reset_at_reads: list[int] = []
    real_reset = receiver.reset

    def spy_on_reset() -> None:
        """Record how many blocks had been read by the time the reset happened."""
        reset_at_reads.append(source.reads)
        real_reset()

    receiver.reset = spy_on_reset  # type: ignore[method-assign]

    tune = TuneRequest(STATION)
    tune.request(OTHER_STATION)
    receive_until_interrupted(
        source, RecordingSink(), receiver, None, StopRequest(), tune
    )

    assert source.tuned_to == [OTHER_STATION.hz]  # hertz at the hardware edge
    assert source.reads_at_tune == [0]  # before any block was read
    assert reset_at_reads == [BLOCKS_DISCARDED_AFTER_RETUNE]  # after exactly two
    assert tune.current_station == OTHER_STATION


def test_a_retune_is_refused_by_name_when_the_source_has_no_tuner(
    synthetic_blocks, block_bytes
) -> None:
    source = ScriptedSource(synthetic_blocks, block_bytes)

    with pytest.raises(TypeError, match="ScriptedSource cannot retune"):
        retune(source, FmReceiver(volume=0.7), OTHER_STATION)


def test_the_shipped_block_size_keeps_both_decimators_in_phase() -> None:
    require_valid_block_size(READ_BLOCK_SAMPLES)  # must not raise


@pytest.mark.parametrize("bad_block_samples", [73_728 - 1, 1_000, 69_121])
def test_a_block_size_off_the_grid_is_refused(bad_block_samples: int) -> None:
    with pytest.raises(ValueError, match="must be a multiple of"):
        require_valid_block_size(bad_block_samples)
    assert bad_block_samples % READ_BLOCK_SAMPLE_MULTIPLE != 0
