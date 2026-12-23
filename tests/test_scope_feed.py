"""The handoff from the audio thread to the display, and why it is asymmetric.

Audio frames and waterfall rows fall behind differently. A waveform is a picture
of *now*, so the newest frame is the only one worth drawing. A waterfall row is
a picture of one specific 41 ms, and the y axis claims to say how long ago --
so dropping rows stretches ten seconds of axis across more than ten seconds of
wall clock, which looks exactly like a correct picture.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # no window is opened here, but the import chain needs a backend

import numpy as np
import pytest

from audio_scope import ScopeFeed, SpectrumRow
from play_fm import AUDIO_SAMPLES_PER_BLOCK, READ_BLOCK_SAMPLES
from rf_spectrum import RF_SPECTRUM_FFT_SIZE
from tuning import Station

STATION = Station.from_mhz(88.2)
OTHER_STATION = Station.from_mhz(101.3)


def iq_block(level: float = 0.1) -> np.ndarray:
    return np.full(READ_BLOCK_SAMPLES, level + 0j, dtype=np.complex64)


def audio_block(value: int) -> np.ndarray:
    return np.full(AUDIO_SAMPLES_PER_BLOCK, value, dtype=np.int16)


def test_nothing_published_yet_reads_as_nothing_to_draw() -> None:
    feed = ScopeFeed(row_capacity=4)

    assert feed.take_rows() == []
    assert feed.take_audio() is None


def test_one_block_becomes_one_row_and_one_audio_frame() -> None:
    feed = ScopeFeed(row_capacity=4)

    feed.publish(iq_block(), audio_block(7), STATION)

    rows = feed.take_rows()
    assert len(rows) == 1
    assert rows[0].power_dbfs.size == RF_SPECTRUM_FFT_SIZE
    assert rows[0].centre == STATION.centre
    assert feed.take_audio()[0] == 7


def test_a_slow_redraw_loses_no_waterfall_rows() -> None:
    """The whole reason rows are queued: ten seconds of axis, ten seconds of rows.

    Three blocks arrive before the GUI gets a turn, which is what a frame that
    overran looks like. All three must still be there, oldest first.
    """
    feed = ScopeFeed(row_capacity=16)

    for block in range(3):
        feed.publish(iq_block(0.1 * (block + 1)), audio_block(block), STATION)

    rows = feed.take_rows()

    assert len(rows) == 3
    peaks = [float(row.power_dbfs.max()) for row in rows]
    assert peaks == sorted(peaks)  # oldest first: the blocks got louder in order


def test_a_slow_redraw_keeps_only_the_newest_audio_frame() -> None:
    """The opposite policy, for the opposite reason: a stale waveform is useless."""
    feed = ScopeFeed(row_capacity=16)

    for block in range(3):
        feed.publish(iq_block(), audio_block(block), STATION)

    assert feed.take_audio()[0] == 2  # the last one published, not the first


def test_the_audio_array_handed_over_is_the_one_that_was_played() -> None:
    """No copy: the scope must show the very samples that went to the speakers."""
    feed = ScopeFeed(row_capacity=4)
    played = audio_block(3)

    feed.publish(iq_block(), played, STATION)

    assert feed.take_audio() is played


def test_taking_rows_empties_the_queue() -> None:
    feed = ScopeFeed(row_capacity=4)
    feed.publish(iq_block(), audio_block(1), STATION)

    feed.take_rows()

    assert feed.take_rows() == []


def test_the_queue_is_bounded_so_a_stalled_window_cannot_grow_it_forever() -> None:
    """A window the user never looks at must not accumulate megabytes of spectra.

    Dropping the oldest is right here and costs nothing real: rows older than the
    history could only scroll straight off the picture anyway.
    """
    feed = ScopeFeed(row_capacity=3)

    for block in range(10):
        feed.publish(iq_block(0.01 * (block + 1)), audio_block(block), STATION)

    rows = feed.take_rows()

    assert len(rows) == 3
    peaks = [float(row.power_dbfs.max()) for row in rows]
    assert peaks == sorted(peaks)  # the three newest, still oldest-first


def test_each_row_remembers_the_centre_it_was_measured_on() -> None:
    """A retune mid-queue must not relabel the rows captured before it."""
    feed = ScopeFeed(row_capacity=8)

    feed.publish(iq_block(), audio_block(0), STATION)
    feed.publish(iq_block(), audio_block(1), OTHER_STATION)

    assert [row.centre for row in feed.take_rows()] == [
        STATION.centre,
        OTHER_STATION.centre,
    ]


def test_a_row_carries_a_centre_rather_than_a_station() -> None:
    """So the waterfall never inherits the FM band's limits. See `tuning.Centre`."""
    feed = ScopeFeed(row_capacity=4)
    feed.publish(iq_block(), audio_block(0), STATION)

    (row,) = feed.take_rows()

    assert isinstance(row, SpectrumRow)
    assert not hasattr(row.centre, "tick")


def test_publishing_is_what_costs_the_rf_transform_not_drawing() -> None:
    """The row exists whether or not a frame is ever drawn for it.

    If the transform happened at draw time, a row that was never drawn would
    never have been measured -- which is the dropped-row bug by another route.
    """
    feed = ScopeFeed(row_capacity=4)

    feed.publish(iq_block(), audio_block(0), STATION)

    (row,) = feed.take_rows()
    assert np.all(np.isfinite(row.power_dbfs))  # already transformed, not deferred
