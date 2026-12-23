"""The waterfall's wiring inside the window, headless.

Most of the waterfall is pure and tested in `test_rf_spectrum.py`. What is left
here is the part that can only be wrong once a figure exists: keeping the
frequency axis, the centre marker and the stored rows describing the *same*
stretch of spectrum. A retune changes all three, and any one of them lagging
draws a confident picture of a band that is not there.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # no window is ever shown; nothing here needs a display

import numpy as np
import pytest
from matplotlib import pyplot

from audio_scope import AudioScope, ScopeFeed
from play_fm import AUDIO_SAMPLES_PER_BLOCK, LIVE_AUDIO_SAMPLE_RATE_HZ, READ_BLOCK_SAMPLES
from rf_spectrum import WATERFALL_FLOOR_DBFS, span_edges_mhz, waterfall_row_count
from tuning import Station

STATION = Station.from_mhz(88.2)
OTHER_STATION = Station.from_mhz(96.7)
ROW_COUNT = waterfall_row_count(AUDIO_SAMPLES_PER_BLOCK / LIVE_AUDIO_SAMPLE_RATE_HZ)


@pytest.fixture
def scope():
    from play_fm import StopRequest

    feed = ScopeFeed(row_capacity=ROW_COUNT)
    window = AudioScope(
        LIVE_AUDIO_SAMPLE_RATE_HZ,
        AUDIO_SAMPLES_PER_BLOCK,
        STATION,
        feed,
        StopRequest(),
        on_tune=lambda station: None,
    )
    yield window, feed
    pyplot.close(window._figure)


def carrier(offset_hz: float) -> np.ndarray:
    """A steady carrier offset from the tuner, as one block of I/Q."""
    turns = offset_hz * np.arange(READ_BLOCK_SAMPLES) / 1_800_000
    return (0.5 * np.exp(2j * np.pi * turns)).astype(np.complex64)


def audio() -> np.ndarray:
    return np.zeros(AUDIO_SAMPLES_PER_BLOCK, dtype=np.int16)


def drawn_span_mhz(scope) -> tuple[float, float]:
    left, right, _, _ = scope._waterfall_image.get_extent()
    return (left, right)


def test_the_axis_starts_on_the_station_that_was_tuned(scope) -> None:
    window, _ = scope

    assert drawn_span_mhz(window) == span_edges_mhz(STATION.centre)
    assert window._centre_marker.get_xdata()[0] == STATION.mhz


def test_a_retune_moves_the_axis_the_marker_and_clears_the_picture(scope) -> None:
    """All three together, or the picture lies about where a station is."""
    window, feed = scope
    for _ in range(5):
        feed.publish(carrier(300_000.0), audio(), STATION)
    window._redraw_if_new_block()
    assert np.any(window._waterfall.rows > WATERFALL_FLOOR_DBFS)  # something was drawn

    feed.publish(carrier(300_000.0), audio(), OTHER_STATION)
    window._redraw_if_new_block()

    assert drawn_span_mhz(window) == span_edges_mhz(OTHER_STATION.centre)
    assert window._centre_marker.get_xdata()[0] == OTHER_STATION.mhz
    # Only the one row captured on the new station survives the clear.
    assert np.all(window._waterfall.rows[:-1] == WATERFALL_FLOOR_DBFS)


def test_rows_from_before_a_retune_are_never_drawn_under_the_new_axis(scope) -> None:
    """The specific lie: an old station redrawn hundreds of kHz from the truth.

    Both stations are fed a carrier 300 kHz above their own centre, so the two
    rows differ only in which absolute frequency that is. If the old row
    survived, the picture would show a transmitter at 88.5 MHz that is not
    there.
    """
    window, feed = scope
    feed.publish(carrier(300_000.0), audio(), STATION)
    window._redraw_if_new_block()

    feed.publish(carrier(300_000.0), audio(), OTHER_STATION)
    window._redraw_if_new_block()

    assert window._waterfall.centre == OTHER_STATION.centre
    assert np.count_nonzero(window._waterfall.rows.max(axis=1) > -70.0) == 1


def test_a_redraw_that_missed_frames_advances_by_every_row(scope) -> None:
    """Six blocks arrive, one redraw happens: the picture still moves six rows.

    The dropped-row bug would show exactly two of these -- the newest audio and
    one row -- and nothing on screen would say the other five were lost.
    """
    window, feed = scope
    for _ in range(6):
        feed.publish(carrier(300_000.0), audio(), STATION)

    window._redraw_if_new_block()

    live_rows = int(np.count_nonzero(window._waterfall.rows.max(axis=1) > -70.0))
    assert live_rows == 6


def test_the_picture_holds_exactly_ten_seconds_of_rows(scope) -> None:
    """More rows than the history can hold must scroll off, not pile up.

    Published in batches purely for speed: a redraw under the headless backend
    renders the whole figure, so one per row would make this test alone take
    longer than the rest of the suite put together. The batches stay well
    inside the feed's capacity, so nothing is dropped before it is drawn.
    """
    window, feed = scope
    batch_size = 20

    for _ in range(0, ROW_COUNT + batch_size, batch_size):
        for _ in range(batch_size):
            feed.publish(carrier(300_000.0), audio(), STATION)
        window._redraw_if_new_block()

    assert window._waterfall.rows.shape[0] == ROW_COUNT
    assert np.all(window._waterfall.rows.max(axis=1) > -70.0)  # every row is live


def test_an_audio_only_tick_does_not_scroll_the_waterfall(scope) -> None:
    """Rows and audio are taken independently; neither may fabricate the other."""
    window, feed = scope
    feed.publish(carrier(300_000.0), audio(), STATION)
    window._redraw_if_new_block()
    before = window._waterfall.rows.copy()

    window._redraw_if_new_block()  # nothing new published

    assert np.array_equal(window._waterfall.rows, before)
