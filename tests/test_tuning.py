"""The one module that converts a station between representations.

Three of these were claims in the project notes that nothing actually checked:
that the conversion is exact for every tick in the band, that 88.2 MHz lands on
88,200,000 Hz rather than a hair below it, and that the slider cannot drift off
the 100 kHz raster.
"""

from __future__ import annotations

import pytest

from tuning import (
    FM_BAND_MAX_HZ,
    FM_BAND_MIN_HZ,
    TUNING_STEP_HZ,
    Station,
    StationOutOfBandError,
    TuningDial,
    max_tick,
    min_tick,
)

ALL_TICKS = range(875, 1081)  # 87.5 to 108.0 MHz inclusive


def test_the_band_is_the_206_ticks_the_notes_claim() -> None:
    assert (min_tick(), max_tick()) == (875, 1080)
    assert len(ALL_TICKS) == 206


@pytest.mark.parametrize("tick", ALL_TICKS)
def test_every_tick_in_the_band_round_trips_exactly(tick: int) -> None:
    """The claim "verified exact for all 206 ticks", now actually verified."""
    station = Station.from_tick(tick)
    assert station.hz == tick * TUNING_STEP_HZ
    assert station.tick == tick
    assert Station.from_mhz(station.mhz) == station


def test_the_default_station_lands_on_a_whole_hertz() -> None:
    assert Station.from_mhz(88.2).hz == 88_200_000


@pytest.mark.parametrize("tick", ALL_TICKS)
def test_the_raster_is_exact_even_under_truncation(tick: int) -> None:
    """Every station on the 100 kHz raster is exactly representable as a double.

    So the "truncating is how a tuner ends up 1 Hz low" hazard does *not* arise
    for any real station -- `88.2 * 1e6` is exactly 88200000.0, not
    88200000.00000001 as the project notes used to claim.
    """
    product = (tick / 10) * 1e6
    assert int(product) == round(product) == tick * TUNING_STEP_HZ


def test_rounding_still_earns_its_place_off_the_raster() -> None:
    """Where the hazard is real: an arbitrary frequency, not a station.

    Truncation loses a hertz for about half of all in-band floats, which is why
    `from_mhz` rounds. It costs nothing and it is right for any input.
    """
    off_raster_mhz = 104.8106479562635
    assert int(off_raster_mhz * 1e6) == 104_810_647  # a hertz low
    assert Station.from_mhz(off_raster_mhz).hz == 104_810_648


@pytest.mark.parametrize("station_mhz", [87.5, 88.2, 100.0, 101.3, 108.0])
def test_megahertz_round_trips_through_hertz(station_mhz: float) -> None:
    assert Station.from_mhz(station_mhz).mhz == pytest.approx(station_mhz)


def test_a_station_off_the_raster_is_tuned_exactly_not_snapped() -> None:
    """Hertz is canonical, so a hand-typed frequency is not quietly moved."""
    station = Station.from_mhz(88.25)
    assert station.hz == 88_250_000
    assert station.tick in (882, 883)  # nearest slider position, for display only


@pytest.mark.parametrize("station_mhz", [87.4, 108.1, 0.0, 500.0, 162.4])
def test_outside_the_broadcast_band_is_refused(station_mhz: float) -> None:
    with pytest.raises(StationOutOfBandError, match="outside the broadcast FM band"):
        Station.from_mhz(station_mhz)


@pytest.mark.parametrize("edge_hz", [FM_BAND_MIN_HZ, FM_BAND_MAX_HZ])
def test_both_edges_of_the_band_are_inside_it(edge_hz: int) -> None:
    assert Station(edge_hz).hz == edge_hz


@pytest.mark.parametrize(
    ("station_mhz", "expected"),
    [(88.2, "88.2 MHz"), (108.0, "108.0 MHz"), (87.5, "87.5 MHz"), (100.0, "100.0 MHz")],
)
def test_a_station_on_the_raster_reads_with_one_decimal(
    station_mhz: float, expected: str
) -> None:
    assert Station.from_mhz(station_mhz).label == expected


def test_a_station_off_the_raster_shows_the_decimal_it_needs() -> None:
    """Better an unusual-looking label than one that misreports the frequency."""
    assert Station.from_mhz(88.25).label == "88.25 MHz"


def test_stepping_moves_one_raster_position() -> None:
    assert Station.from_mhz(88.2).stepped(1) == Station.from_mhz(88.3)
    assert Station.from_mhz(88.2).stepped(-1) == Station.from_mhz(88.1)


def test_stepping_off_the_top_of_the_band_stays_put() -> None:
    """Clamping is what makes a key press at the edge a no-op downstream."""
    top = Station.from_tick(max_tick())
    assert top.stepped(1) == top


def test_stepping_off_the_bottom_of_the_band_stays_put() -> None:
    bottom = Station.from_tick(min_tick())
    assert bottom.stepped(-1) == bottom


def test_a_station_is_frozen() -> None:
    """Immutable, so one cannot be changed underneath the thread holding it."""
    with pytest.raises(Exception):
        Station.from_mhz(88.2).hz = 1  # type: ignore[misc]


# --- TuningDial: the slider's behaviour, with no slider ----------------------
#
# All of this used to sit inside AudioScope below a pyplot.subplots() call, so
# none of it could be asserted without opening a real window.


def test_a_fresh_selection_is_handed_over() -> None:
    dial = TuningDial(Station.from_mhz(88.2))

    assert dial.select(Station.from_mhz(101.3).tick) == Station.from_mhz(101.3)
    assert dial.applied == Station.from_mhz(101.3)


def test_reselecting_the_station_already_playing_does_nothing() -> None:
    """A retune discards two blocks and resets every filter -- not for free."""
    dial = TuningDial(Station.from_mhz(88.2))

    assert dial.select(Station.from_mhz(88.2).tick) is None
    assert dial.applied == Station.from_mhz(88.2)


def test_dragging_away_and_back_does_nothing() -> None:
    """The handle returning to where it started is not a station change."""
    dial = TuningDial(Station.from_mhz(88.2))
    start_tick = Station.from_mhz(88.2).tick

    assert dial.select(start_tick + 7) is not None  # dragged off and released
    assert dial.select(start_tick) is not None  # dragged back and released
    assert dial.select(start_tick) is None  # released again, unmoved
    assert dial.applied == Station.from_mhz(88.2)


def test_an_arrow_key_moves_one_raster_position() -> None:
    dial = TuningDial(Station.from_mhz(88.2))
    tick = Station.from_mhz(88.2).tick

    assert dial.step(tick, 1) == Station.from_mhz(88.3)
    assert dial.step(dial.applied.tick, -1) == Station.from_mhz(88.2)


def test_an_arrow_key_at_the_top_of_the_band_does_nothing() -> None:
    """Clamped by Station.stepped, then suppressed as an unchanged selection."""
    top = Station.from_tick(max_tick())
    dial = TuningDial(top)

    assert dial.step(top.tick, 1) is None
    assert dial.applied == top


def test_an_arrow_key_at_the_bottom_of_the_band_does_nothing() -> None:
    bottom = Station.from_tick(min_tick())
    dial = TuningDial(bottom)

    assert dial.step(bottom.tick, -1) is None
    assert dial.applied == bottom


def test_applied_only_advances_when_a_station_was_handed_over() -> None:
    """The invariant tying the return value to the recorded state."""
    dial = TuningDial(Station.from_mhz(88.2))

    for tick in (882, 882, 900, 900, 1080, 875):
        before = dial.applied
        handed_over = dial.select(tick)
        if handed_over is None:
            assert dial.applied == before
        else:
            assert dial.applied == handed_over != before
