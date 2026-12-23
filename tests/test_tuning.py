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
    TUNER_MAX_HZ,
    TUNER_MIN_HZ,
    TUNING_STEP_HZ,
    Centre,
    CentreOutOfTunerRangeError,
    Station,
    StationOutOfBandError,
    TuningDial,
    max_tick,
    min_tick,
    nearest_station,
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


# --- Centre: where the tuner is parked, which is not the same as a station ---


def test_every_station_in_the_band_is_a_valid_centre() -> None:
    """"Every Station is a Centre" has to hold for all 206 of them, not in prose."""
    assert all(Station.from_tick(tick).centre.hz == tick * TUNING_STEP_HZ
               for tick in ALL_TICKS)


def test_a_centre_reaches_far_outside_the_fm_band() -> None:
    """The point of the type: the waterfall is not limited to broadcast FM.

    2 m amateur, 70 cm amateur and air band are all places the tuner can go and
    the RF waterfall would work unchanged -- only the FM demodulator could not
    make sense of what is there.
    """
    for mhz in (0.5, 24.0, 118.0, 144.0, 446.0, 1_090.0):
        assert Centre(int(mhz * 1_000_000)).mhz == pytest.approx(mhz)


def test_a_centre_past_the_tuner_is_refused_by_name() -> None:
    with pytest.raises(CentreOutOfTunerRangeError, match="outside the tuner"):
        Centre(TUNER_MAX_HZ + 1)
    with pytest.raises(CentreOutOfTunerRangeError):
        Centre(TUNER_MIN_HZ - 1)


def test_the_tuner_range_contains_the_whole_fm_band() -> None:
    """If it did not, some Station would not be a valid Centre."""
    assert TUNER_MIN_HZ < FM_BAND_MIN_HZ and FM_BAND_MAX_HZ < TUNER_MAX_HZ


def test_a_centre_carries_no_tick_because_the_raster_is_an_fm_allocation() -> None:
    """Away from broadcast FM the 100 kHz grid means nothing, so it is absent."""
    assert not hasattr(Centre(446_000_000), "tick")


# --- nearest_station: pointing at a frequency rather than naming one --------


def test_a_click_between_two_stations_snaps_to_the_nearer_one() -> None:
    assert nearest_station(88_240_000).tick == 882
    assert nearest_station(88_260_000).tick == 883


def test_a_click_past_the_end_of_the_band_lands_on_the_edge_station() -> None:
    """The span reaches 900 kHz past the tuner, so near a band edge it overhangs.

    Clamping here is what keeps `StationOutOfBandError` out of a GUI event
    handler, where nothing would be watching for it.
    """
    assert nearest_station(FM_BAND_MAX_HZ + 900_000) == Station.from_tick(max_tick())
    assert nearest_station(FM_BAND_MIN_HZ - 900_000) == Station.from_tick(min_tick())


def test_clicking_the_edge_station_while_tuned_to_it_asks_for_no_retune() -> None:
    """Clamping plus the dial's suppression rule: an overhang click is a no-op."""
    top = Station.from_tick(max_tick())
    dial = TuningDial(top)

    assert dial.select(nearest_station(FM_BAND_MAX_HZ + 900_000).tick) is None


def test_every_frequency_in_the_band_snaps_to_a_station_within_half_a_step() -> None:
    for hz in range(FM_BAND_MIN_HZ, FM_BAND_MAX_HZ, 7_919):  # a prime, to miss the grid
        assert abs(nearest_station(hz).hz - hz) <= TUNING_STEP_HZ // 2


# --- panning the span --------------------------------------------------------


def test_a_half_span_jump_is_nine_raster_steps() -> None:
    """Half of 1.8 MHz, in 100 kHz ticks, so the two halves of a pan overlap."""
    from audio_scope import HALF_SPAN_TICKS, PAN_KEYS

    assert HALF_SPAN_TICKS == 9
    assert PAN_KEYS == {"left": -1, "right": 1, "shift+left": -9, "shift+right": 9}


def test_panning_up_from_mid_band_moves_half_a_span() -> None:
    dial = TuningDial(Station.from_mhz(88.2))

    assert dial.step(882, 9) == Station.from_mhz(89.1)


def test_a_half_span_pan_into_the_band_edge_stops_at_the_edge() -> None:
    """`Station.stepped` clamps, so `audio_scope` needs no bounds check."""
    near_top = Station.from_tick(max_tick() - 3)
    dial = TuningDial(near_top)

    assert dial.step(near_top.tick, 9) == Station.from_tick(max_tick())


def test_a_half_span_pan_at_the_band_edge_suppresses_itself() -> None:
    top = Station.from_tick(max_tick())
    dial = TuningDial(top)

    assert dial.step(top.tick, 9) is None
