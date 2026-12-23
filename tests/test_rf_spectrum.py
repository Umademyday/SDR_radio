"""The RF spectrum the waterfall draws: its calibration, its axis, its history.

Everything here runs with no dongle and no window, which is the point of keeping
`rf_spectrum` free of matplotlib. Two classes of mistake are what these tests
exist for:

* **A spectrum that is right but drawn in the wrong place.** Getting `fftshift`
  backwards mirrors the whole picture, so a station 400 kHz above the tuner
  appears 400 kHz below it. Nothing about that looks wrong on screen -- there
  really is a stripe, and it really is 400 kHz away.
* **A history that outlives the frequency axis it was captured under.** After a
  retune, old rows describe a different stretch of the band entirely.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from conftest import CU8_AMPLITUDE
from fm_dsp import CAPTURE_SAMPLE_RATE_HZ, CU8_ZERO_LEVEL, cu8_bytes_to_iq
from play_fm import READ_BLOCK_SAMPLES
from rf_spectrum import (
    RF_SPECTRUM_FFT_SIZE,
    WATERFALL_CEILING_DBFS,
    WATERFALL_FLOOR_DBFS,
    WATERFALL_HISTORY_S,
    WaterfallHistory,
    bin_frequencies_hz,
    span_edges_mhz,
    waterfall_row_count,
    welch_power_dbfs,
)
from tuning import HZ_PER_MHZ, Station

STATION = Station.from_mhz(88.2)
OTHER_STATION = Station.from_mhz(101.3)
CENTRE = STATION.centre
OTHER_CENTRE = OTHER_STATION.centre

BLOCK_SEGMENTS = READ_BLOCK_SAMPLES // RF_SPECTRUM_FFT_SIZE  # 72 at the shipped sizes
BIN_WIDTH_HZ = CAPTURE_SAMPLE_RATE_HZ / RF_SPECTRUM_FFT_SIZE  # 1,757.8 Hz


def complex_tone(offset_hz: float, amplitude: float = 1.0) -> np.ndarray:
    """One full block of a steady complex carrier `offset_hz` from the tuner.

    The simplest possible station: no modulation, so all of its power lands in
    a single bin and the dBFS reading is exact.
    """
    sample_index = np.arange(READ_BLOCK_SAMPLES)
    turns = offset_hz * sample_index / CAPTURE_SAMPLE_RATE_HZ
    return amplitude * np.exp(2j * np.pi * turns)


def bin_index_at(offset_hz: float) -> int:
    """Which bin of the drawn spectrum covers an offset from the tuner."""
    offsets_hz = bin_frequencies_hz(0.0)
    return int(np.argmin(np.abs(offsets_hz - offset_hz)))


# --- the dBFS calibration ----------------------------------------------------


def test_a_full_scale_carrier_reads_zero_dbfs() -> None:
    """The anchor the whole colour scale hangs off."""
    spectrum = welch_power_dbfs(complex_tone(offset_hz=0.0, amplitude=1.0))

    assert spectrum[bin_index_at(0.0)] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    "amplitude, expected_dbfs",
    [(1.0, 0.0), (0.5, -6.021), (0.25, -12.042), (0.1, -20.0)],
)
def test_amplitude_maps_to_twenty_log_ten(amplitude: float, expected_dbfs: float) -> None:
    """Halving a carrier must cost exactly 6.021 dB, at any level."""
    spectrum = welch_power_dbfs(complex_tone(offset_hz=0.0, amplitude=amplitude))

    assert spectrum[bin_index_at(0.0)] == pytest.approx(expected_dbfs, abs=1e-3)


def test_dc_is_not_halved_the_way_the_audio_spectrum_halves_it() -> None:
    """The correction a complex spectrum must *not* make.

    `audio_scope.amplitude_spectrum_dbfs` doubles every bin to fold in the
    negative frequencies a real signal hides there, then un-doubles DC and
    Nyquist, which have no twin. A complex spectrum is genuinely two-sided:
    positive and negative frequencies are separate bins, nothing is folded, and
    DC is an ordinary bin. Applying the audio correction here would read a
    half-scale carrier at DC as 0 dBFS instead of -6.
    """
    spectrum = welch_power_dbfs(complex_tone(offset_hz=0.0, amplitude=0.5))

    assert spectrum[bin_index_at(0.0)] == pytest.approx(-6.021, abs=1e-3)


def test_a_carriers_power_stays_inside_a_three_bin_main_lobe() -> None:
    """How wide one carrier draws, which decides how wide a *station* draws.

    A Hann window's response is 1 at the bin a steady carrier sits in, exactly
    0.5 at each immediate neighbour and a null two bins out -- so a single
    carrier is three bins wide, not one, and everything past that is 78 dB down.
    Worth pinning: this three-bin smear is the floor on how finely two adjacent
    transmitters can be told apart, and 3 bins is 5.3 kHz against the 100 kHz
    raster, so it is nowhere near being the limit in practice.
    """
    offset_hz = 10 * BIN_WIDTH_HZ  # exactly on a bin centre
    spectrum = welch_power_dbfs(complex_tone(offset_hz, amplitude=1.0))
    occupied = bin_index_at(offset_hz)

    assert spectrum[occupied] == pytest.approx(0.0, abs=1e-9)
    assert spectrum[occupied - 1] == pytest.approx(-6.02, abs=0.02)  # the 0.5 shoulder
    assert spectrum[occupied + 1] == pytest.approx(-6.02, abs=0.02)

    beyond_the_lobe = np.delete(spectrum, range(occupied - 2, occupied + 3))
    assert beyond_the_lobe.max() < -75.0


# --- where a station appears -------------------------------------------------


def test_a_station_above_the_tuner_appears_to_its_right() -> None:
    """The mirror-image bug: `fftshift` applied the wrong way round.

    Both halves of this matter. A spectrum that is correct but mirrored still
    shows a stripe 400 kHz from centre, so only the *side* gives it away.
    """
    above = welch_power_dbfs(complex_tone(offset_hz=+400_000.0))
    below = welch_power_dbfs(complex_tone(offset_hz=-400_000.0))
    centre = RF_SPECTRUM_FFT_SIZE // 2

    assert int(np.argmax(above)) > centre
    assert int(np.argmax(below)) < centre


def test_the_peak_bin_is_the_frequency_the_axis_claims_it_is() -> None:
    """The spectrum and the frequency axis must agree, or the picture lies.

    This is the check that makes a frequency read off the waterfall trustworthy:
    the bin the carrier lands in is the bin the axis labels with the carrier's
    actual frequency, in absolute MHz.
    """
    offset_hz = -317 * BIN_WIDTH_HZ
    spectrum = welch_power_dbfs(complex_tone(offset_hz))

    peak_hz = bin_frequencies_hz(CENTRE.hz)[int(np.argmax(spectrum))]

    assert peak_hz == pytest.approx(STATION.hz + offset_hz, abs=BIN_WIDTH_HZ / 2)


def test_the_spectrum_runs_from_lowest_frequency_to_highest() -> None:
    frequencies_hz = bin_frequencies_hz(CENTRE.hz)

    assert frequencies_hz.size == RF_SPECTRUM_FFT_SIZE
    assert np.all(np.diff(frequencies_hz) > 0)
    assert frequencies_hz[0] == pytest.approx(CENTRE.hz - CAPTURE_SAMPLE_RATE_HZ / 2)


def test_the_span_is_exactly_the_whole_capture_bandwidth() -> None:
    """1.8 MHz wide, which is 18 positions on the 100 kHz raster."""
    low_mhz, high_mhz = span_edges_mhz(CENTRE)

    assert high_mhz - low_mhz == pytest.approx(CAPTURE_SAMPLE_RATE_HZ / HZ_PER_MHZ)


def test_the_centre_lands_exactly_on_a_bin() -> None:
    """What actually has to be true: the tuned station is measured, not straddled."""
    assert bin_frequencies_hz(CENTRE.hz)[RF_SPECTRUM_FFT_SIZE // 2] == CENTRE.hz


def test_the_span_reaches_half_a_bin_further_down_than_up() -> None:
    """An even-length complex FFT has a bin at -fs/2 and none at +fs/2.

    So the span is not quite symmetric about the Centre: its midpoint sits half
    a bin -- 879 Hz -- low. Asserted rather than left to be rediscovered, since
    the obvious expectation is that the midpoint *is* the Centre.
    """
    low_mhz, high_mhz = span_edges_mhz(CENTRE)
    midpoint_hz = (low_mhz + high_mhz) / 2 * HZ_PER_MHZ

    assert CENTRE.hz - midpoint_hz == pytest.approx(BIN_WIDTH_HZ / 2)
    assert BIN_WIDTH_HZ / 2 == pytest.approx(878.9, abs=0.1)


def test_the_edges_are_half_a_bin_outside_the_outermost_bin_centres() -> None:
    """An image pixel covers a whole bin, so `extent` wants edges, not centres."""
    low_mhz, high_mhz = span_edges_mhz(CENTRE)
    frequencies_hz = bin_frequencies_hz(CENTRE.hz)

    assert frequencies_hz[0] - low_mhz * HZ_PER_MHZ == pytest.approx(BIN_WIDTH_HZ / 2)
    assert high_mhz * HZ_PER_MHZ - frequencies_hz[-1] == pytest.approx(BIN_WIDTH_HZ / 2)


# --- three stations at once, through the real 8-bit path ---------------------


def multi_station_capture(offsets_hz: dict[float, float]) -> np.ndarray:
    """Several modulated FM carriers at once, quantised exactly as rtl_sdr would.

    `offsets_hz` maps an offset from the tuner to that station's amplitude. Each
    carrier is modulated by a 1 kHz tone at 50 kHz deviation, so it occupies the
    ~100 kHz a real broadcast station does rather than a single bin -- and the
    whole sum goes through unsigned 8-bit and back, because the RTL2832U's ADC
    is 8-bit and a waterfall that only works on floating-point input would not
    be a waterfall of anything real.
    """
    sample_index = np.arange(READ_BLOCK_SAMPLES)
    seconds = sample_index / CAPTURE_SAMPLE_RATE_HZ
    tone = np.sin(2.0 * np.pi * 1_000.0 * seconds)
    deviation_phase_rad = (
        2.0 * np.pi * 50_000.0 * np.cumsum(tone) / CAPTURE_SAMPLE_RATE_HZ
    )

    air = np.zeros(READ_BLOCK_SAMPLES, dtype=np.complex128)
    for offset_hz, amplitude in offsets_hz.items():
        carrier_phase_rad = 2.0 * np.pi * offset_hz * seconds
        air += amplitude * np.exp(1j * (carrier_phase_rad + deviation_phase_rad))

    interleaved = np.empty(2 * READ_BLOCK_SAMPLES)
    interleaved[0::2] = air.real
    interleaved[1::2] = air.imag
    quantised = np.round(CU8_ZERO_LEVEL + CU8_AMPLITUDE * interleaved)
    return cu8_bytes_to_iq(quantised.clip(0, 255).astype(np.uint8))


def mean_power_dbfs(spectrum_dbfs: np.ndarray) -> float:
    """Average a dB spectrum the way power averages, not the way logarithms do."""
    return float(10.0 * np.log10(np.mean(10.0 ** (spectrum_dbfs / 10.0))))


def mean_power_dbfs_near(spectrum: np.ndarray, offset_hz: float) -> float:
    """Average power across the ~100 kHz a broadcast channel occupies.

    A single bin is the wrong thing to measure: an FM carrier at 50 kHz
    deviation spreads its power across its whole channel and the centre bin is
    not reliably its strongest.
    """
    channel = slice(bin_index_at(offset_hz - 60_000.0), bin_index_at(offset_hz + 60_000.0))
    return float(np.mean(spectrum[channel]))


def test_three_stations_show_up_where_they_were_transmitted() -> None:
    """The whole feature, with a known answer: see where the stations are."""
    transmitted = {-500_000.0: 0.40, 0.0: 0.20, +300_000.0: 0.08}

    spectrum = welch_power_dbfs(multi_station_capture(transmitted))

    quiet_dbfs = mean_power_dbfs_near(spectrum, +800_000.0)  # nothing transmitted there
    for offset_hz in transmitted:
        assert mean_power_dbfs_near(spectrum, offset_hz) > quiet_dbfs + 20.0


def test_a_louder_station_draws_a_brighter_stripe() -> None:
    """Colour has to track power monotonically or the picture is decoration."""
    transmitted = {-500_000.0: 0.40, 0.0: 0.20, +300_000.0: 0.08}

    spectrum = welch_power_dbfs(multi_station_capture(transmitted))
    measured = [mean_power_dbfs_near(spectrum, offset) for offset in transmitted]

    assert measured == sorted(measured, reverse=True)  # as the amplitudes are


def test_empty_spectrum_reads_near_the_bottom_of_the_colour_scale() -> None:
    """Where the 8-bit noise floor lands on the colour ramp, which is the picture.

    The floor must sit *inside* the scale and near its bottom. Below the floor
    and every empty bin clips to the same black, taking the texture of the noise
    with it; too far up and the stations have nowhere left to stand out.

    The measured quantisation floor is about -78 dBFS, roughly 12 dB above
    `WATERFALL_FLOOR_DBFS` -- an empty band draws as a dark wash rather than as
    pure black, which is what it should look like.
    """
    spectrum = welch_power_dbfs(multi_station_capture({0.0: 0.20}))
    empty_dbfs = mean_power_dbfs_near(spectrum, +800_000.0)
    scale_depth_db = WATERFALL_CEILING_DBFS - WATERFALL_FLOOR_DBFS

    assert WATERFALL_FLOOR_DBFS < empty_dbfs < WATERFALL_CEILING_DBFS
    assert (empty_dbfs - WATERFALL_FLOOR_DBFS) / scale_depth_db < 0.25


def test_the_strongest_station_fits_under_the_colour_ceiling() -> None:
    """The ceiling moved to -25 dBFS because a strong station measured -27.

    Clipping here would not look like an error -- every strong station would
    simply read the same maximum brightness and stop being comparable.
    """
    spectrum = welch_power_dbfs(multi_station_capture({0.0: 0.40}))

    assert mean_power_dbfs_near(spectrum, 0.0) < WATERFALL_CEILING_DBFS


# --- averaging, and the things that must not blow up -------------------------


def test_averaging_whole_segments_flattens_the_noise_floor() -> None:
    """Why Welch's method and not one transform of the first 1,024 samples.

    Averaging 72 estimates cannot change the level of the floor, only how much
    each bin wobbles about it -- which is exactly what decides whether a weak
    station is visible or lost in the grass.
    """
    noise = (
        np.random.default_rng(20_261_223).standard_normal(READ_BLOCK_SAMPLES)
        + 1j * np.random.default_rng(7).standard_normal(READ_BLOCK_SAMPLES)
    ) * 0.01

    averaged = welch_power_dbfs(noise)
    single = welch_power_dbfs(noise[:RF_SPECTRUM_FFT_SIZE])

    assert averaged.std() < single.std() / 3.0  # measured: 0.54 dB against 5.68

    # The *level* must be untouched -- but only in the power domain. Averaging
    # dB values is averaging logarithms, and by Jensen's inequality a noisy
    # spectrum's mean-of-logs sits below an averaged one's: these two differ by
    # 2.7 dB that way round, and by 0.16 dB once converted back to power. The
    # second number is the one that means "the floor did not move".
    assert mean_power_dbfs(averaged) == pytest.approx(mean_power_dbfs(single), abs=1.0)


def test_the_block_is_cut_into_whole_segments_and_the_remainder_ignored() -> None:
    """73,728 samples is exactly 72 segments; an odd tail must not shift a bin."""
    assert READ_BLOCK_SAMPLES == BLOCK_SEGMENTS * RF_SPECTRUM_FFT_SIZE

    tone = complex_tone(offset_hz=10 * BIN_WIDTH_HZ)
    with_tail = np.concatenate((tone, tone[:17]))

    assert np.allclose(welch_power_dbfs(with_tail), welch_power_dbfs(tone))


def test_a_block_too_short_for_one_segment_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="cannot fill one"):
        welch_power_dbfs(np.zeros(RF_SPECTRUM_FFT_SIZE - 1, dtype=np.complex128))


def test_digital_silence_is_floored_rather_than_logged_as_zero() -> None:
    """No RuntimeWarning, and a finite number: the same rule as the audio spectrum."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spectrum = welch_power_dbfs(np.zeros(READ_BLOCK_SAMPLES, dtype=np.complex128))

    assert np.all(np.isfinite(spectrum))
    assert np.all(spectrum < WATERFALL_FLOOR_DBFS)


# --- the rolling history -----------------------------------------------------


def test_a_fresh_history_is_empty_spectrum_at_the_colour_floor() -> None:
    history = WaterfallHistory(bin_count=RF_SPECTRUM_FFT_SIZE, row_count=8)

    assert history.rows.shape == (8, RF_SPECTRUM_FFT_SIZE)
    assert np.all(history.rows == WATERFALL_FLOOR_DBFS)
    assert history.centre is None


def test_ten_seconds_of_history_is_two_hundred_and_forty_four_blocks() -> None:
    """The depth is stated in seconds, so the row count has to be derived."""
    row_duration_s = 2_048 / 50_000  # one block of audio at the shipped sizes

    assert WATERFALL_HISTORY_S == 10.0
    assert waterfall_row_count(row_duration_s) == 244
    assert waterfall_row_count(row_duration_s) * row_duration_s == pytest.approx(10.0, abs=0.01)


def test_the_newest_row_arrives_at_the_bottom_and_the_oldest_falls_off_the_top() -> None:
    """`origin="upper"` draws row 0 at the top, so row 0 must be the *oldest*.

    Get this backwards and the picture still scrolls, just the wrong way: new
    signals appear at the far edge and march towards the live one.
    """
    history = WaterfallHistory(bin_count=4, row_count=3)

    for level in (-70.0, -60.0, -50.0, -40.0):
        history.add(np.full(4, level), CENTRE)

    assert [row[0] for row in history.rows] == [-60.0, -50.0, -40.0]


def test_a_retune_clears_the_history_instead_of_relabelling_it() -> None:
    """Old rows measured another 1.8 MHz of spectrum; the axis moved under them."""
    history = WaterfallHistory(bin_count=4, row_count=3)
    history.add(np.full(4, -40.0), CENTRE)
    history.add(np.full(4, -41.0), CENTRE)

    history.add(np.full(4, -42.0), OTHER_CENTRE)

    assert history.centre == OTHER_CENTRE
    assert history.rows[-1][0] == -42.0  # the new row is the live edge
    assert np.all(history.rows[:-1] == WATERFALL_FLOOR_DBFS)  # nothing of 88.2 left


def test_rows_from_the_same_centre_are_kept() -> None:
    """The clear must be triggered by a *change*, not by every block."""
    history = WaterfallHistory(bin_count=4, row_count=3)

    for level in (-40.0, -41.0):
        history.add(np.full(4, level), CENTRE)

    assert history.rows[-2][0] == -40.0  # the first row survived the second


def test_a_centre_is_compared_by_frequency_not_by_identity() -> None:
    """Two blocks of the same station must not keep clearing each other."""
    history = WaterfallHistory(bin_count=4, row_count=3)

    history.add(np.full(4, -40.0), Station.from_mhz(88.2).centre)
    history.add(np.full(4, -41.0), Station.from_mhz(88.2).centre)  # a separate object

    assert history.rows[-2][0] == -40.0


def test_a_spectrum_of_the_wrong_width_is_refused() -> None:
    history = WaterfallHistory(bin_count=4, row_count=3)

    with pytest.raises(ValueError, match="does not fit"):
        history.add(np.full(5, -40.0), CENTRE)


def test_the_history_stays_float32_so_the_image_stays_cheap_to_recolour() -> None:
    history = WaterfallHistory(bin_count=4, row_count=3)

    history.add(np.full(4, -40.0, dtype=np.float64), CENTRE)

    assert history.rows.dtype == np.float32
