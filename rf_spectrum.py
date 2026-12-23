#!/usr/bin/env python3
"""The RF spectrum of the baseband I/Q: what the waterfall is a picture of.

The audio spectrum in `audio_scope` answers "what does this station sound
like". This module answers the other question -- **"what else is on the air
near it"** -- and it has to look at a different signal to do it. The waterfall
is computed from `iq_at_capture_rate`, the complex I/Q straight off the dongle,
*before* the station filter throws the neighbours away:

    1.8 MS/s complex  ->  this module    (the whole +/-900 kHz the tuner sees)
      |  station filter + decimate by 6
    300 kS/s complex  ->  the receiver   (one station, everything else gone)

So the picture spans `CAPTURE_SAMPLE_RATE_HZ` -- 1.8 MHz, or 18 positions on
the 100 kHz raster -- centred on whatever station is tuned. A neighbouring
transmitter 400 kHz up is a bright stripe 400 kHz right of centre.

Nothing here imports matplotlib. The two things that can actually be wrong --
the dBFS calibration and the rolling history's behaviour across a retune -- are
therefore assertable with no window open, which is the same reason `TuningDial`
was lifted out of `audio_scope`.
"""

from __future__ import annotations

import numpy as np

from fm_dsp import CAPTURE_SAMPLE_RATE_HZ
from tuning import HZ_PER_MHZ, Centre

# 1,024 bins across 1.8 MHz is 1,758 Hz each, so the ~200 kHz a broadcast FM
# channel occupies is about 114 bins wide -- far more than enough to see where
# a station is, while keeping the image cheap enough to redraw every block.
RF_SPECTRUM_FFT_SIZE = 1_024

# How far back the picture reaches. Stated in seconds rather than in rows
# because seconds are what a person reads off the time axis: one row is one
# block, so a change to the block size would silently change the depth of the
# history if a row count were hardcoded here. Ten seconds is 244 rows at the
# shipped ~41 ms block.
WATERFALL_HISTORY_S = 10.0

# The colour scale, in dBFS, where 0 dBFS is a complex tone filling the 8-bit
# ADC. Both ends are derived, not guessed:
#
# * **Floor.** 8-bit quantisation noise has variance (1/127.5)**2 / 12 per
#   component, twice that for complex, spread over all 1,024 bins -- about
#   -80 dBFS per bin. A real noise floor sits above it, so -90 leaves headroom
#   without wasting colour on nothing.
# * **Ceiling.** A strong station measures about -27 dBFS averaged across the
#   channel it occupies (`tests/test_rf_spectrum.py` transmits one and checks),
#   so the ceiling sits just above it.
#
# Both were then confirmed against a synthetic 8-bit capture rather than left as
# arithmetic: the quantisation floor came out at -78 dBFS, about 12 dB above the
# colour floor, which is what makes an empty band read as a dark wash rather
# than as pure black. **Neither end has been checked against real RF yet** -- if
# a real station clips the top of the scale or the floor washes out, these two
# constants are the only thing to change.
#
# Fixed for the session rather than auto-ranged, for the same reason the
# oscilloscope's y axis is fixed: a scale that re-fits itself every frame makes
# a strong station and a weak one look identical.
WATERFALL_FLOOR_DBFS = -90.0
WATERFALL_CEILING_DBFS = -25.0

# Signal strength as heat: a perceptually uniform ramp whose lightness rises
# monotonically with power, so a brighter pixel always means a stronger signal.
# Deliberately not a rainbow map like `jet`, whose lightness is not monotonic --
# it invents bands that are not in the data. Shipped with a colourbar, because a
# multi-hue scale is only readable next to its legend.
WATERFALL_COLOUR_MAP = "inferno"

POWER_FLOOR = 1e-24  # -240 dBFS: keeps log10 away from zero on digital silence


def welch_power_dbfs(
    iq_at_capture_rate: np.ndarray, fft_size: int = RF_SPECTRUM_FFT_SIZE
) -> np.ndarray:
    """Averaged power spectrum of one I/Q block, in dBFS, lowest frequency first.

    One 1,024-point transform of a 41 ms block would use 1,024 of its 73,728
    samples and throw the rest away, leaving an estimate so noisy that a weak
    station is indistinguishable from a lucky bin. Instead the block is cut into
    whole 1,024-sample segments -- 72 of them at the shipped block size -- and
    their power spectra are averaged, which is Welch's method. Averaging 72
    estimates divides the variance of the noise floor by 72 without touching the
    level of a real carrier, so stations stand out of a flat floor instead of
    out of grass. The segments do not overlap: with 72 of them there is already
    far more averaging than the picture needs, and overlapping would double the
    cost for a marginal gain.

    Calibrated so a complex exponential of amplitude A sitting on a bin centre
    reads `20*log10(A)`: full scale is 0 dBFS, half scale -6 dBFS. Only one
    correction is needed to get there -- dividing by `sum(window)`, the gain a
    Hann window applies to a steady tone. In particular there is **no factor of
    two and no special case for DC**, unlike the one-sided audio spectrum in
    `audio_scope`: a complex spectrum is already two-sided, so positive and
    negative frequencies are separate bins and nothing is folded onto anything.

    The result is `fftshift`ed, so index 0 is `centre - 900 kHz` and the last
    index is just under `centre + 900 kHz` -- the order `bin_frequencies_hz`
    returns and the order an image wants its columns in.
    """
    segment_count = iq_at_capture_rate.size // fft_size
    if segment_count < 1:
        raise ValueError(
            f"{iq_at_capture_rate.size} I/Q samples cannot fill one "
            f"{fft_size}-point segment: the spectrum needs at least that many."
        )

    whole_segments = iq_at_capture_rate[: segment_count * fft_size]
    segments = whole_segments.reshape(segment_count, fft_size)

    window = np.hanning(fft_size)
    bins = np.fft.fft(segments * window, axis=1)
    mean_power = np.mean(np.abs(bins) ** 2, axis=0) / np.sum(window) ** 2

    return 10.0 * np.log10(np.fft.fftshift(np.maximum(mean_power, POWER_FLOOR)))


def bin_frequencies_hz(
    centre_hz: float, fft_size: int = RF_SPECTRUM_FFT_SIZE
) -> np.ndarray:
    """Absolute frequency of every bin centre, lowest first, to match `welch_power_dbfs`.

    Absolute rather than relative to the tuner: the whole point of the picture
    is to read a real station's frequency off it and then go there, so the axis
    is in the same units as the tuning slider.
    """
    offsets_hz = np.fft.fftshift(
        np.fft.fftfreq(fft_size, 1.0 / CAPTURE_SAMPLE_RATE_HZ)
    )
    return offsets_hz + centre_hz


def span_edges_mhz(
    centre: Centre, fft_size: int = RF_SPECTRUM_FFT_SIZE
) -> tuple[float, float]:
    """The span's outer edges in MHz, for an image's `extent`.

    Edges, not the first and last bin centre: an image pixel covers a whole bin,
    so its outer boundary is half a bin beyond the centre. The span that comes
    back is exactly `CAPTURE_SAMPLE_RATE_HZ` wide.

    One asymmetry is worth knowing about rather than discovering. A complex FFT
    of an even number of points has a bin at exactly `-fs/2` and none at
    `+fs/2`, so the span reaches half a bin further below the tuner than above
    it and its midpoint sits 879 Hz *below* the Centre. The Centre itself still
    lands exactly on a bin (number `fft_size // 2`), which is the part that
    matters; 879 Hz out of 1.8 MHz is a fifth of a pixel on screen.
    """
    half_bin_hz = CAPTURE_SAMPLE_RATE_HZ / (2 * fft_size)
    frequencies_hz = bin_frequencies_hz(centre.hz, fft_size)
    return (
        float(frequencies_hz[0] - half_bin_hz) / HZ_PER_MHZ,
        float(frequencies_hz[-1] + half_bin_hz) / HZ_PER_MHZ,
    )


def waterfall_row_count(row_duration_s: float) -> int:
    """How many rows `WATERFALL_HISTORY_S` of history comes to.

    One row is one block, so the caller passes the block's duration -- which is
    something `audio_scope` can work out from the audio it is handed, without
    importing `play_fm` and creating the cycle `fm_dsp` exists to avoid.
    """
    return int(round(WATERFALL_HISTORY_S / row_duration_s))


class WaterfallHistory:
    """The last `row_count` spectra, oldest first, as an image-shaped array.

    The one piece of state in the waterfall, and the one place it can lie. Each
    row's columns mean "this many hertz from the tuner", so a row captured
    before a retune describes a completely different stretch of spectrum than
    the frequency axis now claims. Carrying those rows across would draw a
    station that is not there, several hundred kilohertz from where it actually
    is -- the kind of quiet wrongness this project would rather crash than ship.
    So **the history is cleared whenever the Centre changes**, and the Centre
    each row belongs to is remembered rather than assumed.

    Rows run oldest first, so with `origin="upper"` the oldest is drawn at the
    top and the newest arrives along the bottom edge: time flows downwards and
    the live end of the picture is the edge nearest the plots below it.
    """

    def __init__(
        self,
        bin_count: int = RF_SPECTRUM_FFT_SIZE,
        row_count: int = 1,
        floor_dbfs: float = WATERFALL_FLOOR_DBFS,
    ) -> None:
        self._bin_count = bin_count
        self._floor_dbfs = floor_dbfs
        # float32 halves the array the GUI re-colours every frame, and a tenth
        # of a dB of precision is already far finer than a pixel can show.
        self._rows = np.full((row_count, bin_count), floor_dbfs, dtype=np.float32)
        self._centre: Centre | None = None

    @property
    def rows(self) -> np.ndarray:
        """Oldest row first: exactly what `AxesImage.set_data` is handed."""
        return self._rows

    @property
    def centre(self) -> Centre | None:
        """The tuner position every stored row was captured on, None until the first."""
        return self._centre

    def add(self, power_dbfs: np.ndarray, centre: Centre) -> None:
        """Push one spectrum on at the bottom, dropping the oldest off the top."""
        if power_dbfs.size != self._bin_count:
            raise ValueError(
                f"a {power_dbfs.size}-bin spectrum does not fit a "
                f"{self._bin_count}-bin waterfall."
            )

        if centre != self._centre:
            self._rows[:] = self._floor_dbfs  # the old rows describe other spectrum
            self._centre = centre

        # Rebuilt rather than shifted in place: `rows[:-1] = rows[1:]` is an
        # assignment between two overlapping views of one array, which is the
        # kind of thing that works until it quietly does not.
        self._rows = np.concatenate(
            (self._rows[1:], power_dbfs.astype(np.float32)[np.newaxis, :])
        )
