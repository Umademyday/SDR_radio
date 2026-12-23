#!/usr/bin/env python3
"""Optional live display for `play_fm.py --scope`: the band, and one station in it.

Imported only when `--scope` is used, so matplotlib stays an optional
dependency: without the flag the receiver never touches this module.

One window, three stacked plots and a tuning slider, reading top to bottom:

* **RF waterfall** -- the 1.8 MHz the tuner can see, scrolling downwards, so
  neighbouring stations are visible as bright stripes either side of centre.
  Click one to tune to it. The picture itself is `rf_spectrum`'s business; this
  module only draws it.
* **Audio waveform** -- the newest 20 ms actually coming out of the speakers.
* **Audio spectrum** -- 0-15 kHz of that same audio.

Two rules shape the design:

* **macOS insists the GUI runs on the main thread.** So `play_fm.main` keeps the
  main thread for `AudioScope.run()` and moves the receive loop to a worker.
* **Plotting must stay out of the audio path.** The receive loop only drops a
  reference into `LatestBlock`; every transform and every redraw happens on the
  GUI timer, once per displayed block.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

import numpy as np
from matplotlib import patheffects, pyplot
from matplotlib.ticker import MultipleLocator
from matplotlib.widgets import Slider

from typing import Callable

from fm_dsp import CAPTURE_SAMPLE_RATE_HZ, INT16_MAX
from rf_spectrum import (
    RF_SPECTRUM_FFT_SIZE,
    WATERFALL_CEILING_DBFS,
    WATERFALL_COLOUR_MAP,
    WATERFALL_FLOOR_DBFS,
    WaterfallHistory,
    span_edges_mhz,
    waterfall_row_count,
    welch_power_dbfs,
)
from tuning import (
    HZ_PER_MHZ,
    TUNING_STEP_HZ,
    Centre,
    Station,
    TuningDial,
    max_tick,
    min_tick,
    nearest_station,
)

SCOPE_WINDOW_S = 0.020  # 20 ms on screen; 1,000 samples at the current 50 kS/s
REDRAW_INTERVAL_MS = 40  # the receiver produces a block every ~41 ms
LINE_WIDTH = 0.8

# --- audio spectrum ---------------------------------------------------------
# 4,096 samples at 50 kS/s is 12.2 Hz per bin. One block only carries 2,048
# samples, so the scope keeps the last two blocks and transforms them together:
# real resolution, rather than the interpolation that zero-padding would give.
SPECTRUM_SAMPLES = 4_096
SPECTRUM_MAX_HZ = 15_000  # the mono audio band; everything above it was filtered out
SPECTRUM_FLOOR_DBFS = -90.0
AMPLITUDE_FLOOR = 1e-12  # keeps log10 away from zero on digital silence

# --- layout -----------------------------------------------------------------
# The waterfall gets twice the height of either audio plot: it is the only one
# with a second axis of real information in it (time), and a 120-row history
# squeezed into one unit of height is a stripe rather than a picture.
FIGURE_SIZE_INCHES = (9.0, 9.0)
PANEL_HEIGHT_RATIOS = (2.0, 1.0, 1.0)
PLOT_AREA_RECT = (0.0, 0.10, 0.90, 1.0)  # room for the slider below, colourbar right
COLOURBAR_GAP = 0.015  # of figure width, between the waterfall and its scale
COLOURBAR_WIDTH = 0.018

# --- waterfall ---------------------------------------------------------------
FREQUENCY_TICK_SPACING_MHZ = 0.2  # nine labelled ticks across the 1.8 MHz span
# The marker sits on the tuned station, which is by definition the brightest
# thing on screen reasonably often -- a plain white line vanished into the top
# of the colour ramp exactly when it was most wanted. A dark stroke around a
# light dash reads against every step of the ramp, and the dash leaves the
# spectrum underneath it visible.
CENTRE_MARKER_COLOUR = "white"
CENTRE_MARKER_OUTLINE = "black"
CENTRE_MARKER_WIDTH = 1.0
CENTRE_MARKER_DASHES = (0.0, (5.0, 4.0))

# Panning the view and retuning the receiver are the same act: with no offset
# tuning, the span is always centred on the station being demodulated. So an
# arrow key is a pan, and shift+arrow pans by half a span -- the new half is
# fresh spectrum while the old half still overlaps, so a station sitting on the
# edge of the view cannot be stepped straight over.
HALF_SPAN_TICKS = int(CAPTURE_SAMPLE_RATE_HZ / 2 / TUNING_STEP_HZ)
PAN_KEYS = {
    "left": -1,
    "right": 1,
    "shift+left": -HALF_SPAN_TICKS,
    "shift+right": HALF_SPAN_TICKS,
}

# --- tuning slider ----------------------------------------------------------
# The slider works in whole 100 kHz ticks, never in MHz floats: integer ticks
# cannot drift, so a station stays exactly on the grid however far the handle is
# dragged. The grid, the band and every conversion live in `tuning`; this module
# only moves a handle and reads a label off a `Station`.
SLIDER_AXES_RECT = (0.12, 0.04, 0.76, 0.03)


@dataclass(frozen=True)
class SpectrumRow:
    """One waterfall row: a measured spectrum and where the tuner was for it.

    The Centre travels with the measurement rather than being looked up when the
    row is drawn. A retune is in flight for a block or two -- the GUI asks for a
    new station, the receive loop applies it at the top of some later block --
    so asking "where is the tuner now?" at draw time would label rows with a
    frequency they were not captured on.
    """

    power_dbfs: np.ndarray
    centre: Centre


class ScopeFeed:
    """What the receive loop hands the display, with the two handoffs it needs.

    The audio thread calls `publish`; the GUI thread drains it on its timer.
    Nothing here draws anything, and the lock is never held across a transform.

    **The two sides deliberately have opposite policies about falling behind**,
    because dropping a frame does not cost them the same thing:

    * **Audio is newest-wins.** A waveform and a spectrum are pictures of *now*.
      If the GUI misses a frame, showing the one that arrived 41 ms later is
      exactly right, and a queue would only build a backlog to catch up on.
    * **Waterfall rows are queued and never dropped.** A row is not a picture of
      now, it is a picture of one specific 41 ms, and the y axis claims to say
      how long ago. Sampling "whichever row was newest at redraw time" would
      quietly stretch ten seconds of axis across twenty seconds of wall clock
      whenever a redraw ran long -- a lie that looks exactly like a correct
      picture. So rows accumulate in a bounded queue and a slow frame costs
      freshness, never history.

    That is also why the RF transform runs here, on the audio thread, rather
    than at draw time with the other two: the row has to exist whether or not
    a frame is ever drawn for it. It costs 0.3 ms against a 41 ms block -- under
    1 % of a path that already has 26x headroom -- and it takes that work *off*
    the GUI thread, which is the thread actually short of time.
    """

    def __init__(self, row_capacity: int) -> None:
        self._lock = threading.Lock()
        self._rows: deque[SpectrumRow] = deque(maxlen=row_capacity)
        self._latest_audio: np.ndarray | None = None

    def publish(
        self,
        iq_at_capture_rate: np.ndarray,
        audio_pcm16: np.ndarray,
        station: Station,
    ) -> None:
        """Called from the audio thread, once per block.

        Takes the three pieces rather than a record type so that the receive
        loop -- which must not import this module, or matplotlib would stop
        being optional -- can call it without naming anything defined here.
        """
        row = SpectrumRow(welch_power_dbfs(iq_at_capture_rate), station.centre)
        with self._lock:
            self._rows.append(row)
            self._latest_audio = audio_pcm16

    def take_rows(self) -> list[SpectrumRow]:
        """Every row since the last redraw, oldest first. Empty when none."""
        with self._lock:
            rows = list(self._rows)
            self._rows.clear()
        return rows

    def take_audio(self) -> np.ndarray | None:
        """The newest audio block. None when nothing arrived since the last redraw."""
        with self._lock:
            audio, self._latest_audio = self._latest_audio, None
        return audio


def window_sample_count(sample_rate_hz: int) -> int:
    """How many samples make up the visible window, derived from the audio rate."""
    return int(round(SCOPE_WINDOW_S * sample_rate_hz))


def minimum_block_samples(sample_count: int) -> int:
    """How much audio the trigger needs to find a start point: two windows.

    One window of candidate start positions, plus one window to draw from
    whichever of them is chosen.
    """
    return 2 * sample_count


def require_triggerable_block(audio_block_samples: int, sample_count: int) -> None:
    """Refuse a block the trigger cannot work with, before a window is opened.

    The receiver's block size and this module's window are set independently --
    `audio_scope` cannot even see `play_fm.READ_BLOCK_SAMPLES` without creating
    an import cycle -- so the relationship between them lived only in a comment
    in each file. At the shipped sizes the margin is 48 samples: a block carries
    2,048 audio samples and the trigger needs 2,000. One step down the block
    grid is 1,920, which is under the minimum, and the only symptom used to be
    that the trace started sliding sideways again.
    """
    minimum = minimum_block_samples(sample_count)
    if audio_block_samples < minimum:
        raise ValueError(
            f"{audio_block_samples} audio samples per block is too few for a "
            f"{sample_count}-sample ({SCOPE_WINDOW_S * 1000:.0f} ms) scope window: "
            f"the trigger needs at least {minimum}. Raise READ_BLOCK_SAMPLES "
            "(in multiples of 4608) or shorten SCOPE_WINDOW_S."
        )


def latest_window(audio_pcm16: np.ndarray, sample_count: int) -> np.ndarray:
    """The newest `sample_count` samples, normalised to a fixed -1..+1 scale.

    The scale is deliberately fixed rather than fitted to each block: dividing
    by the full-scale PCM value means loud speech draws a taller trace than
    quiet speech, which is the whole point of watching the waveform.
    """
    newest = audio_pcm16[-sample_count:]
    normalised = newest.astype(np.float64) / INT16_MAX

    if normalised.size < sample_count:  # a short final block: pad on the left
        padding = np.zeros(sample_count - normalised.size)
        normalised = np.concatenate((padding, normalised))
    return normalised


def triggered_window(audio_pcm16: np.ndarray, sample_count: int) -> np.ndarray:
    """Like `latest_window`, but aligned to a rising zero crossing.

    Without this the window starts wherever the block happens to end, so the
    waveform slides sideways from frame to frame and reads as jitter even when
    the audio is steady. A bench oscilloscope solves it the same way: start
    drawing at a consistent point in the signal.

    The newest crossing that still leaves a full window is chosen, so the
    display stays as fresh as possible.

    Two things can go wrong here and only one of them is acceptable:

    * **No rising crossing at all** is ordinary -- that is what silence looks
      like -- so the newest samples are shown instead.
    * **A block too short to hold two windows** is a programming error, and it
      used to take the same silent fallback. That made a mis-sized block look
      exactly like quiet audio: the trigger simply stopped working and the
      trace went back to sliding sideways, with nothing said. It now raises.
    """
    if audio_pcm16.size < minimum_block_samples(sample_count):
        raise ValueError(
            f"a {audio_pcm16.size}-sample block cannot be triggered against a "
            f"{sample_count}-sample window: the trigger needs "
            f"{minimum_block_samples(sample_count)} samples, one window to search "
            "and one to draw."
        )

    recent = audio_pcm16[-2 * sample_count:]
    candidate_starts = recent[: sample_count + 1]
    rising_edges = np.flatnonzero(
        (candidate_starts[:-1] <= 0) & (candidate_starts[1:] > 0)
    )
    start = int(rising_edges[-1]) if rising_edges.size else sample_count
    return recent[start : start + sample_count].astype(np.float64) / INT16_MAX


def spectrum_frequencies_hz(sample_rate_hz: float) -> np.ndarray:
    """Bin centre frequencies for the audio spectrum, in Hz (about 12.2 Hz apart)."""
    return np.fft.rfftfreq(SPECTRUM_SAMPLES, 1.0 / sample_rate_hz)


def amplitude_spectrum_dbfs(audio_pcm16: np.ndarray) -> np.ndarray:
    """One-sided amplitude spectrum of the newest samples, in dBFS.

    Calibrated so a bin-centred sine of peak amplitude A reads 20*log10(A):
    half scale is -6 dBFS. Two corrections get it there.

    * **Window gain.** A Hann window throws away energy, so the raw bin
      magnitude is divided by `sum(window)` rather than by the sample count.
    * **One-sided folding.** A real signal splits its energy between positive
      and negative frequencies; dropping the negative half means doubling what
      is left. DC and Nyquist have no twin to fold in, so they are not doubled.

    (The RF spectrum behind the waterfall needs only the first of those, because
    complex I/Q has a genuine two-sided spectrum with nothing to fold.)

    Digital silence would be log10(0), so magnitudes are floored first.
    """
    newest = audio_pcm16[-SPECTRUM_SAMPLES:].astype(np.float64) / INT16_MAX
    if newest.size < SPECTRUM_SAMPLES:  # not enough history yet: pad on the left
        newest = np.concatenate((np.zeros(SPECTRUM_SAMPLES - newest.size), newest))

    window = np.hanning(SPECTRUM_SAMPLES)
    bins = np.fft.rfft(newest * window)
    amplitude = 2.0 * np.abs(bins) / np.sum(window)
    amplitude[0] /= 2.0
    if SPECTRUM_SAMPLES % 2 == 0:
        amplitude[-1] /= 2.0

    return 20.0 * np.log10(np.maximum(amplitude, AMPLITUDE_FLOOR))


class AudioScope:
    """One window: the RF waterfall, the audio waveform, its spectrum, a slider."""

    def __init__(
        self,
        sample_rate_hz: int,
        audio_block_samples: int,
        station: Station,
        feed: ScopeFeed,
        stop,
        on_tune: "Callable[[Station], None] | None" = None,
    ) -> None:
        self._feed = feed
        self._stop = stop
        self._sample_count = window_sample_count(sample_rate_hz)
        require_triggerable_block(audio_block_samples, self._sample_count)
        time_axis_ms = np.arange(self._sample_count) / sample_rate_hz * 1000.0

        # The audio spectrum needs more samples than one block carries, so the
        # two most recent blocks are kept and transformed together.
        self._audio_history = np.zeros(SPECTRUM_SAMPLES, dtype=np.int16)
        frequencies_hz = spectrum_frequencies_hz(sample_rate_hz)
        self._audible_bins = frequencies_hz <= SPECTRUM_MAX_HZ

        self._figure, (waterfall_axes, waveform_axes, spectrum_axes) = pyplot.subplots(
            3, 1,
            figsize=FIGURE_SIZE_INCHES,
            gridspec_kw={"height_ratios": list(PANEL_HEIGHT_RATIOS)},
        )
        self._waterfall_axes = waterfall_axes
        self._drawn_centre = station.centre
        self._set_window_title(station.centre)

        self._build_waterfall(
            waterfall_axes, station, audio_block_samples, sample_rate_hz
        )

        (self._waveform_line,) = waveform_axes.plot(
            time_axis_ms, np.zeros(self._sample_count), linewidth=LINE_WIDTH
        )
        waveform_axes.set_xlim(0.0, float(time_axis_ms[-1]))
        waveform_axes.set_ylim(-1.0, 1.0)  # fixed for the session, never autoscaled
        waveform_axes.set_xlabel("Time (ms)")
        waveform_axes.set_ylabel("Amplitude")
        waveform_axes.grid(True, alpha=0.3)

        (self._spectrum_line,) = spectrum_axes.plot(
            frequencies_hz[self._audible_bins] / 1000.0,
            np.full(int(np.count_nonzero(self._audible_bins)), SPECTRUM_FLOOR_DBFS),
            linewidth=LINE_WIDTH,
        )
        spectrum_axes.set_xlim(0.0, SPECTRUM_MAX_HZ / 1000.0)
        spectrum_axes.set_ylim(SPECTRUM_FLOOR_DBFS, 0.0)
        spectrum_axes.set_xlabel("Audio frequency (kHz)")
        spectrum_axes.set_ylabel("Level (dBFS)")
        spectrum_axes.grid(True, alpha=0.3)

        self._figure.tight_layout(rect=PLOT_AREA_RECT)
        self._add_waterfall_colourbar()  # after the layout, so it can follow the panel
        self._build_tuning_slider(station, on_tune)

        self._timer = self._figure.canvas.new_timer(interval=REDRAW_INTERVAL_MS)
        self._timer.add_callback(self._redraw_if_new_block)
        self._figure.canvas.mpl_connect("close_event", self._on_window_closed)

    # --- the band ------------------------------------------------------------

    def _build_waterfall(
        self,
        axes,
        station: Station,
        audio_block_samples: int,
        sample_rate_hz: int,
    ) -> None:
        """The scrolling picture of the 1.8 MHz around the tuned station.

        An image, not a stack of lines: one row per block, the newest arriving
        along the bottom edge, colour standing in for power.
        `interpolation="nearest"` keeps every pixel one measured bin --
        smoothing would invent structure between bins and make a weak carrier
        look like a wide one.

        One row per block means the row *rate* is the block rate, so the depth
        of the history is worked out from the audio the scope is handed rather
        than from a row count written down here.
        """
        row_duration_s = audio_block_samples / sample_rate_hz
        self._history_s = waterfall_row_count(row_duration_s) * row_duration_s
        self._waterfall = WaterfallHistory(
            RF_SPECTRUM_FFT_SIZE, waterfall_row_count(row_duration_s)
        )

        self._waterfall_image = axes.imshow(
            self._waterfall.rows,
            aspect="auto",
            # Row 0 is the oldest and `origin="upper"` draws it at the top, so
            # time runs downwards and the newest row is the bottom edge -- the
            # live end of the picture, nearest the audio plots below it.
            origin="upper",
            interpolation="nearest",
            cmap=WATERFALL_COLOUR_MAP,
            vmin=WATERFALL_FLOOR_DBFS,
            vmax=WATERFALL_CEILING_DBFS,
            extent=self._span_extent(station.centre),
        )
        self._centre_marker = axes.axvline(
            station.mhz,
            color=CENTRE_MARKER_COLOUR,
            linewidth=CENTRE_MARKER_WIDTH,
            linestyle=CENTRE_MARKER_DASHES,
            path_effects=[
                patheffects.withStroke(
                    linewidth=CENTRE_MARKER_WIDTH + 1.6,
                    foreground=CENTRE_MARKER_OUTLINE,
                )
            ],
        )
        axes.xaxis.set_major_locator(MultipleLocator(FREQUENCY_TICK_SPACING_MHZ))
        axes.set_xlabel("Radio frequency (MHz) - click to tune, shift+arrows to pan")
        axes.set_ylabel("Seconds ago")

    def _span_extent(self, centre: Centre) -> tuple[float, float, float, float]:
        """`imshow`'s (left, right, bottom, top), in MHz and seconds ago.

        Bottom is 0 -- now -- and top is the far end of the history, so the time
        axis reads downwards towards the newest row.
        """
        low_mhz, high_mhz = span_edges_mhz(centre)
        return (low_mhz, high_mhz, 0.0, self._history_s)

    def _add_waterfall_colourbar(self) -> None:
        """The scale legend, in its own axes beside the waterfall.

        Placed by hand from the panel's laid-out position rather than by
        `colorbar(ax=...)`, which would narrow the waterfall alone and leave the
        two audio plots below it a different width.
        """
        panel = self._waterfall_axes.get_position()
        colourbar_axes = self._figure.add_axes(
            (panel.x1 + COLOURBAR_GAP, panel.y0, COLOURBAR_WIDTH, panel.height)
        )
        self._figure.colorbar(
            self._waterfall_image, cax=colourbar_axes, label="RF power (dBFS)"
        )

    def _set_window_title(self, centre: Centre) -> None:
        """`manager` is None under a headless backend: no title bar to set."""
        if self._figure.canvas.manager is not None:
            self._figure.canvas.manager.set_window_title(f"FM scope - {centre.label}")

    def _retarget_frequency_axis(self, centre: Centre) -> None:
        """Point the waterfall's axis at a new Centre.

        Called only when the Centre has actually moved, which is also exactly
        when `WaterfallHistory` has cleared itself: the axis and the rows under
        it always describe the same stretch of spectrum.
        """
        self._drawn_centre = centre
        self._waterfall_image.set_extent(self._span_extent(centre))
        self._centre_marker.set_xdata([centre.mhz, centre.mhz])
        self._set_window_title(centre)

    def _scroll_waterfall(self, rows: list[SpectrumRow]) -> None:
        """Push every row that arrived, so the time axis stays honest.

        Usually one row per redraw. More than one means the last frame ran long,
        and adding all of them is what keeps ten seconds of axis showing ten
        seconds of spectrum.
        """
        for row in rows:
            self._waterfall.add(row.power_dbfs, row.centre)
        self._waterfall_image.set_data(self._waterfall.rows)

        if rows[-1].centre != self._drawn_centre:
            self._retarget_frequency_axis(rows[-1].centre)

    # --- tuning ---------------------------------------------------------------

    def _build_tuning_slider(
        self, station: Station, on_tune: "Callable[[Station], None] | None"
    ) -> None:
        """A 100 kHz-step slider across the FM band, plus keys and waterfall clicks.

        The label follows the handle while dragging, but the receiver is only
        asked to retune when the drag ends: retuning on every intermediate
        value would thrash the tuner across the whole band on one sweep.
        Arrow keys and waterfall clicks are a single choice, so they apply
        immediately.

        Which station any of those gestures actually amounts to is
        `TuningDial`'s decision, not this module's -- everything here is widget
        wiring.
        """
        self._on_tune = on_tune
        self._dial = TuningDial(station)
        if on_tune is None:
            self._slider = None
            return

        slider_axes = self._figure.add_axes(SLIDER_AXES_RECT)
        self._slider = Slider(
            slider_axes,
            "Station",
            min_tick(),
            max_tick(),
            valinit=station.tick,
            valstep=1,  # whole 100 kHz ticks
        )
        self._show_station(self._dial.applied.tick)

        self._slider.on_changed(lambda tick: self._show_station(int(tick)))
        self._figure.canvas.mpl_connect("button_press_event", self._on_mouse_press)
        self._figure.canvas.mpl_connect("button_release_event", self._on_mouse_release)
        self._figure.canvas.mpl_connect("key_press_event", self._on_key_press)

    def _show_station(self, tick: int) -> None:
        """Update the readout only -- this runs on every drag event."""
        if self._slider is not None:
            self._slider.valtext.set_text(Station.from_tick(tick).label)

    def _hand_over(self, station: Station | None) -> None:
        """Pass a station to whoever owns the SDR. `None` means nothing to do."""
        if station is not None and self._on_tune is not None:
            self._on_tune(station)

    def _apply(self, station: Station | None) -> None:
        """Tune, and move the handle to match -- for gestures that are not a drag."""
        if station is not None and self._slider is not None:
            self._slider.set_val(station.tick)  # fires on_changed -> label
        self._hand_over(station)

    def _on_mouse_press(self, event) -> None:
        """A click on the waterfall tunes to the frequency under the pointer.

        This is what the picture is *for*: see a stripe, go to it. The frequency
        is whatever hertz that pixel covers, so `nearest_station` snaps it to
        the 100 kHz raster and clamps it into the band -- the view extends
        900 kHz either side of centre and near a band edge part of it is not
        tunable at all.

        Handled on press rather than release because the slider also listens for
        releases: a release over the waterfall would otherwise be read twice,
        once as a click here and once as "re-apply the handle's position".
        """
        if event.inaxes is not self._waterfall_axes or event.xdata is None:
            return
        station = nearest_station(float(event.xdata) * HZ_PER_MHZ)
        self._apply(self._dial.select(station.tick))

    def _on_mouse_release(self, event) -> None:
        """The end of a slider drag. Releases over the waterfall were its press."""
        if self._slider is None or event.inaxes is self._waterfall_axes:
            return
        self._hand_over(self._dial.select(int(self._slider.val)))

    def _on_key_press(self, event) -> None:
        """Pan the span: one raster step, or half a span with shift held.

        `TuningDial.step` clamps at the band edges, so a press at either end
        lands on the station already tuned and suppresses itself -- a half-span
        jump near 108.0 MHz needs no bounds check here.
        """
        if self._slider is None or event.key not in PAN_KEYS:
            return
        self._apply(self._dial.step(int(self._slider.val), PAN_KEYS[event.key]))

    # --- the frame ------------------------------------------------------------

    def _redraw_if_new_block(self) -> None:
        if self._stop.requested:
            pyplot.close(self._figure)  # unblocks run() on Ctrl-C
            return

        rows = self._feed.take_rows()
        audio_pcm16 = self._feed.take_audio()
        if not rows and audio_pcm16 is None:
            return  # nothing new since the last tick, so nothing to redraw

        if rows:
            self._scroll_waterfall(rows)
        if audio_pcm16 is not None:
            self._redraw_audio(audio_pcm16)

        self._figure.canvas.draw_idle()  # everything reused, nothing replotted

    def _redraw_audio(self, audio_pcm16: np.ndarray) -> None:
        self._waveform_line.set_ydata(
            triggered_window(audio_pcm16, self._sample_count)
        )
        self._audio_history = np.concatenate(
            (self._audio_history, audio_pcm16)
        )[-SPECTRUM_SAMPLES:]
        self._spectrum_line.set_ydata(
            amplitude_spectrum_dbfs(self._audio_history)[self._audible_bins]
        )

    def _on_window_closed(self, _event) -> None:
        self._stop.request()

    def run(self) -> None:
        """Hold the main thread until the window closes or a stop is requested."""
        self._timer.start()
        pyplot.show()
        self._stop.request()  # the window was closed: tell the receiver to finish
