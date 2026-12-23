#!/usr/bin/env python3
"""Live broadcast-FM receiver: dongle -> speakers, with no file in between.

Same signal chain as decode_fm.py, but fed by the RTL-SDR Blog V4 in real time
and piped to the Mac's speakers through sox's `play`.

Samples arrive as raw CU8 bytes -- byte for byte the same format decode_fm.py
reads from a file -- so both paths share one reader. Where those bytes come
from, and where the finished audio goes, is not this file's business: both ends
are handed in as an `IqSource` and an `AudioSink` from `radio_io`, which is what
lets the whole loop be driven from a recorded or synthetic capture with no
dongle present.

    python play_fm.py                 # Radio Nacional, 88.2 MHz
    python play_fm.py --station 101.3
    python play_fm.py --seconds 10    # stop by itself instead of Ctrl-C
    python play_fm.py --station 88.2 --scope   # plus an RF waterfall and audio scope

The only real difference from offline decoding is *continuity*: samples arrive in
blocks, so every filter has to remember where the previous block left off.
A stateless filter restarted on each block clicks 6 times a second. Hence the
small stateful wrappers below.

The live chain also decimates by 6 twice, which lands on 50 kHz audio rather
than 48 kHz. That keeps every stage an exact integer ratio -- no rational
resampler to carry state across -- and `play` handles 50 kHz output fine.

    1.8 MS/s complex --(/6)--> 300 kS/s complex --discriminator-->
    300 kS/s deviation --(15 kHz LPF, /6)--> 50 kS/s audio --> speakers
"""

from __future__ import annotations

import argparse
import math
import sys
import threading

# The stdlib module is named `signal` and so is scipy's DSP module, which this
# file leans on heavily. Importing the handful of process-signal names directly
# keeps `signal.firwin` and friends unambiguous.
from signal import SIG_DFL, SIGINT, SIGTERM, signal as install_signal_handler

from typing import Callable

import numpy as np
import numpy.typing as npt
from scipy import signal

# The radio itself lives in fm_dsp, shared with the offline decoder.
from fm_dsp import (
    BASEBAND_DECIMATION_FACTOR,
    BASEBAND_SAMPLE_RATE_HZ,
    CAPTURE_SAMPLE_RATE_HZ,
    INT16_MAX,
    cu8_bytes_to_iq,
    deemphasis_coefficients,
    design_mono_audio_filter,
    design_station_filter,
    discriminate_fm_to_hz,
)

# A station in every representation it needs: MHz, slider tick, hertz.
from tuning import Station, StationOutOfBandError

# How deep the scope's waterfall is, which sets how many rows may queue up
# behind a slow redraw. Free of matplotlib, so importing it costs nothing when
# `--scope` is not used.
from rf_spectrum import waterfall_row_count

# The dongle, the speakers and the protocols they satisfy live in radio_io.
from radio_io import (
    AudioSink,
    IqSource,
    RtlTcpDongle,
    SoxAudioSink,
    TunableIqSource,
)

# Samples already in flight when a retune is sent still belong to the old
# station. Two blocks is enough to flush them and let the PLL settle.
BLOCKS_DISCARDED_AFTER_RETUNE = 2

DEFAULT_STATION_MHZ = 88.2  # Radio Nacional, Madrid
DEFAULT_TUNER_GAIN_DB = 33.8  # a good starting point for strong local FM

AUDIO_DECIMATION_FACTOR = 6
LIVE_AUDIO_SAMPLE_RATE_HZ = BASEBAND_SAMPLE_RATE_HZ // AUDIO_DECIMATION_FACTOR  # 50 kS/s

# One USB read. Must be a multiple of 512 (librtlsdr) and of 36 (so both
# decimators keep their phase from block to block), i.e. a multiple of 4608.
#
# 73728 = 512*144 = 36*2048 is about 41 ms, so blocks arrive ~24 times a second.
# That is the oscilloscope's frame rate -- the display can only refresh when new
# audio exists -- and it also sets the delay between antenna and speaker.
# It is deliberately 2048 audio samples, exactly twice the 20 ms the scope
# shows, which gives the trigger a full window of candidate start points.
READ_BLOCK_SAMPLES = 73_728
READ_BLOCK_SAMPLE_MULTIPLE = 4_608  # lcm(512 for librtlsdr, 36 for the decimators)
BLOCK_DURATION_S = READ_BLOCK_SAMPLES / CAPTURE_SAMPLE_RATE_HZ  # ~41 ms

# How much audio one block becomes, after both decimations. 2,048 at the shipped
# block size, which is what the oscilloscope's trigger needs enough of: it is
# checked against the scope's window by `audio_scope.require_triggerable_block`.
AUDIO_SAMPLES_PER_BLOCK = READ_BLOCK_SAMPLES // (
    BASEBAND_DECIMATION_FACTOR * AUDIO_DECIMATION_FACTOR
)

# Blocks now arrive too fast to print one status line each.
PROGRESS_INTERVAL_S = 0.5

BROADCAST_PEAK_DEVIATION_HZ = 75_000.0  # full modulation -> full audio scale
DC_BLOCKER_POLE = 0.999  # high-pass corner at about 8 Hz at 50 kS/s
# 0.7 rather than something closer to 1.0: heavily processed broadcast audio
# overshoots the nominal 75 kHz deviation, and sox's resampler needs headroom
# or it reports `rate clipped N samples`.
DEFAULT_VOLUME = 0.7
SCOPE_JOIN_TIMEOUT_S = 10.0  # long enough for both children to be reaped


def require_valid_block_size(block_samples: int) -> None:
    """Refuse a block size that would break a decimator's phase.

    Checked once, where the sources are built, rather than trusted to a comment:
    `PolyphaseDecimator` can only hold its phase when the block is a multiple of
    the decimation factor, and librtlsdr wants a multiple of 512.
    """
    if block_samples % READ_BLOCK_SAMPLE_MULTIPLE != 0:
        raise ValueError(
            f"block size {block_samples:,} must be a multiple of "
            f"{READ_BLOCK_SAMPLE_MULTIPLE:,} (512 for librtlsdr, 36 for the "
            "decimators) or the decimation phase slips between blocks."
        )


class TuneRequest:
    """A retune asked for by the GUI, applied by the receive loop.

    The slider runs on the GUI thread and must never touch the SDR directly;
    it leaves a `Station` here instead, and the receive loop picks it up between
    blocks, where interrupting the stream is safe.

    It doubles as the one place that knows which station is currently playing,
    which is what the status line reports.
    """

    def __init__(self, station: Station) -> None:
        self._lock = threading.Lock()
        self._pending: Station | None = None
        self._current = station

    def request(self, station: Station) -> None:
        """Called from the GUI thread."""
        with self._lock:
            self._pending = station

    def take(self) -> Station | None:
        """Called from the audio thread. Returns None when nothing was asked."""
        with self._lock:
            pending, self._pending = self._pending, None
            if pending is not None:
                self._current = pending
        return pending

    @property
    def current_station(self) -> Station:
        with self._lock:
            return self._current


class StopRequest:
    """Lets the pump loop exit cleanly however the stop arrives.

    Ctrl-C is only one way out. PyCharm's Stop button sends SIGTERM, and
    PyCharm's Run console does not even deliver Ctrl-C unless "Emulate terminal
    in output console" is enabled. Catching KeyboardInterrupt alone therefore
    left `rtl_sdr` and `play` orphaned, still holding the dongle and the audio
    device. Both signals now set a flag that the loop checks between blocks, so
    the ordinary teardown always runs.

    A second signal restores the default handler, so an impatient second Ctrl-C
    still kills the process outright.
    """

    STOP_SIGNALS = (SIGINT, SIGTERM)

    def __init__(self) -> None:
        self._requested = False

    def request(self) -> None:
        """Ask for a clean stop from code rather than from a signal."""
        self._requested = True

    def install_handlers(self) -> None:
        """Main thread only -- signal handlers cannot be installed elsewhere."""
        for stop_signal in self.STOP_SIGNALS:
            install_signal_handler(stop_signal, self._handle)

    def _handle(self, received_signal: int, _frame) -> None:
        self._requested = True
        install_signal_handler(received_signal, SIG_DFL)

    @property
    def requested(self) -> bool:
        return self._requested


class PolyphaseDecimator:
    """Anti-alias FIR + decimation that survives block boundaries.

    `upfirdn` is stateless: on its own it would start each block with an empty
    filter and click. Overlap-save removes the seam -- keep the last
    len(taps)-1 input samples, prepend them to the next block, and discard the
    outputs they are responsible for.
    """

    def __init__(self, taps: np.ndarray, factor: int, dtype: npt.DTypeLike) -> None:
        if (taps.size - 1) % factor != 0:
            raise ValueError(
                f"{taps.size}-tap filter cannot hold decimation phase for factor {factor}: "
                "len(taps) - 1 must be a multiple of the factor."
            )
        self._taps = taps
        self._factor = factor
        self._overlap = np.zeros(taps.size - 1, dtype=dtype)
        self._outputs_to_discard = (taps.size - 1) // factor

    def process(self, block: np.ndarray) -> np.ndarray:
        extended_block = np.concatenate((self._overlap, block))
        self._overlap = extended_block[-(self._taps.size - 1):]
        decimated = signal.upfirdn(self._taps, extended_block, down=self._factor)
        first_valid = self._outputs_to_discard
        return decimated[first_valid : first_valid + block.size // self._factor]


class FmDiscriminator:
    """`fm_dsp.discriminate_fm_to_hz` with memory of the previous block.

    The maths is shared; all this adds is continuity. A difference needs two
    samples, so the first sample of a block is paired with the last sample of
    the block before it and nothing is lost at the seam.
    """

    def __init__(self, sample_rate_hz: float) -> None:
        self._sample_rate_hz = sample_rate_hz
        self._previous_sample: complex | None = None

    def process(self, iq: np.ndarray) -> np.ndarray:
        if self._previous_sample is None:
            self._previous_sample = iq[0]
        joined = np.concatenate(([self._previous_sample], iq))
        self._previous_sample = iq[-1]
        return discriminate_fm_to_hz(joined, self._sample_rate_hz)


class StatefulIirFilter:
    """scipy lfilter that carries its delay line between blocks."""

    def __init__(self, numerator: list[float], denominator: list[float]) -> None:
        self._numerator = numerator
        self._denominator = denominator
        self._state = np.zeros(max(len(numerator), len(denominator)) - 1)

    def process(self, block: np.ndarray) -> np.ndarray:
        filtered, self._state = signal.lfilter(
            self._numerator, self._denominator, block, zi=self._state
        )
        return filtered


def make_deemphasis_filter() -> StatefulIirFilter:
    """The shared 50 us de-emphasis curve, as a filter that carries state."""
    return StatefulIirFilter(*deemphasis_coefficients(LIVE_AUDIO_SAMPLE_RATE_HZ))


def make_dc_blocker() -> StatefulIirFilter:
    """Gentle high-pass that removes the tuning-offset DC the discriminator leaves.

    Live audio cannot be normalised against a whole-file peak, so the DC has to
    go continuously rather than as one mean subtraction.
    """
    return StatefulIirFilter([1.0, -1.0], [1.0, -DC_BLOCKER_POLE])


class FmReceiver:
    """The whole live chain: one complex I/Q block in, one PCM audio block out."""

    def __init__(self, volume: float) -> None:
        self._volume = volume
        self.last_deviation_rms_hz = 0.0
        self.last_audio_peak_fraction = 0.0
        self.reset()

    def reset(self) -> None:
        """Throw away every filter's memory of the previous station.

        Each stage holds state that is only meaningful for the signal that
        produced it: the decimators keep overlap samples, the discriminator the
        previous I/Q sample, the de-emphasis and DC-blocker their delay lines.
        Carried across a retune they produce an audible crack, so a new station
        starts from silence.
        """
        self._station_decimator = PolyphaseDecimator(
            design_station_filter(), BASEBAND_DECIMATION_FACTOR, np.complex128
        )
        self._discriminator = FmDiscriminator(BASEBAND_SAMPLE_RATE_HZ)
        self._audio_decimator = PolyphaseDecimator(
            design_mono_audio_filter(), AUDIO_DECIMATION_FACTOR, np.float64
        )
        self._deemphasis = make_deemphasis_filter()
        self._dc_blocker = make_dc_blocker()

    def process(self, iq_at_capture_rate: np.ndarray) -> np.ndarray:
        iq_at_baseband_rate = self._station_decimator.process(iq_at_capture_rate)
        deviation_hz = self._discriminator.process(iq_at_baseband_rate)
        audio_hz = self._audio_decimator.process(deviation_hz)
        audio = self._deemphasis.process(audio_hz)
        audio = self._dc_blocker.process(audio)

        # Fixed scaling, not per-block normalisation: a block-by-block automatic
        # gain would pump the volume up during quiet passages.
        normalised = audio * (self._volume / BROADCAST_PEAK_DEVIATION_HZ)

        self.last_deviation_rms_hz = float(np.std(deviation_hz))
        self.last_audio_peak_fraction = float(np.max(np.abs(normalised)))
        return (np.clip(normalised, -1.0, 1.0) * INT16_MAX).astype(np.int16)


def retune(source: IqSource, receiver: FmReceiver, station: Station) -> None:
    """Move to a new station between blocks, leaving nothing of the old one.

    The device, the audio stream and the scope window all stay open; only the
    tuner moves. Samples already in flight were captured on the old frequency,
    so they are read and dropped rather than played.

    A recorded capture has no tuner, and silently doing nothing here would drop
    82 ms of its audio for no reason -- so a source that cannot tune is refused
    by name rather than left to raise `AttributeError` from inside the loop.
    """
    if not isinstance(source, TunableIqSource):
        raise TypeError(
            f"{type(source).__name__} cannot retune: it satisfies IqSource but "
            "not TunableIqSource, so no station change can be applied to it."
        )
    source.tune_to(station.hz)  # the wire protocol speaks hertz
    for _ in range(BLOCKS_DISCARDED_AFTER_RETUNE):
        source.read_block()
    receiver.reset()


def report_progress(
    receiver: FmReceiver, station: Station, elapsed_s: float, overwrite: bool
) -> None:
    """One status line. A PyCharm console is not a terminal and ignores '\\r',
    so there the line is reprinted at intervals instead of spamming every block."""
    status = (
        f"{station.label:>10}   "
        f"{elapsed_s:6.1f} s   "
        f"deviation {receiver.last_deviation_rms_hz / 1e3:5.1f} kHz rms   "
        f"audio {receiver.last_audio_peak_fraction * 100:5.1f} % of full scale"
    )
    print(f"\r{status}" if overwrite else status, end="" if overwrite else "\n", flush=True)


def receive_until_interrupted(
    source: IqSource,
    sink: AudioSink,
    receiver: FmReceiver,
    seconds: float | None,
    stop: StopRequest,
    tune: TuneRequest,
    on_block: Callable[[np.ndarray, np.ndarray, Station], None] | None = None,
) -> None:
    """Pump blocks from `source` to `sink` until Ctrl-C or the time limit.

    Neither end is opened here: `main` builds them and hands them in, which is
    what lets the whole loop run against a recorded capture with no dongle and
    no audio device. The loop does close them, though -- see `shut_down`: it is
    the only thing that knows when the stream ended.

    `on_block` is how the `--scope` window sees the stream, and it is handed the
    block at both of the stages a display cares about:

    * `iq_at_capture_rate` -- the full 1.8 MHz the tuner saw, which is what the
      RF waterfall is a picture of. It has to come from here rather than from
      inside `FmReceiver`, because the first thing the receiver does is filter
      every neighbouring station out of it.
    * `audio_pcm16` -- the very same array that was just played, so the
      oscilloscope shows exactly what is audible and no block is decoded twice.

    The station travels with them: a retune asked for by the GUI is not applied
    until the top of some later block, so "which station is tuned?" asked at
    draw time would mislabel the blocks in between.

    It must return quickly: it runs in the audio path.
    """
    console_overwrites = sys.stdout.isatty()
    blocks_to_play = None if seconds is None else math.ceil(seconds / BLOCK_DURATION_S)
    blocks_played = 0
    next_report_s = 0.0

    try:
        while not stop.requested and (
            blocks_to_play is None or blocks_played < blocks_to_play
        ):
            requested_station = tune.take()
            if requested_station is not None:
                retune(source, receiver, requested_station)

            raw_block = source.read_block()
            if len(raw_block) < source.block_bytes:
                print("\nthe I/Q source stopped sending samples.", file=sys.stderr)
                break

            iq_block = cu8_bytes_to_iq(np.frombuffer(raw_block, dtype=np.uint8))
            audio_pcm16 = receiver.process(iq_block)
            sink.write(audio_pcm16)
            if on_block is not None:
                on_block(iq_block, audio_pcm16, tune.current_station)
            blocks_played += 1
            elapsed_s = blocks_played * BLOCK_DURATION_S
            if elapsed_s >= next_report_s:
                report_progress(
                    receiver, tune.current_station, elapsed_s, console_overwrites
                )
                next_report_s = elapsed_s + PROGRESS_INTERVAL_S
    except KeyboardInterrupt:  # Ctrl-C before the handlers were installed
        pass
    except BrokenPipeError:
        print("\nerror: the audio player exited.", file=sys.stderr)
    finally:
        print("\nstopping...")
        shut_down(source, sink)
        print("stopped.")


def shut_down(source: IqSource, sink: AudioSink) -> None:
    """Stop both ends in the order that cannot deadlock.

    The order is the whole content of this function, and it was learned from a
    real hang: `rtl_tcp` can be parked inside a write to a socket nobody is
    draining any more, where a polite SIGTERM never gets acted on. Closing the
    source first drops that connection and breaks the write; only then is there
    any point closing the sink, which lets `play` drain what it already holds.
    """
    source.close()
    sink.close()


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Receive a broadcast FM station live and play it on the speakers."
    )
    parser.add_argument(
        "--station", type=float, default=DEFAULT_STATION_MHZ,
        help=f"station frequency in MHz (default: {DEFAULT_STATION_MHZ})",
    )
    parser.add_argument(
        "--gain", default=DEFAULT_TUNER_GAIN_DB,
        help=f"tuner gain in dB, or 'auto' (default: {DEFAULT_TUNER_GAIN_DB})",
    )
    parser.add_argument(
        "--volume", type=float, default=DEFAULT_VOLUME,
        help=f"output level, 0.0 to 1.0 (default: {DEFAULT_VOLUME})",
    )
    parser.add_argument(
        "--seconds", type=float, default=None,
        help="stop after this many seconds (default: run until Ctrl-C)",
    )
    parser.add_argument(
        "--scope", action="store_true",
        help="also show the RF waterfall, audio scope and tuning slider "
             "(needs matplotlib)",
    )
    return parser.parse_args(argv)


def scope_unavailable_message() -> str | None:
    """None when `--scope` can run, otherwise the install hint to print.

    Checked in `main` *before* the dongle is opened. Importing matplotlib
    afterwards and failing would leave `rtl_tcp` holding the device with nothing
    left to close it.
    """
    try:
        import audio_scope  # noqa: F401  (imported for availability, used below)
    except ImportError as error:
        return (
            f"error: --scope needs matplotlib ({error}).\n"
            "    .venv/bin/python3 -m pip install matplotlib"
        )
    return None


def run_with_scope(
    source: IqSource,
    sink: AudioSink,
    receiver: FmReceiver,
    seconds: float | None,
    stop: StopRequest,
    tune: TuneRequest,
    station: Station,
) -> int:
    """Play on a worker thread while the scope window owns the main thread.

    macOS will only run a GUI event loop on the main thread, and the audio pump
    must never wait for a redraw, so the two swap places compared to the plain
    CLI: the receiver moves to a background thread and hands finished blocks
    over through a single slot.
    """
    # Free: `scope_unavailable_message` already imported this successfully in
    # `main`, before any hardware was opened.
    from audio_scope import AudioScope, ScopeFeed

    # Bounded by the depth of the history: a backlog deeper than the picture
    # could only hold rows that would scroll straight off it.
    feed = ScopeFeed(
        waterfall_row_count(AUDIO_SAMPLES_PER_BLOCK / LIVE_AUDIO_SAMPLE_RATE_HZ)
    )

    def pump_audio() -> None:
        try:
            receive_until_interrupted(
                source, sink, receiver, seconds, stop, tune, feed.publish
            )
        finally:
            stop.request()  # closes the window if playback ended on its own

    receiver_thread = threading.Thread(target=pump_audio, name="fm-receiver", daemon=True)
    receiver_thread.start()

    AudioScope(
        LIVE_AUDIO_SAMPLE_RATE_HZ,
        AUDIO_SAMPLES_PER_BLOCK,
        station,
        feed,
        stop,
        on_tune=tune.request,  # the slider hands back a Station; nothing to convert
    ).run()
    receiver_thread.join(timeout=SCOPE_JOIN_TIMEOUT_S)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Compose the receiver: this is the only place the hardware is opened."""
    arguments = parse_arguments(argv)
    gain_db = "auto" if str(arguments.gain).lower() == "auto" else float(arguments.gain)
    require_valid_block_size(READ_BLOCK_SAMPLES)
    try:
        station = Station.from_mhz(arguments.station)
    except StationOutOfBandError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if arguments.scope:
        unavailable = scope_unavailable_message()
        if unavailable is not None:
            print(unavailable, file=sys.stderr)
            return 2

    receiver = FmReceiver(volume=arguments.volume)
    stop = StopRequest()
    stop.install_handlers()  # here, because this is the main thread
    # Always created, with or without a GUI: it is the one place that knows
    # which station is playing, which is what the status line reports.
    tune = TuneRequest(station)

    console_overwrites = sys.stdout.isatty()
    print(
        f"tuned to {station.label}, gain {gain_db} dB, "
        f"{CAPTURE_SAMPLE_RATE_HZ / 1e6:.1f} MS/s -> "
        f"{LIVE_AUDIO_SAMPLE_RATE_HZ:,} Hz audio"
    )
    print(
        "Ctrl-C to stop"
        + ("" if console_overwrites else " (in PyCharm: the Stop button, or enable "
           "'Emulate terminal in output console' in the run configuration)")
        + ".\n"
    )

    source = RtlTcpDongle(station.hz, gain_db, READ_BLOCK_SAMPLES)
    sink = SoxAudioSink(LIVE_AUDIO_SAMPLE_RATE_HZ)

    if arguments.scope:
        return run_with_scope(
            source, sink, receiver, arguments.seconds, stop, tune, station
        )

    receive_until_interrupted(source, sink, receiver, arguments.seconds, stop, tune)
    return 0


if __name__ == "__main__":
    sys.exit(main())
