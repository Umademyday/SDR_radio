#!/usr/bin/env python3
"""Live broadcast-FM receiver: dongle -> speakers, with no file in between.

Same signal chain as decode_fm.py, but fed by the RTL-SDR Blog V4 in real time
and piped to the Mac's speakers through sox's `play`.

Samples arrive from the `rtl_sdr` command as raw CU8 bytes -- byte for byte the
same format decode_fm.py reads from a file -- so both paths share one reader.

    python play_fm.py                 # Radio Nacional, 88.2 MHz
    python play_fm.py --station 101.3
    python play_fm.py --seconds 10    # stop by itself instead of Ctrl-C
    python play_fm.py --station 88.2 --scope   # plus a live audio oscilloscope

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
import socket
import struct
import subprocess
import sys
import threading
import time

# The stdlib module is named `signal` and so is scipy's DSP module, which this
# file leans on heavily. Importing the handful of process-signal names directly
# keeps `signal.firwin` and friends unambiguous.
from signal import SIG_DFL, SIGINT, SIGTERM, signal as install_signal_handler

from typing import Callable

import numpy as np
from scipy import signal

# The radio itself lives in fm_dsp, shared with the offline decoder.
from fm_dsp import (
    BASEBAND_DECIMATION_FACTOR,
    BASEBAND_SAMPLE_RATE_HZ,
    BYTES_PER_COMPLEX_SAMPLE,
    CAPTURE_SAMPLE_RATE_HZ,
    INT16_MAX,
    cu8_bytes_to_iq,
    deemphasis_coefficients,
    design_mono_audio_filter,
    design_station_filter,
    discriminate_fm_to_hz,
)

# rtl_tcp control protocol: a one-byte command followed by a big-endian uint32.
RTL_TCP_SET_FREQUENCY = 0x01
RTL_TCP_SET_SAMPLE_RATE = 0x02
RTL_TCP_SET_GAIN_MODE = 0x03  # 0 = let the tuner decide, 1 = manual
RTL_TCP_SET_GAIN = 0x04  # tenths of a dB
RTL_TCP_HEADER_BYTES = 12  # "RTL0", tuner type, gain count
RTL_TCP_STARTUP_TIMEOUT_S = 15.0
TENTHS_OF_A_DB = 10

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
BLOCK_DURATION_S = READ_BLOCK_SAMPLES / CAPTURE_SAMPLE_RATE_HZ  # ~41 ms

# Blocks now arrive too fast to print one status line each.
PROGRESS_INTERVAL_S = 0.5

BROADCAST_PEAK_DEVIATION_HZ = 75_000.0  # full modulation -> full audio scale
DC_BLOCKER_POLE = 0.999  # high-pass corner at about 8 Hz at 50 kS/s
# 0.7 rather than something closer to 1.0: heavily processed broadcast audio
# overshoots the nominal 75 kHz deviation, and sox's resampler needs headroom
# or it reports `rate clipped N samples`.
DEFAULT_VOLUME = 0.7
SHUTDOWN_GRACE_S = 2.0  # how long a child gets to exit before it is killed
SCOPE_JOIN_TIMEOUT_S = 10.0  # long enough for both children to be reaped


def station_hz_from_mhz(station_mhz: float) -> int:
    """The one place a station in MHz becomes a hardware frequency in Hz.

    Both the `--station` flag and the tuning slider come through here, so the
    two can never disagree. `round` keeps it exact: 88.2 * 1e6 is 88200000.00000001
    in binary floating point, and truncating that kind of value is how tuners
    end up 1 Hz low.

    There is no offset tuning in this receiver: the DSP assumes the wanted
    station sits at 0 Hz after mixing, so the tuner is parked directly on it.
    If an IF offset is ever added, it belongs here and nowhere else.
    """
    return int(round(station_mhz * 1_000_000))


class TuneRequest:
    """A retune asked for by the GUI, applied by the receive loop.

    The slider runs on the GUI thread and must never touch the SDR directly;
    it leaves an integer frequency here instead, and the receive loop picks it
    up between blocks, where interrupting the stream is safe.
    """

    def __init__(self, station_hz: int) -> None:
        self._lock = threading.Lock()
        self._pending: int | None = None
        self._current_hz = int(station_hz)

    def request(self, station_hz: int) -> None:
        """Called from the GUI thread."""
        with self._lock:
            self._pending = int(station_hz)

    def take(self) -> int | None:
        """Called from the audio thread. Returns None when nothing was asked."""
        with self._lock:
            pending, self._pending = self._pending, None
            if pending is not None:
                self._current_hz = pending
        return pending

    @property
    def current_hz(self) -> int:
        with self._lock:
            return self._current_hz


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

    def __init__(self, taps: np.ndarray, factor: int, dtype: np.dtype) -> None:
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


def open_speakers() -> subprocess.Popen:
    """Start sox's `play` reading raw mono 16-bit PCM from its stdin."""
    command = [
        "play", "-q",
        "-t", "raw",
        "-r", str(LIVE_AUDIO_SAMPLE_RATE_HZ),
        "-e", "signed",
        "-b", "16",
        "-c", "1",
        "-",
    ]
    try:
        return subprocess.Popen(command, stdin=subprocess.PIPE)
    except FileNotFoundError:
        raise SystemExit(
            "error: `play` not found. Install sox with:  brew install sox"
        )


def _free_tcp_port() -> int:
    """Ask the OS for an unused port, so two receivers can run side by side."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class RtlTcpDongle:
    """The SDR, driven through `rtl_tcp` so it can be retuned while streaming.

    `rtl_sdr` takes its frequency on the command line and cannot be retuned:
    changing station would mean killing the process and reopening the device,
    which drops the stream every time the slider moves. `rtl_tcp` serves the
    same CU8 bytes over a socket *and* accepts control commands, so the device
    stays open from the first tune to shutdown.

    (pyrtlsdr would be the obvious alternative and still cannot be used: it
    binds rtlsdr_set_dithering at import, which V4-aware librtlsdr 2.0+ does
    not export.)

    The bytes on the socket are the same CU8 that `decode_fm.py` reads from a
    file, so the reader is still shared.
    """

    def __init__(self, station_hz: int, gain_db: float | str) -> None:
        self._port = _free_tcp_port()
        command = [
            "rtl_tcp",
            "-a", "127.0.0.1",
            "-p", str(self._port),
            "-f", str(int(station_hz)),
            "-s", str(int(CAPTURE_SAMPLE_RATE_HZ)),
        ]
        try:
            self._server = subprocess.Popen(command)
        except FileNotFoundError:
            raise SystemExit(
                "error: `rtl_tcp` not found. Install it with:  brew install librtlsdr"
            )

        self._socket = self._connect()
        self.stream = self._socket.makefile("rb")
        self._apply_gain(gain_db)

    def _connect(self) -> socket.socket:
        """Wait for the server to claim the dongle, then connect."""
        deadline = time.monotonic() + RTL_TCP_STARTUP_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._server.poll() is not None:
                raise SystemExit(
                    "error: rtl_tcp exited before it could serve the dongle. "
                    "Is it plugged in, and is nothing else (Gqrx, rtl_fm) using it?"
                )
            try:
                connection = socket.create_connection(("127.0.0.1", self._port), timeout=5)
            except (ConnectionRefusedError, OSError):
                time.sleep(0.2)
                continue
            connection.recv(RTL_TCP_HEADER_BYTES)  # "RTL0", tuner type, gain count
            return connection
        self._server.terminate()
        raise SystemExit("error: rtl_tcp did not start within "
                         f"{RTL_TCP_STARTUP_TIMEOUT_S:.0f}s.")

    def _send(self, command: int, value: int) -> None:
        self._socket.sendall(struct.pack(">BI", command, value & 0xFFFFFFFF))

    def _apply_gain(self, gain_db: float | str) -> None:
        if gain_db == "auto":
            self._send(RTL_TCP_SET_GAIN_MODE, 0)
            return
        self._send(RTL_TCP_SET_GAIN_MODE, 1)
        self._send(RTL_TCP_SET_GAIN, int(round(float(gain_db) * TENTHS_OF_A_DB)))

    def tune_to(self, station_hz: int) -> None:
        """Retune without reopening the device. Safe only between I/Q blocks."""
        self._send(RTL_TCP_SET_FREQUENCY, int(station_hz))

    def close(self) -> None:
        """Drop the connection first, so a blocked server write cannot hang us."""
        for closeable in (self.stream, self._socket):
            try:
                closeable.close()
            except OSError:
                pass
        self._server.terminate()
        try:
            self._server.wait(timeout=SHUTDOWN_GRACE_S)
        except subprocess.TimeoutExpired:
            self._server.kill()
            self._server.wait()


def read_exactly(stream, byte_count: int) -> bytes:
    """Read a whole block, since a pipe is free to hand back short reads."""
    chunks: list[bytes] = []
    remaining = byte_count
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break  # rtl_sdr exited
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def retune(
    dongle: RtlTcpDongle, receiver: FmReceiver, station_hz: int, block_bytes: int
) -> None:
    """Move to a new station between blocks, leaving nothing of the old one.

    The device, the audio stream and the scope window all stay open; only the
    tuner moves. Samples already in flight were captured on the old frequency,
    so they are read and dropped rather than played.
    """
    dongle.tune_to(station_hz)
    for _ in range(BLOCKS_DISCARDED_AFTER_RETUNE):
        read_exactly(dongle.stream, block_bytes)
    receiver.reset()


def report_progress(
    receiver: FmReceiver, station_hz: int, elapsed_s: float, overwrite: bool
) -> None:
    """One status line. A PyCharm console is not a terminal and ignores '\\r',
    so there the line is reprinted at intervals instead of spamming every block."""
    status = (
        f"{station_hz / 1e6:6.1f} MHz   "
        f"{elapsed_s:6.1f} s   "
        f"deviation {receiver.last_deviation_rms_hz / 1e3:5.1f} kHz rms   "
        f"audio {receiver.last_audio_peak_fraction * 100:5.1f} % of full scale"
    )
    print(f"\r{status}" if overwrite else status, end="" if overwrite else "\n", flush=True)


def receive_until_interrupted(
    station_hz: float,
    gain_db: float | str,
    receiver: FmReceiver,
    seconds: float | None,
    stop: StopRequest,
    on_audio_block: Callable[[np.ndarray], None] | None = None,
    tune: TuneRequest | None = None,
) -> None:
    """Pump blocks from the dongle to the speakers until Ctrl-C or the time limit.

    `on_audio_block` receives the very same PCM array that was just played, so
    the oscilloscope shows exactly what is audible and each block is decoded
    only once. It must return quickly: it runs in the audio path.
    """
    dongle = RtlTcpDongle(station_hz, gain_db)
    speakers = open_speakers()
    console_overwrites = sys.stdout.isatty()
    block_bytes = READ_BLOCK_SAMPLES * BYTES_PER_COMPLEX_SAMPLE
    blocks_to_play = None if seconds is None else math.ceil(seconds / BLOCK_DURATION_S)
    blocks_played = 0
    next_report_s = 0.0

    print(
        f"tuned to {station_hz / 1e6:.1f} MHz, gain {gain_db} dB, "
        f"{CAPTURE_SAMPLE_RATE_HZ / 1e6:.1f} MS/s -> "
        f"{LIVE_AUDIO_SAMPLE_RATE_HZ:,} Hz audio"
    )
    print(
        "Ctrl-C to stop"
        + ("" if console_overwrites else " (in PyCharm: the Stop button, or enable "
           "'Emulate terminal in output console' in the run configuration)")
        + ".\n"
    )

    try:
        while not stop.requested and (
            blocks_to_play is None or blocks_played < blocks_to_play
        ):
            requested_hz = tune.take() if tune is not None else None
            if requested_hz is not None:
                retune(dongle, receiver, requested_hz, block_bytes)

            raw_block = read_exactly(dongle.stream, block_bytes)
            if len(raw_block) < block_bytes:
                print("\nthe dongle stopped sending samples.", file=sys.stderr)
                break

            iq_block = cu8_bytes_to_iq(np.frombuffer(raw_block, dtype=np.uint8))
            audio_pcm16 = receiver.process(iq_block)
            speakers.stdin.write(audio_pcm16.tobytes())
            if on_audio_block is not None:
                on_audio_block(audio_pcm16)
            blocks_played += 1
            elapsed_s = blocks_played * BLOCK_DURATION_S
            if elapsed_s >= next_report_s:
                report_progress(
                    receiver,
                    tune.current_hz if tune is not None else int(station_hz),
                    elapsed_s,
                    console_overwrites,
                )
                next_report_s = elapsed_s + PROGRESS_INTERVAL_S
    except KeyboardInterrupt:  # Ctrl-C before the handlers were installed
        pass
    except BrokenPipeError:
        print("\nerror: the audio player exited.", file=sys.stderr)
    finally:
        print("\nstopping...")
        shut_down(dongle, speakers)
        print("stopped.")


def shut_down(dongle: RtlTcpDongle, speakers: subprocess.Popen) -> None:
    """Stop both child processes without deadlocking on a stalled stream.

    `rtl_tcp` can be parked inside a write to a socket nobody is draining any
    more, where a polite SIGTERM may never be acted on. `RtlTcpDongle.close()`
    drops the connection first to break that write, then terminates and finally
    kills the server. `play` gets its stdin closed so it can drain what it
    already holds.
    """
    dongle.close()

    if speakers.stdin:
        try:
            speakers.stdin.close()  # lets `play` drain what is already buffered
        except BrokenPipeError:
            pass

    try:
        speakers.wait(timeout=SHUTDOWN_GRACE_S)
    except subprocess.TimeoutExpired:
        speakers.kill()
        speakers.wait()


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
        help="also show a live oscilloscope of the decoded audio (needs matplotlib)",
    )
    return parser.parse_args(argv)


def run_with_scope(
    station_hz: int,
    gain_db: float | str,
    receiver: FmReceiver,
    seconds: float | None,
    stop: StopRequest,
) -> int:
    """Play on a worker thread while the oscilloscope owns the main thread.

    macOS will only run a GUI event loop on the main thread, and the audio pump
    must never wait for a redraw, so the two swap places compared to the plain
    CLI: the receiver moves to a background thread and hands finished audio
    blocks over through a single slot.
    """
    try:
        from audio_scope import AudioScope, LatestAudioBlock
    except ImportError as error:
        print(
            f"error: --scope needs matplotlib ({error}).\n"
            "    .venv/bin/python3 -m pip install matplotlib",
            file=sys.stderr,
        )
        return 2

    latest_block = LatestAudioBlock()
    tune = TuneRequest(station_hz)

    def pump_audio() -> None:
        try:
            receive_until_interrupted(
                station_hz, gain_db, receiver, seconds, stop,
                latest_block.publish, tune,
            )
        finally:
            stop.request()  # closes the window if playback ended on its own

    receiver_thread = threading.Thread(target=pump_audio, name="fm-receiver", daemon=True)
    receiver_thread.start()

    # The slider hands back MHz and the station-to-hardware conversion happens
    # here, through the same function the --station flag uses.
    AudioScope(
        LIVE_AUDIO_SAMPLE_RATE_HZ,
        station_hz / 1e6,
        latest_block,
        stop,
        on_tune=lambda station_mhz: tune.request(station_hz_from_mhz(station_mhz)),
    ).run()
    receiver_thread.join(timeout=SCOPE_JOIN_TIMEOUT_S)
    return 0


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    gain_db = "auto" if str(arguments.gain).lower() == "auto" else float(arguments.gain)
    station_hz = station_hz_from_mhz(arguments.station)

    receiver = FmReceiver(volume=arguments.volume)
    stop = StopRequest()
    stop.install_handlers()  # here, because this is the main thread

    if arguments.scope:
        return run_with_scope(station_hz, gain_db, receiver, arguments.seconds, stop)

    receive_until_interrupted(station_hz, gain_db, receiver, arguments.seconds, stop)
    return 0


if __name__ == "__main__":
    sys.exit(main())
