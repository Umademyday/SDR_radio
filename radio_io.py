#!/usr/bin/env python3
"""The hardware and subprocess edge of the live receiver.

`play_fm.py` used to open the dongle and the speakers itself, which meant the
receive loop could only ever run with a real RTL-SDR on the USB bus and a real
audio device attached. Everything interesting in that loop -- the retune dance,
the end-of-stream exit, the block accounting, the teardown -- was unreachable
without hardware.

This module is the seam that fixes that. It defines what the receive loop needs
from the outside world, as two small protocols, and the adapters that satisfy
them in production:

    IqSource          where a block of raw CU8 I/Q comes from
    TunableIqSource   an IqSource whose tuner can also be moved
    AudioSink         where finished PCM audio goes

    RtlTcpDongle      the real radio, retunable while streaming
    CaptureFileSource a recorded .cu8 capture, replayed block by block
    SoxAudioSink      the Mac's speakers, through sox's `play`

Two adapters on each side is what makes the seam real rather than hypothetical:
the dongle and a capture file on the input, the speakers and (in the tests) a
recording sink on the output.

Everything crossing the seam on the input side is **raw CU8 bytes**, not complex
samples, because that is what the hardware actually produces: `rtl_tcp` and a
recorded capture emit byte-for-byte the same thing, so `fm_dsp.cu8_bytes_to_iq`
stays the single reader for both receivers. The 8-bit quantisation a synthetic
source has to perform is not a loss of fidelity -- the RTL2832U's ADC is 8-bit.

Imports from `fm_dsp` only, so no cycle appears.
"""

from __future__ import annotations

import socket
import struct
import subprocess
import time
from pathlib import Path
from typing import IO, Protocol, runtime_checkable

import numpy as np

from fm_dsp import BYTES_PER_COMPLEX_SAMPLE, CAPTURE_SAMPLE_RATE_HZ

# rtl_tcp control protocol: a one-byte command followed by a big-endian uint32.
RTL_TCP_SET_FREQUENCY = 0x01
RTL_TCP_SET_SAMPLE_RATE = 0x02
RTL_TCP_SET_GAIN_MODE = 0x03  # 0 = let the tuner decide, 1 = manual
RTL_TCP_SET_GAIN = 0x04  # tenths of a dB
RTL_TCP_HEADER_BYTES = 12  # "RTL0", tuner type, gain count
RTL_TCP_STARTUP_TIMEOUT_S = 15.0
TENTHS_OF_A_DB = 10

SHUTDOWN_GRACE_S = 2.0  # how long a child gets to exit before it is killed


# --- what the receive loop needs from the outside world ----------------------


class IqSource(Protocol):
    """A stream of raw CU8 I/Q, handed over one fixed-size block at a time.

    `block_bytes` is how many bytes a full block is, so a caller can tell a
    whole block from the short one that marks the end of the stream without
    doing the arithmetic itself. The block *size* is a receiver concern --
    it has to keep both decimators in phase -- so it is chosen by whoever
    constructs the source, not by the source.
    """

    block_bytes: int

    def read_block(self) -> bytes:
        """The next block, or fewer bytes than `block_bytes` at end of stream."""
        ...

    def close(self) -> None:
        ...


@runtime_checkable
class TunableIqSource(IqSource, Protocol):
    """An `IqSource` that can also be moved to another station mid-stream.

    Deliberately a separate protocol: a recorded capture cannot retune, and a
    `tune_to` that quietly did nothing would be worse than not having one --
    the retune path discards two blocks and resets every filter, so a silent
    no-op would drop 82 ms of audio for no reason. Runtime-checkable so the
    receive loop can refuse a retune with a sentence instead of an
    `AttributeError` from three frames down.
    """

    def tune_to(self, station_hz: int) -> None:
        ...


class AudioSink(Protocol):
    """Where finished PCM audio goes.

    Takes int16 arrays rather than bytes: the conversion to bytes is a detail
    of whatever is on the other end, and keeping arrays means a recording sink
    can simply accumulate them.
    """

    def write(self, pcm16: np.ndarray) -> None:
        ...

    def close(self) -> None:
        ...


def read_exactly(stream: IO[bytes], byte_count: int) -> bytes:
    """Read a whole block, since a pipe or socket may hand back short reads.

    Returns fewer bytes than asked only when the stream has ended.
    """
    chunks: list[bytes] = []
    remaining = byte_count
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break  # the stream ended
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


# --- the real radio -----------------------------------------------------------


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
    file, which is why `CaptureFileSource` below can stand in for this one.
    """

    def __init__(self, station_hz: int, gain_db: float | str, block_samples: int) -> None:
        self.block_bytes = block_samples * BYTES_PER_COMPLEX_SAMPLE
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
        self._stream = self._socket.makefile("rb")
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

    def read_block(self) -> bytes:
        return read_exactly(self._stream, self.block_bytes)

    def tune_to(self, station_hz: int) -> None:
        """Retune without reopening the device. Safe only between I/Q blocks."""
        self._send(RTL_TCP_SET_FREQUENCY, int(station_hz))

    def close(self) -> None:
        """Drop the connection first, so a blocked server write cannot hang us."""
        for closeable in (self._stream, self._socket):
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


# --- a recorded capture, replayed ---------------------------------------------


class CaptureFileSource:
    """Replay a recorded CU8 capture block by block, in place of the dongle.

    Deliberately unpaced: blocks are handed over as fast as the file reads,
    because that is what makes a test finish in milliseconds rather than in
    real time. Replaying a capture to the speakers still comes out at the right
    speed anyway, because sox's `play` stops draining its pipe once its buffer
    is full and the loop blocks on the write.
    """

    def __init__(self, capture_path: Path, block_samples: int) -> None:
        self.block_bytes = block_samples * BYTES_PER_COMPLEX_SAMPLE
        self._file = open(capture_path, "rb")

    def read_block(self) -> bytes:
        return read_exactly(self._file, self.block_bytes)

    def close(self) -> None:
        self._file.close()


# --- the speakers --------------------------------------------------------------


class SoxAudioSink:
    """The Mac's speakers, through sox's `play` reading raw PCM from its stdin.

    The sample rate is passed in rather than imported: the sink's job is to
    play what it is handed at the rate it is told, and the rate the live chain
    happens to land on belongs to the receiver.
    """

    def __init__(self, sample_rate_hz: int) -> None:
        command = [
            "play", "-q",
            "-t", "raw",
            "-r", str(sample_rate_hz),
            "-e", "signed",
            "-b", "16",
            "-c", "1",
            "-",
        ]
        try:
            self._player = subprocess.Popen(command, stdin=subprocess.PIPE)
        except FileNotFoundError:
            raise SystemExit(
                "error: `play` not found. Install sox with:  brew install sox"
            )
        assert self._player.stdin is not None  # stdin=PIPE guarantees it
        self._stdin = self._player.stdin

    def write(self, pcm16: np.ndarray) -> None:
        self._stdin.write(pcm16.tobytes())

    def close(self) -> None:
        """Close stdin so `play` drains what it already holds, then reap it."""
        try:
            self._stdin.close()
        except BrokenPipeError:
            pass
        try:
            self._player.wait(timeout=SHUTDOWN_GRACE_S)
        except subprocess.TimeoutExpired:
            self._player.kill()
            self._player.wait()
