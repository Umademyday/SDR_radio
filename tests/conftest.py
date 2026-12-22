"""Test doubles and the synthetic capture the whole suite is built on.

Nothing here touches hardware. The point of the `IqSource` / `AudioSink` seam
is that the receive loop can be driven from a capture with a known answer, so
"my DSP is wrong" stays separable from "the radio conditions are bad" -- the
same approach the offline decoder was verified with.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# The project uses a flat layout: the modules under test sit in the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fm_dsp import BYTES_PER_COMPLEX_SAMPLE, CAPTURE_SAMPLE_RATE_HZ, CU8_ZERO_LEVEL
from play_fm import READ_BLOCK_SAMPLES

SYNTHETIC_TONE_HZ = 1_000.0
SYNTHETIC_PEAK_DEVIATION_HZ = 50_000.0
CU8_AMPLITUDE = 127.0  # keeps 127.5 +/- 127 inside 0..255


def synthetic_cu8_bytes(
    block_count: int,
    tone_hz: float = SYNTHETIC_TONE_HZ,
    deviation_hz: float = SYNTHETIC_PEAK_DEVIATION_HZ,
) -> bytes:
    """A centred FM carrier modulated by one tone, packed exactly as rtl_sdr writes.

    The known answer: a sinusoid at `deviation_hz` peak deviation must come back
    out of the discriminator with an rms deviation of `deviation_hz / sqrt(2)`,
    and the recovered audio must peak at `tone_hz`. That single relationship
    catches every scaling error in the chain.
    """
    sample_count = block_count * READ_BLOCK_SAMPLES
    seconds = np.arange(sample_count) / CAPTURE_SAMPLE_RATE_HZ
    tone = np.sin(2.0 * np.pi * tone_hz * seconds)

    # Frequency modulation is the integral of the message in the phase.
    phase_rad = 2.0 * np.pi * deviation_hz * np.cumsum(tone) / CAPTURE_SAMPLE_RATE_HZ

    interleaved = np.empty(2 * sample_count)
    interleaved[0::2] = np.cos(phase_rad)
    interleaved[1::2] = np.sin(phase_rad)

    quantised = np.round(CU8_ZERO_LEVEL + CU8_AMPLITUDE * interleaved)
    return quantised.clip(0, 255).astype(np.uint8).tobytes()


def split_into_blocks(raw: bytes, block_bytes: int) -> list[bytes]:
    return [raw[start : start + block_bytes] for start in range(0, len(raw), block_bytes)]


class RecordingSink:
    """An `AudioSink` that keeps what it is handed instead of playing it.

    Blocks are stored by reference, not copied, so a test can assert that the
    array published to the oscilloscope is the very same object that was played.
    """

    def __init__(self) -> None:
        self.blocks: list[np.ndarray] = []
        self.closed = False

    def write(self, pcm16: np.ndarray) -> None:
        self.blocks.append(pcm16)

    def close(self) -> None:
        self.closed = True


class ScriptedSource:
    """An `IqSource` serving prepared CU8 blocks, then end of stream.

    No `tune_to`, so it satisfies `IqSource` but not `TunableIqSource` -- which
    is exactly the case the retune guard has to refuse.
    """

    def __init__(self, blocks: list[bytes], block_bytes: int) -> None:
        self.block_bytes = block_bytes
        self.closed = False
        self.reads = 0
        self._blocks = list(blocks)

    def read_block(self) -> bytes:
        self.reads += 1
        return self._blocks.pop(0) if self._blocks else b""

    def close(self) -> None:
        self.closed = True


class TunableScriptedSource(ScriptedSource):
    """A `ScriptedSource` with a tuner, recording when each retune arrived.

    A subclass only because these are test doubles and the one added method is
    the whole difference; the production adapters share no base class.
    """

    def __init__(self, blocks: list[bytes], block_bytes: int) -> None:
        super().__init__(blocks, block_bytes)
        self.tuned_to: list[int] = []
        self.reads_at_tune: list[int] = []

    def tune_to(self, station_hz: int) -> None:
        self.tuned_to.append(station_hz)
        self.reads_at_tune.append(self.reads)


@pytest.fixture
def block_bytes() -> int:
    return READ_BLOCK_SAMPLES * BYTES_PER_COMPLEX_SAMPLE


@pytest.fixture
def synthetic_blocks(block_bytes: int) -> list[bytes]:
    """Three blocks (~123 ms) of the 1 kHz known-answer capture."""
    return split_into_blocks(synthetic_cu8_bytes(block_count=3), block_bytes)


@pytest.fixture
def synthetic_capture_path(tmp_path: Path) -> Path:
    """The same capture, written to disk so the real file adapter can read it.

    Captures are gitignored and a useful one is tens of megabytes, so the suite
    generates its own rather than depending on a recording being present.
    """
    capture_path = tmp_path / "synthetic_88_2.cu8"
    capture_path.write_bytes(synthetic_cu8_bytes(block_count=3))
    return capture_path
