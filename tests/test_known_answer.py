"""End to end, against a capture whose answer is known in advance.

A sinusoid at D Hz peak deviation must decode to D/sqrt(2) rms deviation, and
the recovered audio must peak at the modulating tone. This is the check that
separates a DSP mistake from bad radio conditions, and it now runs through the
real receive loop rather than a hand-rolled script.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from conftest import (
    SYNTHETIC_PEAK_DEVIATION_HZ,
    SYNTHETIC_TONE_HZ,
    RecordingSink,
    ScriptedSource,
)
from fm_dsp import BYTES_PER_COMPLEX_SAMPLE, INT16_MAX
from play_fm import (
    LIVE_AUDIO_SAMPLE_RATE_HZ,
    READ_BLOCK_SAMPLES,
    FmReceiver,
    StopRequest,
    TuneRequest,
    receive_until_interrupted,
)
from radio_io import CaptureFileSource
from tuning import Station

EXPECTED_RMS_DEVIATION_HZ = SYNTHETIC_PEAK_DEVIATION_HZ / np.sqrt(2.0)
DEVIATION_TOLERANCE_HZ = 500.0
PEAK_TOLERANCE_HZ = 20.0


def dominant_audio_frequency_hz(blocks: list[np.ndarray]) -> float:
    """The loudest frequency in the concatenated audio, in Hz."""
    audio = np.concatenate(blocks).astype(np.float64) / INT16_MAX
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(audio.size)))
    frequencies_hz = np.fft.rfftfreq(audio.size, 1.0 / LIVE_AUDIO_SAMPLE_RATE_HZ)
    return float(frequencies_hz[int(np.argmax(spectrum))])


def test_deviation_rms_is_the_peak_deviation_over_root_two(synthetic_blocks, block_bytes) -> None:
    source = ScriptedSource(synthetic_blocks, block_bytes)
    receiver = FmReceiver(volume=0.7)

    receive_until_interrupted(
        source, RecordingSink(), receiver, None, StopRequest(), TuneRequest(Station.from_mhz(88.2))
    )

    assert abs(receiver.last_deviation_rms_hz - EXPECTED_RMS_DEVIATION_HZ) < DEVIATION_TOLERANCE_HZ


def test_the_recovered_audio_peaks_at_the_modulating_tone(synthetic_blocks, block_bytes) -> None:
    sink = RecordingSink()
    source = ScriptedSource(synthetic_blocks, block_bytes)

    receive_until_interrupted(
        source, sink, FmReceiver(volume=0.7), None, StopRequest(), TuneRequest(Station.from_mhz(88.2))
    )

    assert abs(dominant_audio_frequency_hz(sink.blocks) - SYNTHETIC_TONE_HZ) < PEAK_TOLERANCE_HZ


def test_the_whole_chain_runs_from_a_capture_file_with_no_hardware(
    synthetic_capture_path: Path, block_bytes: int
) -> None:
    """The verification the project notes describe, restored: a file, not a dongle."""
    sink = RecordingSink()
    source = CaptureFileSource(
        synthetic_capture_path, block_samples=block_bytes // BYTES_PER_COMPLEX_SAMPLE
    )

    receive_until_interrupted(
        source, sink, FmReceiver(volume=0.7), None, StopRequest(), TuneRequest(Station.from_mhz(88.2))
    )

    assert len(sink.blocks) == 3
    assert [block.size for block in sink.blocks] == [READ_BLOCK_SAMPLES // 36] * 3
    assert abs(dominant_audio_frequency_hz(sink.blocks) - SYNTHETIC_TONE_HZ) < PEAK_TOLERANCE_HZ
