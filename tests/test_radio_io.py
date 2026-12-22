"""The seam itself: what the adapters promise, and which of them can tune."""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import synthetic_cu8_bytes
from fm_dsp import BYTES_PER_COMPLEX_SAMPLE
from radio_io import (
    CaptureFileSource,
    RtlTcpDongle,
    SoxAudioSink,
    TunableIqSource,
)



def test_capture_file_source_hands_over_whole_blocks(synthetic_capture_path: Path, block_bytes: int) -> None:
    source = CaptureFileSource(synthetic_capture_path, block_samples=block_bytes // BYTES_PER_COMPLEX_SAMPLE)
    try:
        assert source.block_bytes == block_bytes
        assert [len(source.read_block()) for _ in range(3)] == [block_bytes] * 3
    finally:
        source.close()


def test_capture_file_source_returns_a_short_block_at_end_of_stream(
    synthetic_capture_path: Path, block_bytes: int
) -> None:
    """The loop's end-of-stream test is `len(block) < block_bytes`, nothing else."""
    source = CaptureFileSource(synthetic_capture_path, block_samples=block_bytes // BYTES_PER_COMPLEX_SAMPLE)
    try:
        for _ in range(3):
            source.read_block()
        assert source.read_block() == b""
    finally:
        source.close()


def test_block_bytes_is_derived_from_the_block_size_it_was_given(tmp_path: Path) -> None:
    capture_path = tmp_path / "tiny.cu8"
    capture_path.write_bytes(b"\x00" * 64)
    source = CaptureFileSource(capture_path, block_samples=8)
    try:
        assert source.block_bytes == 8 * BYTES_PER_COMPLEX_SAMPLE
    finally:
        source.close()


def test_a_recorded_capture_is_not_tunable(synthetic_capture_path: Path) -> None:
    """The distinction the retune guard relies on, checked at runtime."""
    source = CaptureFileSource(synthetic_capture_path, block_samples=8)
    try:
        assert not isinstance(source, TunableIqSource)
    finally:
        source.close()


@pytest.mark.parametrize("source_class", [RtlTcpDongle, CaptureFileSource])
@pytest.mark.parametrize("method", ["read_block", "close"])
def test_both_sources_define_every_iq_source_method(source_class: type, method: str) -> None:
    """Checked on the classes, because constructing a dongle needs hardware.

    `block_bytes` is an instance attribute and so cannot be seen here; the
    constructed-source tests above cover it.
    """
    assert callable(getattr(source_class, method))


def test_a_constructed_capture_source_satisfies_iq_source(synthetic_capture_path: Path) -> None:
    """The full protocol, `block_bytes` included, on a real instance."""
    source = CaptureFileSource(synthetic_capture_path, block_samples=8)
    try:
        assert isinstance(source.block_bytes, int)
        assert callable(source.read_block) and callable(source.close)
    finally:
        source.close()


def test_only_the_dongle_can_tune() -> None:
    assert hasattr(RtlTcpDongle, "tune_to")
    assert not hasattr(CaptureFileSource, "tune_to")


def test_the_sox_sink_defines_the_audio_sink_methods() -> None:
    assert callable(SoxAudioSink.write) and callable(SoxAudioSink.close)


def test_the_synthetic_capture_is_valid_cu8(block_bytes: int) -> None:
    """Two bytes per complex sample, so a capture's length must be even."""
    raw = synthetic_cu8_bytes(block_count=1)
    assert len(raw) == block_bytes
    assert len(raw) % BYTES_PER_COMPLEX_SAMPLE == 0
