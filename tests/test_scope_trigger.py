"""The oscilloscope trigger, and the cross-module invariant it depends on.

The trigger needs two windows of audio in every block: one window of candidate
start points, one to draw from whichever is chosen. The receiver's block size
and the scope's window are set in different modules -- `audio_scope` cannot see
`play_fm.READ_BLOCK_SAMPLES` without creating an import cycle -- so that
relationship used to live only in a comment in each file, with a 48-sample
margin and no check.
"""

from __future__ import annotations

import numpy as np
import pytest

from audio_scope import (
    SCOPE_WINDOW_S,
    latest_window,
    minimum_block_samples,
    require_triggerable_block,
    triggered_window,
    window_sample_count,
)
from fm_dsp import INT16_MAX
from play_fm import (
    AUDIO_SAMPLES_PER_BLOCK,
    LIVE_AUDIO_SAMPLE_RATE_HZ,
    READ_BLOCK_SAMPLE_MULTIPLE,
    READ_BLOCK_SAMPLES,
)

WINDOW_SAMPLES = window_sample_count(LIVE_AUDIO_SAMPLE_RATE_HZ)
TONE_HZ = 1_000.0
TONE_AMPLITUDE = 0.9
PHASES_TRIED = 8


def tone_block(sample_count: int, phase_offset: int = 0) -> np.ndarray:
    """A steady 1 kHz tone as int16 PCM, started `phase_offset` samples in."""
    sample_index = np.arange(sample_count) + phase_offset
    tone = np.sin(2.0 * np.pi * TONE_HZ * sample_index / LIVE_AUDIO_SAMPLE_RATE_HZ)
    return np.round(tone * TONE_AMPLITUDE * INT16_MAX).astype(np.int16)


# --- the invariant between the two modules -----------------------------------


def test_the_shipped_block_is_triggerable_with_48_samples_to_spare() -> None:
    """The margin, stated rather than implied."""
    assert AUDIO_SAMPLES_PER_BLOCK == 2_048
    assert minimum_block_samples(WINDOW_SAMPLES) == 2_000
    assert AUDIO_SAMPLES_PER_BLOCK - minimum_block_samples(WINDOW_SAMPLES) == 48
    require_triggerable_block(AUDIO_SAMPLES_PER_BLOCK, WINDOW_SAMPLES)  # must not raise


def test_one_step_down_the_block_grid_is_refused() -> None:
    """The failure this guards: 69,120 samples still satisfies every other rule.

    It is a multiple of 4,608, so `require_valid_block_size` accepts it and both
    decimators keep their phase -- but it yields 1,920 audio samples, under the
    trigger's 2,000, and the only symptom used to be the trace sliding sideways.
    """
    one_step_down = READ_BLOCK_SAMPLES - READ_BLOCK_SAMPLE_MULTIPLE
    assert one_step_down % READ_BLOCK_SAMPLE_MULTIPLE == 0  # passes the other check
    audio_samples = one_step_down // 36
    assert audio_samples == 1_920

    with pytest.raises(ValueError, match="too few for a"):
        require_triggerable_block(audio_samples, WINDOW_SAMPLES)


def test_the_refusal_says_what_to_change() -> None:
    with pytest.raises(ValueError, match="READ_BLOCK_SAMPLES"):
        require_triggerable_block(1_920, WINDOW_SAMPLES)


def test_exactly_two_windows_is_enough() -> None:
    require_triggerable_block(minimum_block_samples(WINDOW_SAMPLES), WINDOW_SAMPLES)


def test_one_sample_short_of_two_windows_is_not() -> None:
    with pytest.raises(ValueError):
        require_triggerable_block(minimum_block_samples(WINDOW_SAMPLES) - 1, WINDOW_SAMPLES)


def test_the_window_is_twenty_milliseconds_of_the_live_audio_rate() -> None:
    assert SCOPE_WINDOW_S == 0.020
    assert WINDOW_SAMPLES == 1_000


# --- what the trigger does with the audio ------------------------------------


def test_triggering_holds_the_trace_still_while_untriggered_wanders() -> None:
    """Why the trigger exists, measured across block phases.

    Untriggered, the window starts wherever the block happened to end, so the
    first drawn sample takes a different value every frame and a steady tone
    reads as jitter. Triggered, it starts at a rising zero crossing every time.
    """
    untriggered = [
        latest_window(tone_block(AUDIO_SAMPLES_PER_BLOCK, phase * 256), WINDOW_SAMPLES)[0]
        for phase in range(PHASES_TRIED)
    ]
    triggered = [
        triggered_window(tone_block(AUDIO_SAMPLES_PER_BLOCK, phase * 256), WINDOW_SAMPLES)[0]
        for phase in range(PHASES_TRIED)
    ]

    untriggered_spread = max(untriggered) - min(untriggered)
    triggered_spread = max(triggered) - min(triggered)

    assert untriggered_spread > 1.5  # wanders across most of -1..+1
    assert triggered_spread < 0.05  # pinned to a zero crossing
    assert all(abs(first) < 0.05 for first in triggered)


def test_a_triggered_window_starts_on_a_rising_edge() -> None:
    window = triggered_window(tone_block(AUDIO_SAMPLES_PER_BLOCK), WINDOW_SAMPLES)
    assert window[0] <= 0.0 < window[1]


def test_a_triggered_window_is_exactly_one_window_long() -> None:
    window = triggered_window(tone_block(AUDIO_SAMPLES_PER_BLOCK), WINDOW_SAMPLES)
    assert window.size == WINDOW_SAMPLES


def test_a_block_too_short_to_trigger_raises_instead_of_degrading_quietly() -> None:
    """The silent fallback this candidate removed."""
    too_short = tone_block(minimum_block_samples(WINDOW_SAMPLES) - 1)

    with pytest.raises(ValueError, match="cannot be triggered against"):
        triggered_window(too_short, WINDOW_SAMPLES)


def test_silence_still_falls_back_to_the_newest_samples() -> None:
    """Silence has no rising crossing, and that is not an error."""
    silence = np.zeros(AUDIO_SAMPLES_PER_BLOCK, dtype=np.int16)

    window = triggered_window(silence, WINDOW_SAMPLES)

    assert window.size == WINDOW_SAMPLES
    assert not window.any()


def test_a_block_with_no_rising_edge_falls_back_rather_than_raising() -> None:
    """Entirely negative audio: plenty of samples, no rising zero crossing."""
    negative = np.full(AUDIO_SAMPLES_PER_BLOCK, -1_000, dtype=np.int16)

    window = triggered_window(negative, WINDOW_SAMPLES)

    assert window.size == WINDOW_SAMPLES
    assert np.allclose(window, -1_000 / INT16_MAX)


# --- the guard fires before a window is opened --------------------------------


def test_constructing_the_scope_with_a_mis_sized_block_refuses_early() -> None:
    """The refusal must land before `pyplot.subplots`, not after a window exists."""
    import matplotlib

    matplotlib.use("Agg")  # headless: no window should be created either way
    from matplotlib import pyplot

    from audio_scope import AudioScope, LatestAudioBlock
    from play_fm import StopRequest
    from tuning import Station

    figures_before = len(pyplot.get_fignums())

    with pytest.raises(ValueError, match="too few for a"):
        AudioScope(
            LIVE_AUDIO_SAMPLE_RATE_HZ,
            1_920,  # one step down the block grid
            Station.from_mhz(88.2),
            LatestAudioBlock(),
            StopRequest(),
        )

    assert len(pyplot.get_fignums()) == figures_before  # nothing was opened
