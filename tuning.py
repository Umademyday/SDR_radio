#!/usr/bin/env python3
"""A broadcast-FM station: which one is tuned, and how it is written down.

Two things live here. `Station` is the one place a frequency changes
representation. `TuningDial` is the policy for choosing one -- what the slider
does, with no slider in it.


A station gets written three ways in this project -- as megahertz on the command
line, as a position on the tuning slider, and as whole hertz on the wire to the
tuner -- and every conversion between them is a chance to be slightly wrong. So
there is one type that owns all of them.

What this is protecting against, concretely:

* **Binary floating point.** Every conversion into Hz rounds rather than
  truncates. Note the reason is *not* the one this project used to record:
  `88.2 * 1e6` is exactly `88200000.0`, and every one of the 206 stations on the
  100 kHz raster is exactly representable, so truncation would be safe for all
  of them. It is arbitrary frequencies that bite -- about half of all in-band
  floats land a hertz low under `int()` (`104.8106479562635 * 1e6` truncates to
  104,810,647). Rounding costs nothing and is right for any input.
* **Drift off the grid.** Broadcast FM is allocated on a 100 kHz raster, so the
  slider works in whole *ticks* and never in megahertz floats: dragging it
  cannot accumulate error.
* **Two places disagreeing.** The `--station` flag and the slider used to
  convert megahertz to hertz with separate arithmetic, in separate modules, one
  of which also held its own copy of the band limits.

**There is no offset tuning in this receiver**: the DSP assumes the wanted
station sits at 0 Hz, so the tuner is parked directly on it. If an IF offset is
ever added, it belongs in this module and nowhere else.

Imports nothing, so the GUI and the receiver can both use it.
"""

from __future__ import annotations

from dataclasses import dataclass

HZ_PER_MHZ = 1_000_000
TUNING_STEP_HZ = 100_000  # the raster broadcast FM is allocated on

# The band, as hertz. Europe's broadcast FM band is 87.5 to 108.0 MHz, which is
# ticks 875 to 1080 -- the whole chain is built for it: 1.8 MS/s of bandwidth,
# +/-75 kHz deviation and 50 us de-emphasis all assume broadcast FM.
FM_BAND_MIN_HZ = 87_500_000
FM_BAND_MAX_HZ = 108_000_000


class StationOutOfBandError(ValueError):
    """A frequency outside the broadcast FM band this receiver is built for."""


@dataclass(frozen=True, order=True)
class Station:
    """A broadcast frequency, held as whole hertz.

    Hertz is the canonical form rather than the tick, so a station that is not
    on the 100 kHz raster -- `--station 88.25`, say -- is still tuned exactly
    rather than being silently snapped to its neighbour. `tick` is then the
    nearest slider position, which is all the slider needs.
    """

    hz: int

    def __post_init__(self) -> None:
        if not FM_BAND_MIN_HZ <= self.hz <= FM_BAND_MAX_HZ:
            raise StationOutOfBandError(
                f"{self.hz / HZ_PER_MHZ:.3f} MHz is outside the broadcast FM band "
                f"({FM_BAND_MIN_HZ / HZ_PER_MHZ:.1f}-{FM_BAND_MAX_HZ / HZ_PER_MHZ:.1f} MHz), "
                "which is the only band this receiver can demodulate."
            )

    @classmethod
    def from_mhz(cls, station_mhz: float) -> Station:
        """From megahertz, as typed on the command line. Rounds, never truncates."""
        return cls(int(round(station_mhz * HZ_PER_MHZ)))

    @classmethod
    def from_tick(cls, tick: int) -> Station:
        """From a slider position: whole 100 kHz steps, exact by construction."""
        return cls(int(tick) * TUNING_STEP_HZ)

    @property
    def tick(self) -> int:
        """The nearest slider position. Exact for any station on the raster."""
        return int(round(self.hz / TUNING_STEP_HZ))

    @property
    def mhz(self) -> float:
        return self.hz / HZ_PER_MHZ

    @property
    def label(self) -> str:
        """How a station is written for a human: "88.2 MHz".

        One decimal for anything on the raster, which is every real station;
        more only when a station actually needs them, so a hand-typed
        `--station 88.25` is not displayed as 88.2.
        """
        digits = f"{self.mhz:.3f}".rstrip("0")
        return f"{digits}0 MHz" if digits.endswith(".") else f"{digits} MHz"

    def stepped(self, steps: int) -> Station:
        """The station `steps` raster positions away, clamped to the band.

        Clamping rather than refusing is what makes a key press at the end of
        the band a no-op: the tick does not change, so nothing downstream sees
        a retune request at all.
        """
        tick = self.tick + steps
        lowest, highest = min_tick(), max_tick()
        return Station.from_tick(max(lowest, min(highest, tick)))


def min_tick() -> int:
    """Lowest slider position in the band (875 = 87.5 MHz)."""
    return FM_BAND_MIN_HZ // TUNING_STEP_HZ


def max_tick() -> int:
    """Highest slider position in the band (1080 = 108.0 MHz)."""
    return FM_BAND_MAX_HZ // TUNING_STEP_HZ


class TuningDial:
    """Which station is tuned, and whether a new selection warrants a retune.

    This is the tuning slider's behaviour with the widget taken out. It used to
    sit inside `AudioScope`, below a `pyplot.subplots()` call, so none of it
    could be asserted without opening a real window -- and it is exactly where a
    retune bug would live. The conversion functions above are pure and easy to
    check; this is the part with state in it.

    The widget remains the source of truth for where the handle *is*. The dial
    only knows what is currently *tuned*, and every method returns `None` to
    mean "nothing to do" -- which is what keeps a pointless retune off the wire
    when the handle is dragged away and back again. That matters more than it
    looks: a retune discards two blocks and resets every filter in the chain.
    """

    def __init__(self, applied: Station) -> None:
        self._applied = applied

    @property
    def applied(self) -> Station:
        """The station currently playing."""
        return self._applied

    def select(self, tick: int) -> Station | None:
        """A station chosen outright -- a drag that has just been released.

        `None` when it is the station already playing.
        """
        station = Station.from_tick(tick)
        if station == self._applied:
            return None
        self._applied = station
        return station

    def step(self, from_tick: int, steps: int) -> Station | None:
        """One raster position from where the handle is -- an arrow key.

        `Station.stepped` clamps at the band edges, so a press at either end
        lands on the tick already applied and this returns `None`. No bounds
        check is needed by the caller.
        """
        return self.select(Station.from_tick(from_tick).stepped(steps).tick)
