"""Seconds per named step of a run."""

from __future__ import annotations

from typing import Callable
import time


class StepClock:
    def __init__(self, say: Callable[[str], None] | None = None):
        self.laps: dict[str, float] = {}
        self._say = say
        self._last = time.perf_counter()

    def lap(self, step: str) -> float:
        """Names what was done since the last call and returns its seconds; a step named twice adds up."""
        now = time.perf_counter()
        seconds = now - self._last
        self._last = now
        self.laps[step] = round(self.laps.get(step, 0.0) + seconds, 3)
        if self._say is not None:
            self._say(f"step {step}: {seconds:.1f} s")
        return seconds
