"""Repetition counting with a phase state machine.

Lower body (squats and lunges share one counter): the signal is the SMALLER knee angle
(the front knee in a lunge, either knee in a squat).
    STANDING --(angle < start)--> DESCENDING --(angle < bottom)--> BOTTOM
    BOTTOM --(angle rising)--> ASCENDING --(angle > stand)--> STANDING  => one repetition
A cycle that never reaches `bottom` is a partial movement and is NOT counted (it is
reported as `partial`). Hysteresis, smoothing and a minimum duration stop jitter from
counting twice. Push-ups use the same machine on the elbow angle (rule-based only).
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class CounterConfig:
    stand: float = 155.0     # above this = standing (or arms extended for push-ups)
    start: float = 145.0     # below this = a movement has started
    bottom: float = 125.0    # must go below this for the cycle to count as a repetition
    min_frames: int = 8      # shortest valid repetition (~0.3 s at 25 FPS)
    max_frames: int = 300    # longer cycles are discarded (person paused mid-movement)
    smooth: float = 0.4      # exponential smoothing factor for the angle (0..1, higher = less smoothing)


LOWER_BODY = CounterConfig()
PUSH_UP = CounterConfig(stand=150.0, start=140.0, bottom=110.0)


@dataclass
class RepEvent:
    start: int
    end: int
    min_angle: float
    valid: bool  # False = partial movement (did not reach the bottom threshold)


@dataclass
class RepetitionCounter:
    cfg: CounterConfig = field(default_factory=CounterConfig)
    phase: str = "STANDING"
    count: int = 0
    partial: int = 0
    _ema: float = None
    _start: int = None
    _min: float = 999.0
    _reached_bottom: bool = False

    def reset_tracking(self):
        """Call when the pose is lost: abandon the current cycle, keep the totals."""
        self.phase, self._ema, self._start, self._min, self._reached_bottom = "STANDING", None, None, 999.0, False

    def update(self, angle, frame_idx):
        """Feed one frame's angle (degrees). Returns a RepEvent when a cycle ends, else None."""
        if angle is None or not np.isfinite(angle):
            return None
        self._ema = angle if self._ema is None else self.cfg.smooth * angle + (1 - self.cfg.smooth) * self._ema
        a, c = self._ema, self.cfg
        if self.phase == "STANDING":
            if a < c.start:
                self.phase, self._start, self._min, self._reached_bottom = "DESCENDING", frame_idx, a, False
            return None
        self._min = min(self._min, a)
        if a < c.bottom:
            self._reached_bottom = True
        if self.phase == "DESCENDING" and self._reached_bottom:
            self.phase = "BOTTOM"
        elif self.phase == "BOTTOM" and a > self._min + 10:
            self.phase = "ASCENDING"
        if a > c.stand:  # back to standing: close the cycle
            n = frame_idx - self._start
            valid = self._reached_bottom and c.min_frames <= n <= c.max_frames
            ev = RepEvent(self._start, frame_idx, float(self._min), valid)
            if valid:
                self.count += 1
            elif self._reached_bottom or n >= c.min_frames:
                self.partial += 1
            self.phase, self._start = "STANDING", None
            return ev
        if frame_idx - self._start > c.max_frames:
            self.reset_tracking()
        return None
