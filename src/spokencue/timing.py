"""Motion as a pure function of time: easing curves, progress, visibility and keyframes.

Every function gives the same answer for the same time, so frames can be drawn in any order and
by several processes.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from itertools import pairwise
from typing import Any

__all__ = ["EASINGS", "Track", "bezier", "clamp", "ease", "progress", "visible", "wiggle"]

Curve = Callable[[float], float]


def clamp(x: float, low: float = 0.0, high: float = 1.0) -> float:
    """Keep x between low and high."""
    return low if x < low else high if x > high else x


def _power(n: int) -> tuple[Curve, Curve, Curve]:
    def ease_in(t: float) -> float:
        return float(t**n)

    def ease_out(t: float) -> float:
        return float(1 - (1 - t) ** n)

    def ease_in_out(t: float) -> float:
        return float(2 ** (n - 1) * t**n if t < 0.5 else 1 - (2 - 2 * t) ** n / 2)

    return ease_in, ease_out, ease_in_out


def _out_back(overshoot: float) -> Curve:
    def curve(t: float) -> float:
        u = t - 1
        return 1 + (overshoot + 1) * u**3 + overshoot * u**2

    return curve


def _in_back(t: float) -> float:
    return 2.70158 * t**3 - 1.70158 * t**2


def _out_expo(t: float) -> float:
    return 1.0 if t >= 1 else float(1 - 2 ** (-10 * t))


def _in_expo(t: float) -> float:
    return 0.0 if t <= 0 else float(2 ** (10 * t - 10))


def _elastic(t: float) -> float:
    if t <= 0 or t >= 1:
        return clamp(t)
    return float(2 ** (-10 * t) * math.sin((t * 10 - 0.75) * (2 * math.pi) / 3) + 1)


def bezier(x1: float, y1: float, x2: float, y2: float) -> Curve:
    """An easing curve from the four numbers of a CSS ``cubic-bezier()``."""

    def axis(t: float, a: float, b: float) -> float:
        return ((1 - 3 * b + 3 * a) * t + (3 * b - 6 * a)) * t * t + 3 * a * t

    def curve(x: float) -> float:
        if x <= 0 or x >= 1:
            return clamp(x)
        low, high, t = 0.0, 1.0, x
        for _ in range(30):
            at = axis(t, x1, x2)
            if abs(at - x) < 1e-6:
                break
            if at < x:
                low = t
            else:
                high = t
            t = (low + high) / 2
        return axis(t, y1, y2)

    return curve


_in2, _out2, _inout2 = _power(2)
_in3, _out3, _inout3 = _power(3)
_in4, _out4, _inout4 = _power(4)

EASINGS: dict[str, Curve] = {
    "linear": lambda t: t,
    "in": _in3,
    "out": _out3,
    "inout": _inout3,
    "in2": _in2,
    "out2": _out2,
    "inout2": _inout2,
    "in4": _in4,
    "out4": _out4,
    "inout4": _inout4,
    "inexpo": _in_expo,
    "outexpo": _out_expo,
    "inback": _in_back,
    "back": _out_back(1.70158),
    "backhard": _out_back(2.6),
    "elastic": _elastic,
    "settle": bezier(0.16, 1.0, 0.3, 1.0),
    "snap": bezier(0.65, 0.0, 0.35, 1.0),
}

Easing = str | Curve


def ease(curve: Easing, t: float) -> float:
    """Apply a curve, by name or as a function, to t clamped to 0..1.

    Named curves are exactly 0 up to the start and exactly 1 from the end on.
    """
    if not isinstance(curve, str):
        return curve(clamp(t))
    if curve not in EASINGS:
        raise ValueError(f"unknown easing {curve!r}; choose from {', '.join(EASINGS)}")
    return clamp(t) if t <= 0 or t >= 1 else EASINGS[curve](t)


def progress(t: float, start: float, length: float, curve: Easing = "out") -> float:
    """Eased 0..1 progress of a motion that starts at ``start`` and lasts ``length`` seconds."""
    if length <= 0:
        return 1.0 if t >= start else 0.0
    return ease(curve, (t - start) / length)


def visible(
    t: float, start: float, end: float, fade_in: float = 0.25, fade_out: float = 0.25
) -> float:
    """Opacity of something on screen from ``start`` to ``end``, with its fades inside that time."""
    if t < start or t > end:
        return 0.0
    return min(progress(t, start, fade_in, "out"), 1 - progress(t, end - fade_out, fade_out, "in"))


class Track:
    """A value with keyframes: ``Track([(0, 0), (1.5, 100, "back")])(t)``.

    Each key is ``(time, value)`` or ``(time, value, curve)``. The curve eases into that key.
    Values are numbers or equally long tuples of numbers.
    """

    def __init__(self, keys: Iterable[tuple[Any, ...]]) -> None:
        self.keys = sorted(keys, key=lambda k: k[0])
        if not self.keys:
            raise ValueError("a Track needs at least one key")

    def __call__(self, t: float) -> Any:
        keys = self.keys
        if t <= keys[0][0]:
            return keys[0][1]
        for before, after in pairwise(keys):
            if t < after[0]:
                curve = after[2] if len(after) > 2 else "inout"
                u = progress(t, before[0], after[0] - before[0], curve)
                a, b = before[1], after[1]
                if isinstance(a, (tuple, list)):
                    return tuple(p + (q - p) * u for p, q in zip(a, b))
                return a + (b - a) * u
        return keys[-1][1]


def _noise(x: float, seed: int) -> float:
    def value(n: int) -> float:
        n = (n * 374761393 + seed * 668265263) & 0xFFFFFFFF
        n = (n ^ (n >> 13)) * 1274126177 & 0xFFFFFFFF
        return ((n ^ (n >> 16)) & 0xFFFF) / 32767.5 - 1.0

    i = math.floor(x)
    f = x - i
    u = f * f * (3 - 2 * f)
    return value(i) * (1 - u) + value(i + 1) * u


def wiggle(t: float, per_second: float = 1.0, amount: float = 1.0, seed: int = 0) -> float:
    """Smooth random movement around zero that is the same on every render."""
    slow = _noise(t * per_second, seed)
    fast = _noise(t * per_second * 2.1, seed + 17)
    return (slow + fast / 2) / 1.5 * amount
