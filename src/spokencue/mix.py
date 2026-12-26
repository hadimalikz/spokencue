"""Mix a voice, sound effects and music so that every effect hits on its word."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .audio import RATE, Audio, Sound, db, master, measure, read_audio, write_wav
from .plan import Cue, Music, Plan
from .transcript import Transcript

__all__ = ["Mix", "Placed", "Sounds", "mix", "mix_plan"]

_FORMATS = {".wav", ".wave", ".mp3", ".ogg", ".oga", ".opus", ".flac", ".m4a", ".aac", ".aiff"}


class Sounds:
    """Sound files by name.

    A folder gives each sound the name of its file, without a number at the end:
    ``pop.wav``, ``pop_2.wav`` and everything in the subfolder ``pop/`` are all "pop". When a name
    has several files they take turns, so that repeats do not sound the same.
    """

    def __init__(self, files: Mapping[str, Sequence[str | PathLike[str]]]) -> None:
        self.files = {name: [Path(f) for f in paths] for name, paths in files.items() if paths}
        self._loaded: dict[Path, tuple[Audio, Sound]] = {}

    @classmethod
    def folder(cls, path: str | PathLike[str]) -> Sounds:
        root = Path(path)
        if not root.is_dir():
            raise FileNotFoundError(f"no such sound folder: {root}")
        found: dict[str, list[str | PathLike[str]]] = {}
        for f in sorted(root.rglob("*")):
            if f.is_file() and f.suffix.lower() in _FORMATS:
                inside = f.relative_to(root).parts
                name = inside[0] if len(inside) > 1 else re.sub(r"[-_ ]\d+$", "", f.stem)
                found.setdefault(name, []).append(f)
        return cls(found)

    def get(self, path: Path) -> tuple[Audio, Sound]:
        """The audio of a file and its measurements. Each file is read once."""
        if path not in self._loaded:
            x = read_audio(path)
            self._loaded[path] = x, measure(x)
        return self._loaded[path]


@dataclass(frozen=True)
class Placed:
    """A sound in the mix: which file, when it starts, and when it hits."""

    cue: Cue
    file: Path
    start: float
    peak: float


@dataclass(frozen=True)
class Mix:
    """A finished mix. ``missing`` names the sounds that have no file."""

    audio: Audio
    placed: list[Placed]
    missing: list[str]

    @property
    def length(self) -> float:
        return len(self.audio) / RATE

    def write(self, path: str | PathLike[str], bits: int = 24) -> None:
        """Write the mix as a 48 kHz stereo WAV file."""
        write_wav(path, self.audio, RATE, bits)


def _faded(x: Audio, rise: float, fall: float) -> Audio:
    y = np.array(x, np.float32)
    a, b = min(len(y), int(rise * RATE)), min(len(y), int(fall * RATE))
    if a:
        y[:a] *= np.linspace(0, 1, a, dtype=np.float32)[:, None]
    if b:
        y[-b:] *= np.linspace(1, 0, b, dtype=np.float32)[:, None]
    return y


def _looped(x: Audio, samples: int) -> Audio:
    return np.tile(x, (math.ceil(samples / max(1, len(x))), 1))[:samples]


def _add(track: Audio, x: Audio, start: int) -> None:
    """Add x to the track. What falls outside the track is left out."""
    skip = max(0, -start)
    start = max(0, start)
    n = min(len(x) - skip, len(track) - start)
    if n > 0:
        track[start : start + n] += x[skip : skip + n]


def _ducking(voice: Audio, depth: float) -> NDArray[np.float32]:
    """A gain per sample that dips by ``depth`` dB while the voice speaks."""
    step = RATE // 200
    mono = np.asarray(voice, np.float64).mean(axis=1)
    count = math.ceil(len(mono) / step)
    power = np.add.reduceat(mono**2, np.arange(count) * step) / step
    level = np.sqrt(np.convolve(power, np.ones(10) / 10, "same"))
    wanted = 1 - (1 - db(-depth)) * np.clip(level / 0.05, 0, 1)
    down, up = math.exp(-1 / (0.04 * 200)), math.exp(-1 / (0.45 * 200))
    gain, now = np.empty(count), 1.0
    for i, w in enumerate(wanted):
        now = w + (now - w) * (down if w < now else up)
        gain[i] = now
    at = np.arange(len(mono)) / step
    return np.interp(at, np.arange(count), gain).astype(np.float32)


def mix(
    cues: Iterable[Cue],
    sounds: Sounds | str | PathLike[str],
    voice: Audio | str | PathLike[str] | None = None,
    music: Iterable[Music] = (),
    length: float | None = None,
    effects_gain: float = -4.0,
    duck: float = 7.0,
    longest_hit: float | None = 3.5,
    loudness: float | None = -14.0,
    ceiling: float = -1.0,
) -> Mix:
    """Mix sounds onto their cues, under a voice and over music.

    Each effect is levelled to -6 dBFS before its own gain, and shifted so that its loudest
    moment falls on the time of its cue. A hit longer than ``longest_hit`` seconds is faded out.
    Music is levelled to -20 dBFS before its gain, and dips by ``duck`` dB under the voice.
    ``loudness=None`` skips the final levelling to a loudness in LUFS.
    """
    if not isinstance(sounds, Sounds):
        sounds = Sounds.folder(sounds)
    if voice is not None and not isinstance(voice, np.ndarray):
        voice = read_audio(voice)

    parts: list[tuple[int, Audio]] = []
    placed: list[Placed] = []
    missing: dict[str, None] = {}
    turns: dict[str, int] = {}
    for cue in cues:
        if not cue.sound:
            continue
        files = sounds.files.get(cue.sound)
        if not files:
            missing[cue.sound] = None
            continue
        turn = cue.pick if cue.pick is not None else turns.get(cue.sound, 0)
        if cue.pick is None:
            turns[cue.sound] = turn + 1
        file = files[turn % len(files)]
        x, info = sounds.get(file)
        top = float(np.abs(x).max(initial=0.0))
        if top == 0.0:
            continue
        if cue.rate != 1.0:
            at = np.arange(0, len(x) - 1, cue.rate)
            old = np.arange(len(x))
            x = np.stack([np.interp(at, old, x[:, c]) for c in (0, 1)], 1).astype(np.float32)
        x = x * np.float32(0.5 / top * db(cue.gain + effects_gain))
        first, peak = info.start / cue.rate, info.peak / cue.rate
        if cue.end is not None:
            x = _looped(x[int(first * RATE) :], round((cue.end - cue.time) * RATE))
            fade = min(cue.fade, (cue.end - cue.time) / 2)
            x, begin = _faded(x, fade, fade), cue.time
            hits = cue.time
        else:
            begin = cue.time - (first if cue.align == "start" else peak)
            hits = begin + peak
            if longest_hit is not None and len(x) > longest_hit * RATE:
                keep = max(longest_hit, peak + 0.7)
                x = _faded(x[: int(keep * RATE)], 0, 0.6)
        parts.append((round(begin * RATE), x))
        placed.append(Placed(cue, file, begin, hits))

    if length is not None:
        total = round(length * RATE)
    else:
        ends = [start + len(x) for start, x in parts]
        total = max([len(voice) if voice is not None else 0, *ends], default=0)
    track = np.zeros((total, 2), np.float32)
    for piece in music:
        if isinstance(piece.at, str) or isinstance(piece.until, str):
            raise ValueError("music needs its times in seconds here; mix_plan() looks phrases up")
        until = total / RATE if piece.until is None else min(float(piece.until), total / RATE)
        need = round((until - float(piece.at)) * RATE)
        if need <= 0:
            continue
        x = read_audio(piece.file)
        level = math.sqrt(float(np.mean(np.square(x, dtype=np.float64))))
        if level > 0:
            bed = _looped(x[int(piece.skip * RATE) :], need) * np.float32(
                0.1 / level * db(piece.gain)
            )
            _add(track, _faded(bed, 1.2, 1.6), round(float(piece.at) * RATE))
    if voice is not None and len(voice):
        if track.any():
            heard = np.zeros_like(track)
            _add(heard, voice, 0)
            track *= _ducking(heard, duck)[:, None]
        _add(track, voice, 0)
    for start, x in parts:
        _add(track, x, start)
    if loudness is not None and total:
        track = master(track, loudness, ceiling)
    return Mix(track, placed, list(missing))


def mix_plan(plan: Plan, transcript: Transcript | None = None) -> Mix:
    """Mix everything a plan names: its voice, sounds and music."""
    transcript = transcript or plan.transcript()
    music = []
    for m in plan.music:
        times: list[float | None] = []
        for where in (m.at, m.until):
            if isinstance(where, str):
                if transcript is None:
                    raise ValueError("a phrase needs a transcript to look it up in")
                where = transcript.at(where)
            times.append(None if where is None else float(where))
        music.append(Music(m.file, times[0] or 0.0, times[1], m.gain, m.skip))
    return mix(
        plan.resolve(transcript),
        Sounds.folder(plan.sounds_dir) if plan.sounds_dir else Sounds({}),
        plan.voice_file,
        music,
        effects_gain=plan.effects_gain,
        loudness=plan.loudness,
    )
