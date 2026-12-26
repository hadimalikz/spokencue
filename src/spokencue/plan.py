"""Plans: moments pinned to spoken phrases, which can be worked out again for every recording."""

from __future__ import annotations

import csv
import difflib
import io
import json
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

from .transcript import PhraseNotFound, Span, Transcript

__all__ = ["Cue", "Move", "Music", "Plan", "PlanError", "markers"]

Where = float | int | str


class PlanError(ValueError):
    """A plan that cannot be used. ``problems`` lists everything that is wrong with it."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = problems

    def __reduce__(self) -> tuple[Any, ...]:
        return type(self), (self.problems,)


@dataclass(frozen=True)
class Entry:
    """One planned moment, before its time is known."""

    at: Where
    until: Where | None = None
    name: str = ""
    sound: str | None = None
    gain: float = 0.0
    edge: str = "start"
    after: float | str = 0.0
    nth: int = 1
    offset: float = 0.0
    pick: int | None = None
    rate: float = 1.0
    align: str = "peak"
    fade: float = 1.0

    @property
    def label(self) -> str:
        return self.name or str(self.at)

    def check(self) -> None:
        if self.edge not in ("start", "end"):
            raise ValueError(f"edge must be 'start' or 'end', not {self.edge!r}")
        if self.align not in ("peak", "start"):
            raise ValueError(f"align must be 'peak' or 'start', not {self.align!r}")
        if self.rate <= 0:
            raise ValueError("rate must be above 0")
        if self.nth < 1:
            raise ValueError("nth counts from 1")

    def resolve(self, transcript: Transcript | None) -> Cue:
        found: Span | None = None
        if isinstance(self.at, str):
            found = _need(transcript).span(self.at, self.after, self.nth)
            time = found.start if self.edge == "start" else found.end
        else:
            time = float(self.at)
        time = max(0.0, time + self.offset)
        end: float | None = None
        if isinstance(self.until, str):
            end = _need(transcript).at(self.until, after=found or time)
        elif self.until is not None:
            end = float(self.until)
        if end is not None and end <= time:
            raise ValueError(f"ends at {end:.2f}s, before it starts at {time:.2f}s")
        return Cue(
            time=time,
            end=end,
            name=self.label,
            phrase=self.at if isinstance(self.at, str) else None,
            sound=self.sound,
            gain=self.gain,
            pick=self.pick,
            rate=self.rate,
            align=self.align,
            fade=self.fade,
        )


@dataclass(frozen=True)
class Cue:
    """A planned moment with its time in seconds. ``end`` is set for things that last."""

    time: float
    end: float | None = None
    name: str = ""
    phrase: str | None = None
    sound: str | None = None
    gain: float = 0.0
    pick: int | None = None
    rate: float = 1.0
    align: str = "peak"
    fade: float = 1.0


@dataclass(frozen=True)
class Music:
    """A stretch of background music. ``skip`` starts it that many seconds into the file."""

    file: str
    at: Where = 0.0
    until: Where | None = None
    gain: float = 0.0
    skip: float = 0.0


@dataclass(frozen=True)
class Move:
    """How one planned moment differs between two recordings. ``None`` means it is not said."""

    name: str
    old: float | None
    new: float | None

    @property
    def by(self) -> float | None:
        return None if self.old is None or self.new is None else self.new - self.old


class Plan:
    """A list of moments pinned to phrases (or to fixed times, in seconds).

    >>> plan = Plan()
    >>> plan.hit("the other end", sound="pop")
    >>> plan.bed("long night", "and then", sound="wind", gain=-20)

    Nothing has a time yet: :meth:`resolve` works the times out for a given transcript, so the
    same plan fits the next recording too.
    """

    def __init__(self, fps: float = 30, aliases: Mapping[str, str] | None = None) -> None:
        if fps <= 0:
            raise ValueError("fps must be above 0")
        self.fps = fps
        self.aliases = dict(aliases or {})
        self.entries: list[Entry] = []
        self.music: list[Music] = []
        self.transcript_file: Path | None = None
        self.voice_file: Path | None = None
        self.sounds_dir: Path | None = None
        self.effects_gain = -4.0
        self.loudness = -14.0

    # ------------------------------------------------------------------ writing a plan
    def hit(self, at: Where, sound: str | None = None, **options: Any) -> None:
        """Plan one moment. Options: name, gain, edge, after, nth, offset, pick, rate, align."""
        self._add(Entry(at=at, sound=sound, **options))

    def bed(self, at: Where, until: Where, sound: str | None = None, **options: Any) -> None:
        """Plan something that lasts, such as wind, until the moment ``until`` is said."""
        self._add(Entry(at=at, until=until, sound=sound, **options))

    def _add(self, entry: Entry) -> None:
        entry.check()
        self.entries.append(entry)

    # ------------------------------------------------------------------ using a plan
    def transcript(self, path: str | PathLike[str] | None = None) -> Transcript | None:
        """Load a transcript with this plan's aliases (default: the one the plan names)."""
        path = path or self.transcript_file
        return Transcript.load(path, self.aliases) if path else None

    def resolve(self, transcript: Transcript | None = None) -> list[Cue]:
        """Work out every time, in order. Raises :class:`PlanError` listing all lost phrases."""
        transcript = transcript or self.transcript()
        cues, problems = [], []
        for entry in self.entries:
            try:
                cues.append(entry.resolve(transcript))
            except (PhraseNotFound, ValueError) as e:
                problems.append(f"{entry.label}: {e}")
        if problems:
            raise PlanError(problems)
        return sorted(cues, key=lambda c: c.time)

    def moved(self, old: Transcript, new: Transcript) -> list[Move]:
        """Compare two recordings: where each moment was, and where it is now."""
        moves = []
        for entry in self.entries:
            times: list[float | None] = []
            for transcript in (old, new):
                try:
                    times.append(entry.resolve(transcript).time)
                except (PhraseNotFound, ValueError):
                    times.append(None)
            moves.append(Move(entry.label, times[0], times[1]))
        return moves

    # ------------------------------------------------------------------ files
    @classmethod
    def load(cls, path: str | PathLike[str]) -> Plan:
        """Load a plan from TOML or JSON. File names in it are relative to the plan."""
        p = Path(path)
        text = p.read_text(encoding="utf-8-sig")
        try:
            data = tomllib.loads(text) if p.suffix.lower() == ".toml" else json.loads(text)
        except ValueError as e:
            raise PlanError([f"{p.name}: {e}"]) from e
        return cls.from_data(data, p.parent)

    @classmethod
    def from_data(cls, data: Mapping[str, Any], folder: str | PathLike[str] = ".") -> Plan:
        """Build a plan from parsed TOML or JSON. ``folder`` is where its files are."""
        problems = _unknown(data, _PLAN_KEYS, "the plan")
        base = Path(folder)
        plan = cls(data.get("fps", 30), data.get("aliases"))
        plan.transcript_file = base / data["transcript"] if data.get("transcript") else None
        plan.voice_file = base / data["voice"] if data.get("voice") else None
        plan.sounds_dir = base / data["sounds"] if data.get("sounds") else None
        plan.effects_gain = float(data.get("effects_gain", plan.effects_gain))
        plan.loudness = float(data.get("loudness", plan.loudness))
        for i, row in enumerate(data.get("cue", []), 1):
            label = f"cue {i} ({row.get('name') or row.get('at')})"
            wrong = _unknown(row, _CUE_KEYS, label)
            if "at" not in row:
                wrong.append(f"{label}: 'at' is missing")
            if not wrong:
                try:
                    plan._add(Entry(**row))
                except (TypeError, ValueError) as e:
                    wrong.append(f"{label}: {e}")
            problems += wrong
        for i, row in enumerate(data.get("music", []), 1):
            wrong = _unknown(row, _MUSIC_KEYS, f"music {i}")
            if "file" not in row:
                wrong.append(f"music {i}: 'file' is missing")
            if not wrong:
                plan.music.append(Music(**{**row, "file": str(base / row["file"])}))
            problems += wrong
        if problems:
            raise PlanError(problems)
        return plan


_PLAN_KEYS = [
    "transcript",
    "voice",
    "sounds",
    "fps",
    "effects_gain",
    "loudness",
    "aliases",
    "cue",
    "music",
]
_CUE_KEYS = list(Entry.__dataclass_fields__)
_MUSIC_KEYS = list(Music.__dataclass_fields__)


def _unknown(row: Mapping[str, Any], known: list[str], label: str) -> list[str]:
    out = []
    for key in row:
        if key not in known:
            close = difflib.get_close_matches(key, known, 1)
            hint = f"did you mean '{close[0]}'?" if close else f"known: {', '.join(known)}"
            out.append(f"{label}: unknown setting '{key}' ({hint})")
    return out


def _need(transcript: Transcript | None) -> Transcript:
    if transcript is None:
        raise ValueError("a phrase needs a transcript to look it up in")
    return transcript


# --------------------------------------------------------------------------- handing times over
def markers(cues: Iterable[Cue], fps: float = 30, form: str = "json") -> str:
    """Write cues for another program: ``json``, ``csv``, or ``audacity`` labels.

    JSON and CSV give both seconds and frame numbers at ``fps``.
    """
    rows = [
        {
            "name": c.name,
            "time": round(c.time, 4),
            "frame": round(c.time * fps),
            "end": None if c.end is None else round(c.end, 4),
            "end_frame": None if c.end is None else round(c.end * fps),
            "phrase": c.phrase,
            "sound": c.sound,
        }
        for c in cues
    ]
    if form == "json":
        return json.dumps({"fps": fps, "cues": rows}, ensure_ascii=False, indent=1) + "\n"
    if form == "csv":
        out = io.StringIO()
        fields = ["name", "time", "frame", "end", "end_frame", "phrase", "sound"]
        writer = csv.DictWriter(out, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return out.getvalue()
    if form == "audacity":
        return "".join(
            f"{r['time']:.4f}\t{r['time'] if r['end'] is None else r['end']:.4f}\t{r['name']}\n"
            for r in rows
        )
    raise ValueError(f"unknown format {form!r}: use json, csv or audacity")
