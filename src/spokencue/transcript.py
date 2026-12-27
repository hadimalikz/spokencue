"""Word-timed transcripts: load one from a speech tool, then ask when a phrase is spoken."""

from __future__ import annotations

import bisect
import difflib
import heapq
import json
import math
import re
import statistics
import unicodedata
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

__all__ = ["PhraseNotFound", "Span", "Transcript", "Word", "normalize"]

# Combining accents (Latin, Greek, Cyrillic), the Arabic stretch mark and Arabic vowel marks.
# Vowel signs that carry meaning, such as those of Devanagari, are kept.
_FOLDED = re.compile("[\u0300-\u036f\u0640\u064b-\u065f\u0670]")
_SPLIT = re.compile("[\\s\\-\u2010-\u2015]+")
_CUE_TIMES = re.compile(
    r"((?:\d+:)?\d{1,2}:\d{2}[.,]\d{1,3})\s*-->\s*((?:\d+:)?\d{1,2}:\d{2}[.,]\d{1,3})"
)
_MARKUP = re.compile(r"<[^>]*>|\{\\[^}]*\}")


def normalize(text: str) -> str:
    """Reduce text to the part that has to match.

    Case, spaces, punctuation and accents are dropped, so ``"Café,"`` equals ``"cafe"`` and
    ``"e-mail"`` equals ``"email"``. Letters and digits of every script are kept.
    """
    folded = _FOLDED.sub("", unicodedata.normalize("NFKD", text.casefold())).casefold()
    return "".join(c for c in folded if c.isalnum() or unicodedata.category(c)[0] == "M")


@dataclass(frozen=True)
class Word:
    """One spoken word. ``estimated`` is true when its times were guessed from its neighbours."""

    text: str
    start: float
    end: float
    estimated: bool = False


@dataclass(frozen=True)
class Span:
    """Where a phrase was found: its times, and the index of its first and last word."""

    phrase: str
    start: float
    end: float
    first: int
    last: int
    estimated: bool = False


After = float | str | Span


class PhraseNotFound(LookupError):
    """The phrase is not in the transcript (or not after the given point)."""

    def __init__(self, phrase: str, message: str, suggestion: str | None = None) -> None:
        super().__init__(message)
        self.phrase = phrase
        self.suggestion = suggestion

    def __reduce__(self) -> tuple[Any, ...]:
        # Without this the error cannot leave a worker process.
        return type(self), (self.phrase, str(self), self.suggestion)


class Transcript:
    """The words of a recording with their times.

    ``aliases`` maps the spelling you want to use to the spelling the speech tool wrote, for
    example ``{"Noorvik": "Norvick"}``. Both spellings then find the word.
    """

    def __init__(self, words: Iterable[Word], aliases: Mapping[str, str] | None = None) -> None:
        self.words = tuple(words)
        self.aliases = dict(aliases or {})
        for w in self.words:
            if not (math.isfinite(w.start) and math.isfinite(w.end)):
                raise ValueError(f"word {w.text!r} has no usable time")
        self._alias = {self._tokens(k): normalize(v) for k, v in self.aliases.items()}
        self._alias.pop((), None)
        self._alias_sizes = sorted({len(k) for k in self._alias}, reverse=True)
        # All words joined into one string. A phrase matches when it starts where a word starts
        # and ends where a word ends, however the speech tool cut the words in between.
        parts: list[str] = []
        self._first: dict[int, int] = {}
        self._last: dict[int, int] = {}
        self._offset: list[int] = []  # where each word starts in the joined string
        pos = 0
        for i, w in enumerate(self.words):
            token = normalize(w.text)
            self._offset.append(pos)
            if token:
                self._first[pos] = i
                parts.append(token)
                pos += len(token)
                self._last[pos] = i
        self._offset.append(pos)
        self._joined = "".join(parts)
        self._starts = [w.start for w in self.words]
        self._in_order = self._starts == sorted(self._starts)

    # ------------------------------------------------------------------ looking things up
    def span(self, phrase: str, after: After = 0.0, nth: int = 1) -> Span:
        """Find a phrase. ``after`` is a time in seconds, an earlier phrase, or a :class:`Span`."""
        if nth < 1:
            raise ValueError("nth counts from 1")
        min_word, min_time = 0, -math.inf
        if isinstance(after, str):
            after = self.span(after)
        if isinstance(after, Span):
            min_word = after.last + 1
        else:
            min_time = float(after)
            if self._in_order:
                min_word = bisect.bisect_left(self._starts, min_time - 1e-6)
        seen, free_from = 0, min_word
        for found in self._matches(phrase, min_word):
            if found.first < free_from or found.start + 1e-6 < min_time:
                continue
            seen += 1
            if seen == nth:
                return found
            free_from = found.last + 1
        raise self._not_found(phrase, min_word, min_time, seen, nth)

    def at(self, phrase: str, after: After = 0.0, nth: int = 1) -> float:
        """The second at which the phrase starts."""
        return self.span(phrase, after, nth).start

    def end(self, phrase: str, after: After = 0.0, nth: int = 1) -> float:
        """The second at which the phrase ends."""
        return self.span(phrase, after, nth).end

    def all(self, phrase: str) -> list[Span]:
        """Every place where the phrase is spoken."""
        return list(self._matches(phrase))

    def near(self, word: str, after: float, within: float = 2.5) -> float | None:
        """Start of a loosely matching word soon after a time, or ``None``.

        "ask" also finds "asks" and "asked". Use it to reveal on-screen words as they are spoken
        when the text on screen is not exactly what is said.
        """
        wanted = [t for t in (normalize(word), self._alias.get(self._tokens(word))) if t]
        for w in self.words:
            if w.start + 1e-6 < after:
                continue
            if w.start > after + within:
                break
            heard = normalize(w.text)
            for t in wanted:
                alike = heard.startswith(t) or (len(heard) > 1 and t.startswith(heard))
                if heard == t or (len(t) >= 3 and alike and abs(len(heard) - len(t)) <= 3):
                    return w.start
        return None

    @property
    def duration(self) -> float:
        """End of the last word, in seconds."""
        return max((w.end for w in self.words), default=0.0)

    def __len__(self) -> int:
        return len(self.words)

    def __iter__(self) -> Iterator[Word]:
        return iter(self.words)

    def __repr__(self) -> str:
        return f"<Transcript: {len(self.words)} words, {self.duration:.1f}s>"

    # ------------------------------------------------------------------ loading and saving
    @classmethod
    def load(
        cls,
        path: str | PathLike[str],
        aliases: Mapping[str, str] | None = None,
        unit: str = "s",
    ) -> Transcript:
        """Load a transcript file: JSON from a speech tool, or .srt / .vtt subtitles."""
        p = Path(path)
        text = p.read_text(encoding="utf-8-sig")
        try:
            if p.suffix.lower() in (".srt", ".vtt"):
                return cls(_from_subtitles(text), aliases)
            return cls.from_data(json.loads(text), aliases, unit)
        except ValueError as e:
            raise ValueError(f"{p}: {e}") from e

    @classmethod
    def from_data(
        cls, data: Any, aliases: Mapping[str, str] | None = None, unit: str = "s"
    ) -> Transcript:
        """Build a transcript from parsed JSON. See docs/formats.md for the accepted shapes."""
        if unit not in ("s", "ms"):
            raise ValueError("unit must be 's' or 'ms'")
        words = _from_data(data, 0.001 if unit == "ms" else 1.0)
        if not words:
            raise ValueError("no timed words found (was word-level timing switched on?)")
        # A spoken word lasts a fraction of a second. Far longer means milliseconds.
        if statistics.median(w.end - w.start for w in words) > 15:
            raise ValueError("the times look like milliseconds: pass unit='ms'")
        return cls(words, aliases)

    @classmethod
    def from_segments(
        cls, segments: Iterable[Any], aliases: Mapping[str, str] | None = None
    ) -> Transcript:
        """Build a transcript straight from faster-whisper's ``model.transcribe`` segments."""
        rows = [
            {"word": w.word, "start": w.start, "end": w.end}
            for seg in segments
            for w in (seg.words or [])
        ]
        return cls.from_data(rows, aliases)

    def to_data(self) -> dict[str, Any]:
        """The transcript as plain data that :meth:`from_data` reads back."""
        rows = []
        for w in self.words:
            row: dict[str, Any] = {"word": w.text, "start": w.start, "end": w.end}
            if w.estimated:
                row["estimated"] = True
            rows.append(row)
        return {"words": rows}

    def save(self, path: str | PathLike[str]) -> None:
        """Write the transcript as JSON."""
        text = json.dumps(self.to_data(), ensure_ascii=False, indent=1)
        Path(path).write_text(text + "\n", encoding="utf-8")

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _tokens(text: str) -> tuple[str, ...]:
        return tuple(t for t in (normalize(part) for part in _SPLIT.split(text)) if t)

    def _queries(self, phrase: str) -> set[str]:
        tokens = self._tokens(phrase)
        if not tokens:
            raise ValueError(f"there is no word to look up in {phrase!r}")
        out: list[str] = []
        i = 0
        while i < len(tokens):
            for size in self._alias_sizes:
                swap = self._alias.get(tokens[i : i + size])
                if swap:
                    out.append(swap)
                    i += size
                    break
            else:
                out.append(tokens[i])
                i += 1
        return {"".join(tokens), "".join(out)}

    def _ranges(self, query: str, word: int) -> Iterator[tuple[int, int]]:
        pos = self._joined.find(query, self._offset[word])
        while pos != -1:
            first, last = self._first.get(pos), self._last.get(pos + len(query))
            if first is not None and last is not None:
                yield first, last
            pos = self._joined.find(query, pos + 1)

    def _matches(self, phrase: str, word: int = 0) -> Iterator[Span]:
        """Every match from the given word on, in order."""
        previous = None
        for found in heapq.merge(*(self._ranges(q, word) for q in self._queries(phrase))):
            if found == previous:  # the phrase and its alias are the same here
                continue
            previous = first, last = found
            words = self.words[first : last + 1]
            guessed = any(w.estimated for w in words)
            yield Span(phrase, words[0].start, words[-1].end, first, last, guessed)

    def _not_found(
        self, phrase: str, min_word: int, min_time: float, seen: int, nth: int
    ) -> PhraseNotFound:
        rest = [w for w in self.words[min_word:] if w.start + 1e-6 >= min_time]
        where = "in the transcript"
        if min_time > 0:
            where = f"after {min_time:.2f}s"
        elif min_word:
            where = f"after {self.words[min_word - 1].end:.2f}s"
        if seen:
            times = "once" if seen == 1 else f"{seen} times"
            return PhraseNotFound(phrase, f"{phrase!r} is only said {times} {where}, not {nth}")
        suggestion, close = self._closest(phrase, rest)
        if close:
            hint = "closest: " + ", ".join(f'"{text}" at {start:.2f}s' for text, start in close)
        elif rest:
            hint = "next words: " + " ".join(w.text.strip() for w in rest[:10])
        else:
            hint = "nothing is said there"
        message = f"{phrase!r} is not said {where} ({hint})"
        return PhraseNotFound(phrase, message, suggestion)

    def _closest(
        self, phrase: str, words: list[Word]
    ) -> tuple[str | None, list[tuple[str, float]]]:
        """Up to three stretches nearly as close as the best one, in spoken order.

        Also returns the best stretch on its own, for ``suggestion``: the
        list itself is in spoken order, so its first entry need not be the
        best. Stretches that overlap are the same place, so only the best
        of them is kept.
        """
        query = "".join(self._tokens(phrase))
        size = len(self._tokens(phrase))
        tokens = [normalize(w.text) for w in words]
        match = difflib.SequenceMatcher(autojunk=False)
        match.set_seq2(query)
        scored: list[tuple[float, int, int]] = []  # ratio, first word, word count
        best = 0.6
        lengths = [0]
        for token in tokens:
            lengths.append(lengths[-1] + len(token))
        for n in range(max(1, size - 1), size + 2):
            for i in range(len(tokens) - n + 1):
                if abs(lengths[i + n] - lengths[i] - len(query)) > len(query) // 2 + 2:
                    continue
                candidate = "".join(tokens[i : i + n])
                # Only stretches within 0.05 of the final best are named, and
                # the best can only rise, so anything below the best seen so
                # far minus 0.05 can already be skipped.
                floor = max(0.6, best - 0.05)
                match.set_seq1(candidate)
                if match.real_quick_ratio() < floor or match.quick_ratio() < floor:
                    continue
                ratio = match.ratio()
                if ratio > 0.6 and ratio >= best - 0.05:
                    scored.append((ratio, i, n))
                    best = max(best, ratio)
        if not scored:
            return None, []
        # Nearly as good as the best: within a twentieth of its ratio.
        near = [entry for entry in scored if entry[0] >= best - 0.05]
        near.sort(key=lambda entry: (-entry[0], entry[1], entry[2]))
        kept: list[tuple[float, int, int]] = []
        for ratio, i, n in near:
            if any(i < kept_i + kept_n and kept_i < i + n for _, kept_i, kept_n in kept):
                continue
            kept.append((ratio, i, n))
            if len(kept) == 3:
                break
        best_text = " ".join(w.text.strip() for w in words[kept[0][1] : kept[0][1] + kept[0][2]])
        kept.sort(key=lambda entry: entry[1])
        return best_text, [
            (" ".join(w.text.strip() for w in words[i : i + n]), words[i].start) for _, i, n in kept
        ]


# ---------------------------------------------------------------------- reading other tools
def _from_data(data: Any, scale: float) -> list[Word]:
    if isinstance(data, Mapping):
        results = data.get("results")
        if isinstance(results, Mapping) and "channels" in results:
            channels = results["channels"]
            if not isinstance(channels, list) or not channels:
                raise ValueError("Deepgram response has no channels")
            if not isinstance(channels[0], Mapping):
                raise ValueError("Deepgram first channel must be an object")
            alternatives = channels[0].get("alternatives", [])
            if (
                not isinstance(alternatives, list)
                or not alternatives
                or not isinstance(alternatives[0], Mapping)
            ):
                raise ValueError("Deepgram first channel has no alternatives")
            rows = alternatives[0].get("words", [])
            if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
                raise ValueError("Deepgram first alternative must contain a word list")
            return _timed(
                [{**row, "word": row.get("punctuated_word") or row.get("word")} for row in rows],
                scale,
            )
        if data.get("words"):
            return _timed(data["words"], scale)
        if data.get("segments"):
            out: list[Word] = []
            for seg in data["segments"]:
                start, end = seg.get("start"), seg.get("end")
                if seg.get("words"):
                    out += _timed(seg["words"], scale, start, end)
                elif seg.get("text") and start is not None and end is not None:
                    out += _spread(seg["text"].split(), start * scale, end * scale)
            return out
        if data.get("word_segments"):
            return _timed(data["word_segments"], scale)
        aligned = data.get("alignment") or data
        if "characters" in aligned:
            return _from_characters(aligned, scale)
        raise ValueError("this JSON holds no 'words', 'segments' or 'characters'")
    if isinstance(data, list):
        return _timed(data, scale)
    raise ValueError("expected a JSON object or a list of words")


def _pick(row: Mapping[str, Any], *names: str) -> Any:
    return next((row[n] for n in names if row.get(n) is not None), None)


def _timed(
    rows: Iterable[Any], scale: float, start: float | None = None, end: float | None = None
) -> list[Word]:
    """Read word rows. Words without times (WhisperX leaves numbers out) are fitted in between."""
    read: list[tuple[str, float | None, float | None, bool]] = []
    for row in rows:
        guessed = False
        if isinstance(row, Mapping):
            if row.get("type") in ("spacing", "audio_event"):
                continue
            text = _pick(row, "word", "text", "w")
            a, b = _pick(row, "start", "s"), _pick(row, "end", "e")
            guessed = bool(row.get("estimated"))
        elif isinstance(row, (list, tuple)) and len(row) >= 3:
            text, a, b = row[:3]
        else:
            raise ValueError(f"not a timed word: {row!r}")
        if text is None or not str(text).strip():
            continue
        t0 = None if a is None else float(a) * scale
        t1 = None if b is None else float(b) * scale
        read.append((str(text).strip(), t0, t1, guessed))

    out: list[Word] = []
    i = 0
    while i < len(read):
        text, t0, t1, guessed = read[i]
        if t0 is not None and t1 is not None:
            out.append(Word(text, t0, max(t0, t1), guessed))
            i += 1
            continue
        j = i
        while j < len(read) and (read[j][1] is None or read[j][2] is None):
            j += 1
        left = out[-1].end if out else None if start is None else start * scale
        right = read[j][1] if j < len(read) else None if end is None else end * scale
        if left is None and right is None:
            raise ValueError("none of the words has a time")
        left = right if left is None else left
        right = left if right is None else right
        assert left is not None and right is not None
        out += _spread([r[0] for r in read[i:j]], left, max(left, right))
        i = j
    return out


def _spread(texts: list[str], start: float, end: float) -> list[Word]:
    """Share a stretch of time between words by their length."""
    sizes = [max(1, len(normalize(t))) for t in texts]
    total, done, out = sum(sizes), 0, []
    for text, size in zip(texts, sizes):
        a = start + (end - start) * done / total
        done += size
        out.append(Word(text, a, start + (end - start) * done / total, True))
    return out


def _from_characters(data: Mapping[str, Any], scale: float) -> list[Word]:
    """Character times, as text-to-speech services such as ElevenLabs return them."""
    chars = data["characters"]
    starts = data["character_start_times_seconds"]
    ends = data["character_end_times_seconds"]
    if not len(chars) == len(starts) == len(ends):
        raise ValueError("characters and their times differ in length")
    out: list[Word] = []
    text, t0, t1 = "", 0.0, 0.0
    for c, a, b in zip([*chars, " "], [*starts, 0.0], [*ends, 0.0]):
        if c.isspace():
            if text:
                out.append(Word(text, t0 * scale, t1 * scale))
            text = ""
            continue
        if not text:
            t0 = float(a)
        text, t1 = text + c, float(b)
    return out


def _seconds(stamp: str) -> float:
    total = 0.0
    for part in stamp.replace(",", ".").split(":"):
        total = total * 60 + float(part)
    return total


def _from_subtitles(text: str) -> list[Word]:
    """SubRip and WebVTT. They only time whole lines, so word times are estimates."""
    out: list[Word] = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = block.split("\n")
        for i, line in enumerate(lines):
            m = _CUE_TIMES.search(line)
            if m:
                spoken = _MARKUP.sub("", " ".join(lines[i + 1 :])).split()
                if spoken:
                    out += _spread(spoken, _seconds(m[1]), _seconds(m[2]))
                break
    if not out:
        raise ValueError("no subtitle lines found")
    return out
