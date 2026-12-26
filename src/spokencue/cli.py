"""The ``spokencue`` command."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .plan import Plan, PlanError, markers
from .transcript import PhraseNotFound, Transcript


def _find(a: argparse.Namespace) -> int:
    transcript = Transcript.load(a.transcript, unit=a.unit)
    spans = transcript.all(a.phrase)
    if not spans:
        transcript.span(a.phrase)  # raises, with the closest phrase in the message
    for s in spans:
        guess = "  (estimated)" if s.estimated else ""
        print(f"{s.start:9.3f} - {s.end:.3f} s   frame {round(s.start * a.fps)}{guess}")
    return 0


def _check(a: argparse.Namespace) -> int:
    plan = Plan.load(a.plan)
    transcript = plan.transcript(a.transcript)
    cues = plan.resolve(transcript)
    problems = []
    names = {c.sound for c in cues if c.sound}
    if names and plan.sounds_dir:
        from .mix import Sounds

        known = Sounds.folder(plan.sounds_dir).files
        problems = [
            f"no sound file for '{n}' in {plan.sounds_dir}" for n in sorted(names - set(known))
        ]
    files = [plan.voice_file, *(Path(m.file) for m in plan.music)]
    problems += [f"no such file: {f}" for f in files if f and not f.exists()]
    if problems:
        raise PlanError(problems)
    fixed = sum(c.phrase is None for c in cues)
    print(f"OK: {len(cues)} cues" + (f", {fixed} of them at fixed times" if fixed else ""))
    return 0


def _markers(a: argparse.Namespace) -> int:
    plan = Plan.load(a.plan)
    fps = a.fps or plan.fps
    text = markers(plan.resolve(plan.transcript(a.transcript)), fps, a.format)
    if a.output:
        Path(a.output).write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text, end="")
    return 0


def _moved(a: argparse.Namespace) -> int:
    plan = Plan.load(a.plan)
    moves = plan.moved(Transcript.load(a.old, plan.aliases), Transcript.load(a.new, plan.aliases))
    lost = 0
    for m in moves:
        old = "   not said" if m.old is None else f"{m.old:10.3f}s"
        new = "   not said" if m.new is None else f"{m.new:10.3f}s"
        by = "" if m.by is None else f"{m.by:+9.3f}s"
        lost += m.new is None
        print(f"{old} -> {new} {by:>10}  {m.name}")
    if lost:
        print(f"{lost} of {len(moves)} cues have lost their phrase", file=sys.stderr)
    return 1 if lost else 0


def _mix(a: argparse.Namespace) -> int:
    from .audio import loudness, true_peak
    from .mix import mix_plan

    plan = Plan.load(a.plan)
    done = mix_plan(plan, plan.transcript(a.transcript))
    if done.missing:
        raise PlanError([f"no sound file for '{name}'" for name in done.missing])
    done.write(a.output)
    level, peak = loudness(done.audio), true_peak(done.audio)
    print(
        f"{a.output}: {done.length:.1f}s, {len(done.placed)} sounds, "
        f"{level:.1f} LUFS, {peak:.1f} dBTP"
    )
    return 0


def _convert(a: argparse.Namespace) -> int:
    transcript = Transcript.load(a.transcript, unit=a.unit)
    transcript.save(a.output)
    print(f"{a.output}: {len(transcript)} words, {transcript.duration:.1f}s")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spokencue", description="Time animation, sound and edits to spoken words."
    )
    parser.add_argument("--version", action="version", version=f"spokencue {__version__}")
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    c = commands.add_parser("find", help="show when a phrase is spoken")
    c.add_argument("transcript")
    c.add_argument("phrase")
    c.add_argument("--fps", type=float, default=30)
    c.add_argument("--unit", choices=("s", "ms"), default="s", help="unit of the times in the file")
    c.set_defaults(run=_find)

    c = commands.add_parser("check", help="check that a plan fits its recording")
    c.add_argument("plan")
    c.add_argument("--transcript", help="use this transcript instead of the plan's")
    c.set_defaults(run=_check)

    c = commands.add_parser("moved", help="show what a new recording changes")
    c.add_argument("plan")
    c.add_argument("old", help="transcript of the old recording")
    c.add_argument("new", help="transcript of the new recording")
    c.set_defaults(run=_moved)

    c = commands.add_parser("markers", help="write times and frames for another program")
    c.add_argument("plan")
    c.add_argument("--transcript", help="use this transcript instead of the plan's")
    c.add_argument("--format", choices=("json", "csv", "audacity"), default="json")
    c.add_argument("--fps", type=float, help="default: the plan's fps")
    c.add_argument("-o", "--output", help="default: print it")
    c.set_defaults(run=_markers)

    c = commands.add_parser("mix", help="mix voice, effects and music into a WAV file")
    c.add_argument("plan")
    c.add_argument("--transcript", help="use this transcript instead of the plan's")
    c.add_argument("-o", "--output", default="mix.wav")
    c.set_defaults(run=_mix)

    c = commands.add_parser("convert", help="turn a transcript or subtitles into plain JSON")
    c.add_argument("transcript")
    c.add_argument("output")
    c.add_argument("--unit", choices=("s", "ms"), default="s", help="unit of the times in the file")
    c.set_defaults(run=_convert)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command. Returns 0 if all is well, 1 for a problem in the user's files."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # consoles that lack some characters
    a = _parser().parse_args(argv)
    try:
        return int(a.run(a))
    except PlanError as e:
        for problem in e.problems:
            print(f"error: {problem}", file=sys.stderr)
    except ModuleNotFoundError as e:
        if e.name != "numpy":
            raise
        print("error: sound needs numpy: pip install 'spokencue[audio]'", file=sys.stderr)
    except (PhraseNotFound, OSError, RuntimeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
    return 1
