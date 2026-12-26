"""Time animation, sound and edits to spoken words instead of timestamps.

The names below need nothing but Python. Sound lives in :mod:`spokencue.audio` and
:mod:`spokencue.mix`, which need numpy (``pip install "spokencue[audio]"``).
"""

from .plan import Cue, Move, Music, Plan, PlanError, markers
from .timing import EASINGS, Track, bezier, clamp, ease, progress, visible, wiggle
from .transcript import PhraseNotFound, Span, Transcript, Word, normalize

__version__ = "0.1.0"

__all__ = [
    "EASINGS",
    "Cue",
    "Move",
    "Music",
    "PhraseNotFound",
    "Plan",
    "PlanError",
    "Span",
    "Track",
    "Transcript",
    "Word",
    "__version__",
    "bezier",
    "clamp",
    "ease",
    "markers",
    "normalize",
    "progress",
    "visible",
    "wiggle",
]
