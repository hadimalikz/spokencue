"""Audio basics on numpy arrays: files, where a sound hits, loudness and limiting.

Audio is a float32 array of shape (samples, 2) with values around -1..1, at 48 kHz unless a
function says otherwise. WAV files need nothing but numpy; other formats need ffmpeg.
"""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "RATE",
    "Sound",
    "db",
    "loudness",
    "master",
    "measure",
    "read_audio",
    "resample",
    "speech_level",
    "true_peak",
    "write_wav",
]

RATE = 48000
Audio = NDArray[np.float32]


def db(gain: float) -> float:
    """Decibels to a factor."""
    return float(10 ** (gain / 20))


# --------------------------------------------------------------------------------- files
def read_audio(path: str | PathLike[str], rate: int = RATE) -> Audio:
    """Read a sound file as stereo at ``rate``."""
    p = Path(path)
    raw = p.read_bytes() if p.suffix.lower() in (".wav", ".wave") else b""
    if raw:
        try:
            x, found = _parse_wav(raw)
        except _Unsupported:
            return _decode(p, rate)
        except (ValueError, struct.error) as e:
            raise ValueError(f"{p}: {e}") from e
        return resample(x, found, rate)
    if not p.exists():
        raise FileNotFoundError(f"no such sound file: {p}")
    return _decode(p, rate)


class _Unsupported(ValueError):
    pass


def _parse_wav(raw: bytes) -> tuple[Audio, int]:
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise _Unsupported("not a RIFF WAV file")
    pos = 12
    kind = channels = rate = bits = 0
    while pos + 8 <= len(raw):
        tag, size = raw[pos : pos + 4], int.from_bytes(raw[pos + 4 : pos + 8], "little")
        body = raw[pos + 8 : pos + 8 + size]
        if tag == b"fmt ":
            kind, channels, rate = struct.unpack_from("<HHI", body)
            (bits,) = struct.unpack_from("<H", body, 14)
            if kind == 0xFFFE:  # "extensible": the real kind is further on
                (kind,) = struct.unpack_from("<H", body, 24)
        elif tag == b"data":
            if not channels or not rate:
                raise ValueError("the WAV header is damaged")
            return _stereo(_samples(body, kind, bits), channels), rate
        pos += 8 + size + (size & 1)
    raise ValueError("the WAV file holds no audio")


def _samples(body: bytes, kind: int, bits: int) -> NDArray[np.float32]:
    width = bits // 8
    if (kind, bits) not in {(1, 8), (1, 16), (1, 24), (1, 32), (3, 32), (3, 64)}:
        raise _Unsupported(f"WAV kind {kind} with {bits} bits")
    body = body[: len(body) // width * width]
    if kind == 3:
        return np.frombuffer(body, "<f4" if bits == 32 else "<f8").astype(np.float32)
    if bits == 8:
        return np.asarray((np.frombuffer(body, np.uint8) - 128.0) / 128, np.float32)
    if bits == 24:
        wide = np.zeros((len(body) // 3, 4), np.uint8)
        wide[:, 1:] = np.frombuffer(body, np.uint8).reshape(-1, 3)
        return np.asarray(wide.view("<i4")[:, 0] / 2**31, np.float32)
    return np.asarray(np.frombuffer(body, f"<i{width}") / 2 ** (bits - 1), np.float32)


def _stereo(flat: NDArray[np.float32], channels: int) -> Audio:
    x = flat[: len(flat) // channels * channels].reshape(-1, channels)
    if channels == 2:
        return x
    return np.repeat(x.mean(axis=1, keepdims=True), 2, axis=1)


def _decode(path: Path, rate: int) -> Audio:
    tool = shutil.which("ffmpeg")
    if not tool:
        raise RuntimeError(f"reading {path.name} needs ffmpeg on your PATH (or use a PCM WAV file)")
    command = [tool, "-v", "error", "-nostdin", "-i", str(path.resolve())]
    # Channels are left alone here: ffmpeg would make a mono file 3 dB quieter in stereo.
    command += ["-vn", "-ar", str(rate), "-c:a", "pcm_f32le", "-f", "wav", "-"]
    run = subprocess.run(command, capture_output=True, check=False)
    if run.returncode or not run.stdout:
        reason = run.stderr.decode(errors="replace").strip() or "no audio in it"
        raise ValueError(f"cannot read {path}: {reason}")
    return _parse_wav(run.stdout)[0]


def write_wav(path: str | PathLike[str], x: Audio, rate: int = RATE, bits: int = 24) -> None:
    """Write a 16-bit or 24-bit WAV file, making its folder if needed."""
    if bits not in (16, 24):
        raise ValueError("bits must be 16 or 24")
    top = 2 ** (bits - 1) - 1
    whole = np.round(np.clip(np.asarray(x, np.float64), -1, 1) * top).astype("<i4")
    if bits == 16:
        body = whole.astype("<i2").tobytes()
    else:
        body = whole.reshape(-1, 1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    channels = 1 if x.ndim == 1 else x.shape[1]
    step = channels * bits // 8
    head = struct.pack("<HHIIHH", 1, channels, rate, rate * step, step, bits)
    pad = b"\0" * (len(body) & 1)
    size = 4 + 8 + len(head) + 8 + len(body) + len(pad)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        f.write(b"RIFF" + struct.pack("<I", size) + b"WAVE")
        f.write(b"fmt " + struct.pack("<I", len(head)) + head)
        f.write(b"data" + struct.pack("<I", len(body)) + body + pad)


def resample(x: Audio, old: int, new: int) -> Audio:
    """Change the sample rate, keeping pitch and length."""
    if old == new or not len(x):
        return x
    common = math.gcd(old, new)
    # Silence at the end keeps the end of the sound from leaking into its start.
    blocks = math.ceil((len(x) + old // 10) * common / old)
    n, m = blocks * (old // common), blocks * (new // common)
    spectrum = np.fft.rfft(x, n, axis=0)
    fitted = np.zeros((m // 2 + 1, x.shape[1]), spectrum.dtype)
    keep = min(len(spectrum), len(fitted))
    fitted[:keep] = spectrum[:keep]
    y = np.fft.irfft(fitted, m, axis=0) * (m / n)
    return y[: round(len(x) * new / old)].astype(np.float32)


# --------------------------------------------------------------------------- measuring
def _moving_mean(x: NDArray[np.float64], size: int) -> NDArray[np.float64]:
    """Mean over a centred window; outside the signal counts as zero."""
    total = np.cumsum(np.concatenate([np.zeros(size), x, np.zeros(size)]))
    means = (total[size:] - total[:-size]) / size
    first = (size - 1) // 2
    return np.asarray(np.maximum(means[first : first + len(x)], 0.0), np.float64)


@dataclass(frozen=True)
class Sound:
    """What the mixer needs to know about a sound, in seconds from its start."""

    length: float
    peak: float  # the middle of its loudest 10 milliseconds
    start: float  # where it rises above 3 % of its top level


def measure(x: Audio, rate: int = RATE) -> Sound:
    """Find where a sound starts and where it hits hardest."""
    mono = np.asarray(x, np.float64).mean(axis=1)
    top = float(np.abs(mono).max(initial=0.0))
    if top == 0.0:
        return Sound(len(x) / rate, 0.0, 0.0)
    energy = _moving_mean(mono**2, max(1, rate // 100))
    start = int(np.argmax(np.abs(mono) > top * 0.03))
    return Sound(len(x) / rate, int(energy.argmax()) / rate, start / rate)


def speech_level(voice: Audio, fps: float = 30, rate: int = RATE) -> NDArray[np.float32]:
    """How open a talking mouth should be on every frame, 0..1.

    It opens fast and closes slowly, and is scaled to the loudness range of the recording.
    """
    mono = np.asarray(voice, np.float64).mean(axis=1)
    frames = int(len(mono) / rate * fps)
    if not frames:
        return np.zeros(0, np.float32)
    edges = np.round(np.arange(frames + 1) * rate / fps).astype(int)
    total = np.concatenate([[0.0], np.cumsum(mono**2)])
    power = (total[edges[1:]] - total[edges[:-1]]) / np.diff(edges)
    level = 10 * np.log10(np.maximum(power, 1e-12))
    low, high = np.percentile(level, [30, 97])
    if high - low < 1e-6:
        return np.zeros(frames, np.float32)
    wanted = np.clip((level - low) / (high - low), 0, 1)
    # Per-frame smoothing that gives the same movement at any frame rate.
    opening, closing = 1 - 0.25 ** (60 / fps), 1 - 0.65 ** (60 / fps)
    out, now = np.zeros(frames, np.float32), 0.0
    for i, w in enumerate(wanted):
        now += (w - now) * (opening if w > now else closing)
        out[i] = now
    return out


# ---------------------------------------------------------------- loudness (ITU-R BS.1770-4)
def _weighting(freqs: NDArray[np.floating[Any]], rate: int) -> NDArray[np.complex128]:
    """Response of the standard's two filters: a high shelf, then a high pass."""
    z = np.exp(-2j * np.pi * freqs / rate)
    k = math.tan(math.pi * 1681.974450955533 / rate)
    q = 0.7071752369554196
    high = 10 ** (3.999843853973347 / 20)
    band = high**0.4996667741545416
    shelf = ((high + band * k / q + k * k) + 2 * (k * k - high) * z) + (
        high - band * k / q + k * k
    ) * z**2
    shelf /= (1 + k / q + k * k) + 2 * (k * k - 1) * z + (1 - k / q + k * k) * z**2
    k = math.tan(math.pi * 38.13547087602444 / rate)
    q = 0.5003270373238773
    a0 = 1 + k / q + k * k
    high_pass = (1 - 2 * z + z**2) / (
        1 + 2 * (k * k - 1) / a0 * z + (1 - k / q + k * k) / a0 * z**2
    )
    return np.asarray(shelf * high_pass)


def loudness(x: Audio, rate: int = RATE) -> float:
    """Integrated loudness in LUFS (minus infinity for silence)."""
    hop = rate // 10
    if len(x) < 4 * hop:  # shorter than one measuring block: repeat it
        if not len(x):
            return -math.inf
        x = np.tile(x, (math.ceil(4 * hop / len(x)), 1))
    before = rate // 2  # long enough for the filters to settle
    size = 2 ** math.ceil(math.log2(before + min(len(x), 20 * rate) + hop))
    block = (size - before) // hop * hop
    response = _weighting(np.fft.rfftfreq(size, 1 / rate), rate)[:, None].astype(np.complex64)
    steps = len(x) // hop
    power = np.zeros(steps)
    for start in range(0, steps * hop, block):
        lead = min(before, start)
        piece = np.zeros((size, x.shape[1]), np.float32)
        part = x[start - lead : start + block]
        piece[before - lead : before - lead + len(part)] = part
        heard = np.fft.irfft(np.fft.rfft(piece, axis=0) * response, size, axis=0)[before:]
        count = min(block, steps * hop - start) // hop
        tenths = (heard[: count * hop] ** 2).reshape(count, hop, -1).mean(axis=1).sum(axis=1)
        power[start // hop : start // hop + count] = tenths
    blocks = np.convolve(power, np.ones(4) / 4, "valid")
    loud = blocks[blocks > 10 ** ((-70 + 0.691) / 10)]
    if not len(loud):
        return -math.inf
    kept = loud[loud > loud.mean() / 10]
    return float(-0.691 + 10 * math.log10(kept.mean()))


def _between(taps: int = 48) -> NDArray[np.float32]:
    """Filters that read a signal a quarter, half and three quarters past its middle sample."""
    at = np.arange(taps) - (taps // 2 - 1)
    shifts = np.array([0.25, 0.5, 0.75])[:, None]
    window = np.cos(np.pi * (at - shifts) / (taps + 1)) ** 2
    kernel = np.sinc(at - shifts) * window
    return np.asarray(kernel / kernel.sum(axis=1, keepdims=True), np.float32).T


def true_peak(x: Audio, rate: int = RATE) -> float:
    """The highest level between the samples too, in dBTP (4x oversampling)."""
    del rate  # the answer does not depend on it
    size = np.abs(x)
    top = float(size.max(initial=0.0))
    if top == 0.0:
        return -math.inf
    kernel, best = _between(), top
    taps = len(kernel)
    for channel in range(x.shape[1]):
        padded = np.pad(np.asarray(x[:, channel], np.float32), taps)
        # A peak between two samples stands next to a sample that is nearly as high.
        high = np.flatnonzero(size[:, channel] >= 0.6 * top)
        places = np.union1d(high, high - 1) + taps - (taps // 2 - 1)
        windows = np.lib.stride_tricks.sliding_window_view(padded, taps)
        for i in range(0, len(places), 50_000):
            best = max(best, float(np.abs(windows[places[i : i + 50_000]] @ kernel).max()))
    return 20 * math.log10(best)


def _limit(x: Audio, ceiling: float, rate: int) -> Audio:
    """Turn the level down smoothly around peaks, so that no sample passes the ceiling."""
    peaks = np.abs(x).max(axis=1)
    if float(peaks.max(initial=0.0)) <= ceiling:
        return x
    look = rate // 200
    size = 2 * look + 1
    allowed = np.minimum(1.0, ceiling / np.maximum(peaks, 1e-9)).astype(np.float64)
    count = math.ceil((len(x) + 2 * look) / size) * size
    padded = np.ones(count)
    padded[look : look + len(x)] = allowed
    rows = padded.reshape(-1, size)
    ahead = np.minimum.accumulate(rows, axis=1).ravel()
    back = np.minimum.accumulate(rows[:, ::-1], axis=1)[:, ::-1].ravel()
    lowest = np.minimum(back[: count - size + 1], ahead[size - 1 :])[: len(x)]
    # The mean of these minimums never exceeds what a sample allows: its window is in each.
    edged = np.concatenate([np.full(look, lowest[0]), lowest, np.full(look, lowest[-1])])
    total = np.concatenate([[0.0], np.cumsum(edged)])
    gain = (total[size:] - total[:-size]) / size
    return np.asarray(x * np.minimum(gain, allowed)[:, None], np.float32)


def master(
    x: Audio,
    target: float = -14.0,
    ceiling: float = -1.0,
    squash: float = 9.0,
    rate: int = RATE,
) -> Audio:
    """Bring a mix to a loudness in LUFS while keeping true peaks under ``ceiling`` dBTP.

    Peaks are turned down by ``squash`` dB at most. A mix that would need more, such as a few loud
    hits in near silence, comes out quieter than the target instead of flattened.
    """
    now = loudness(x, rate)
    if math.isinf(now):
        return x
    most = ceiling - true_peak(x, rate) + squash
    gain, limit, y = min(target - now, most), ceiling, x
    for _ in range(6):
        y = _limit(np.asarray(x * db(gain), np.float32), db(limit), rate)
        over = true_peak(y, rate) - ceiling
        short = target - loudness(y, rate)
        better = min(gain + short, most)
        if over <= 0.01 and abs(better - gain) <= 0.1:
            break
        if over > 0:
            limit -= over + 0.01
        gain = better
    return y
