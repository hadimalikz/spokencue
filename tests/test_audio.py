import math
import re
import shutil
import struct
import subprocess

import pytest

np = pytest.importorskip("numpy")

from spokencue.audio import (  # noqa: E402
    RATE,
    db,
    loudness,
    master,
    measure,
    read_audio,
    resample,
    speech_level,
    true_peak,
    write_wav,
)

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def tone(freq, seconds, level=0.0, rate=RATE):
    x = db(level) * np.sin(2 * np.pi * freq * np.arange(int(seconds * rate)) / rate)
    return np.stack([x, x], 1).astype(np.float32)


def noise(seconds, level=0.1, seed=1):
    x = np.random.default_rng(seed).normal(0, level, (int(seconds * RATE), 2))
    return x.astype(np.float32)


def wav(kind, channels, rate, bits, body, extensible=False):
    step = channels * bits // 8
    head = struct.pack("<HHIIHH", kind, channels, rate, rate * step, step, bits)
    if extensible:
        tail = struct.pack("<HHIH", 22, bits, 0, kind) + b"\0" * 14
        head = struct.pack("<H", 0xFFFE) + head[2:] + tail
    chunks = b"LIST" + struct.pack("<I", 3) + b"abc\0"  # an odd-sized chunk to step over
    chunks += b"fmt " + struct.pack("<I", len(head)) + head
    chunks += b"data" + struct.pack("<I", len(body)) + body
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


# ----------------------------------------------------------------------------------- files
@pytest.mark.parametrize("bits", [16, 24])
def test_written_files_read_back(tmp_path, bits):
    x = noise(0.1)
    write_wav(tmp_path / "new" / "x.wav", x, bits=bits)
    y = read_audio(tmp_path / "new" / "x.wav")
    assert y.shape == x.shape
    assert np.abs(y - x).max() < 2 / 2**bits * 1.6


@pytest.mark.parametrize("extensible", [False, True])
@pytest.mark.parametrize(
    ("kind", "bits", "body"),
    [
        (1, 8, bytes([192, 64])),
        (1, 16, struct.pack("<2h", 16384, -16384)),
        (1, 24, b"\0\0\x40\0\0\xc0"),
        (1, 32, struct.pack("<2i", 2**30, -(2**30))),
        (3, 32, struct.pack("<2f", 0.5, -0.5)),
        (3, 64, struct.pack("<2d", 0.5, -0.5)),
    ],
)
def test_wav_kinds(tmp_path, kind, bits, body, extensible):
    f = tmp_path / "x.wav"
    f.write_bytes(wav(kind, 1, RATE, bits, body, extensible))
    assert read_audio(f).tolist() == [[0.5, 0.5], [-0.5, -0.5]]


def test_surround_is_folded_to_stereo(tmp_path):
    f = tmp_path / "x.wav"
    f.write_bytes(wav(3, 4, RATE, 32, struct.pack("<4f", 0.4, 0.2, 0.0, 0.2)))
    assert read_audio(f) == pytest.approx(np.full((1, 2), 0.2))


def test_bad_files_are_explained(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_audio(tmp_path / "none.mp3")
    with pytest.raises(FileNotFoundError):
        read_audio(tmp_path / "none.wav")
    f = tmp_path / "x.wav"
    f.write_bytes(b"RIFF\0\0\0\0WAVE")
    with pytest.raises(ValueError, match="holds no audio"):
        read_audio(f)


def test_other_formats_ask_for_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    f = tmp_path / "x.mp3"
    f.write_bytes(b"ID3")
    with pytest.raises(RuntimeError, match="needs ffmpeg"):
        read_audio(f)


@needs_ffmpeg
def test_other_formats_through_ffmpeg(tmp_path):
    write_wav(tmp_path / "x.wav", tone(440, 0.5, -6))
    command = ["ffmpeg", "-v", "error", "-i", tmp_path / "x.wav", tmp_path / "x.flac"]
    subprocess.run(command, check=True)
    y = read_audio(tmp_path / "x.flac")
    assert np.abs(y - tone(440, 0.5, -6)).max() < 1e-3
    write_wav(tmp_path / "mono.wav", tone(440, 0.5, -6)[:, 0])
    command = ["ffmpeg", "-v", "error", "-i", tmp_path / "mono.wav", tmp_path / "mono.flac"]
    subprocess.run(command, check=True)
    # Mono must come out as loud as from the WAV file, on both sides.
    assert np.abs(read_audio(tmp_path / "mono.flac") - y).max() < 1e-3
    (tmp_path / "bad.mp3").write_bytes(b"not audio at all")
    with pytest.raises(ValueError, match="cannot read"):
        read_audio(tmp_path / "bad.mp3")


# ------------------------------------------------------------------------------- resampling
@pytest.mark.parametrize("old", [16000, 22050, 44100, 96000])
def test_resampling_keeps_length_pitch_and_level(old):
    y = resample(tone(1000, 1.0, -6, old), old, RATE)
    assert len(y) == RATE
    middle = slice(RATE // 10, -RATE // 10)
    assert np.abs(y - tone(1000, 1.0, -6))[middle].max() < 0.005


def test_resampling_removes_what_no_longer_fits():
    y = resample(tone(20000, 1.0, 0, 48000), 48000, 22050)
    assert np.abs(y[2000:-2000]).max() < 0.01


# -------------------------------------------------------------------------------- measuring
def test_measure_finds_the_hit():
    x = noise(1.0, 0.001)
    x[:4800] = 0
    x[24000:24480] += 0.8
    s = measure(x)
    assert s.length == 1.0
    assert s.peak == pytest.approx(0.505, abs=0.001)
    assert s.start == pytest.approx(0.5, abs=0.001)


def test_measure_silence():
    assert measure(np.zeros((480, 2), np.float32)).peak == 0


def test_speech_level_follows_the_voice_at_any_frame_rate():
    voice = np.concatenate([noise(1, 0.0005), noise(1, 0.2), noise(1, 0.0005)])
    for fps in (24, 29.97, 60):
        level = speech_level(voice, fps)
        assert len(level) == int(3 * fps)
        assert level.min() >= 0
        assert level.max() <= 1
        assert level[int(0.5 * fps)] < 0.1 < 0.9 < level[int(1.5 * fps)]
        assert level[int(2.9 * fps)] < 0.1
    assert not speech_level(np.zeros((RATE, 2), np.float32)).any()


# --------------------------------------------------------------------------------- loudness
def test_loudness_of_the_reference_tone():
    # BS.1770: a 997 Hz sine on one channel at 0 dBFS reads -3.01 LUFS, so on both it reads 0.
    assert loudness(tone(997, 5, -20)) == pytest.approx(-20, abs=0.05)
    one = tone(997, 5, 0)
    one[:, 1] = 0
    assert loudness(one) == pytest.approx(-3.01, abs=0.05)


def test_loudness_ignores_pauses():
    talk = tone(997, 5, -20)
    pause = np.zeros((20 * RATE, 2), np.float32)
    assert loudness(np.concatenate([talk, pause, talk])) == pytest.approx(-20, abs=0.15)


def test_loudness_edge_cases():
    assert loudness(np.zeros((RATE, 2), np.float32)) == -math.inf
    assert loudness(np.zeros((0, 2), np.float32)) == -math.inf
    assert loudness(tone(997, 0.1, -20)) == pytest.approx(-20, abs=0.5)


def test_loudness_does_not_depend_on_the_block_borders():
    x = noise(45, 0.05)
    assert loudness(x) == pytest.approx(loudness(x[7 * RATE :]), abs=0.05)


@needs_ffmpeg
def test_loudness_and_true_peak_agree_with_ffmpeg(tmp_path):
    swell = np.linspace(0.02, 1, 25 * RATE)[:, None].astype(np.float32)
    x = noise(25, 0.12) * swell + tone(80, 25, -20)
    write_wav(tmp_path / "x.wav", x)
    command = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(tmp_path / "x.wav")]
    command += ["-af", "ebur128=peak=true", "-f", "null", "-"]
    text = subprocess.run(command, capture_output=True, text=True, check=True).stderr
    summary = text[text.rindex("Summary:") :]
    level, peak = (float(re.search(p, summary)[1]) for p in (r"I:\s+(\S+) LUFS", r"Peak:\s+(\S+)"))
    assert loudness(x) == pytest.approx(level, abs=0.1)
    assert true_peak(x) == pytest.approx(peak, abs=0.2)


def test_true_peak_sees_between_samples():
    # A quarter-rate sine sampled 45 degrees off its peaks: samples reach 0.707, the wave 1.0.
    x = np.sin(np.pi / 2 * np.arange(RATE) + np.pi / 4)
    x = np.stack([x, x], 1).astype(np.float32)
    assert 20 * math.log10(np.abs(x).max()) == pytest.approx(-3.01, abs=0.01)
    assert true_peak(x[100:-100]) == pytest.approx(0, abs=0.35)
    assert true_peak(np.zeros((10, 2), np.float32)) == -math.inf


@pytest.mark.parametrize("level", [0.003, 0.05, 0.3])
def test_master_reaches_the_target_below_the_ceiling(level):
    x = noise(6, level)
    x[RATE : RATE + 200] += 9 * level  # a hard hit that has to be held back
    y = master(x, -14, -1)
    assert loudness(y) == pytest.approx(-14, abs=0.15)
    assert true_peak(y) <= -0.98
    assert y.shape == x.shape


def test_master_does_not_flatten_a_quiet_mix_with_one_loud_hit():
    x = noise(6, 0.001)
    x[RATE : RATE + 200] += 0.9
    y = master(x, -14, -1)
    assert true_peak(y) <= -0.98
    quiet = slice(3 * RATE, 4 * RATE)
    gained = 20 * math.log10(np.abs(y[quiet]).mean() / np.abs(x[quiet]).mean())
    assert gained == pytest.approx(9 - 1 - true_peak(x), abs=0.1)


def test_master_leaves_silence_alone():
    assert not master(np.zeros((RATE, 2), np.float32)).any()
