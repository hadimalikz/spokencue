"""Make the sounds of this example: three effects, and a stand-in voice that hums every word.

python examples/two_takes/make_audio.py
"""

from pathlib import Path

import numpy as np

from spokencue import Transcript
from spokencue.audio import RATE, write_wav

HERE = Path(__file__).parent


def seconds(length):
    return np.arange(int(length * RATE)) / RATE


def save(name, x):
    write_wav(HERE / name, np.stack([x, x], axis=1).astype(np.float32))


def effects():
    t = seconds(0.18)
    save("sounds/pop.wav", np.sin(2 * np.pi * (300 * t + 1500 * t**2)) * np.exp(-t * 30))
    t = seconds(0.9)
    air = np.convolve(np.random.default_rng(1).normal(0, 1, len(t)), np.ones(12) / 12, "same")
    save("sounds/whoosh.wav", air * np.exp(-(((t - 0.55) / 0.14) ** 2)) * 0.8)
    t = seconds(1.4)
    bell = sum(np.sin(2 * np.pi * f * t) / (i + 1) for i, f in enumerate((1318, 2637, 3951)))
    save("sounds/ding.wav", bell * np.exp(-t * 5) * 0.4)


def voice(take):
    words = Transcript.load(HERE / f"{take}.json").words
    x = np.zeros(int((words[-1].end + 0.6) * RATE))
    for i, w in enumerate(words):
        t = seconds(w.end - w.start)
        pitch = 150 + 25 * np.sin(i * 1.7)
        hum = sum(np.sin(2 * np.pi * pitch * k * t) / k**1.5 for k in range(1, 9))
        at = int(w.start * RATE)
        x[at : at + len(t)] += hum * np.sin(np.pi * t / (w.end - w.start)) ** 0.5 * 0.12
    save(f"{take}.wav", x)


if __name__ == "__main__":
    effects()
    voice("take1")
    voice("take2")
    print(f"wrote sounds/, take1.wav and take2.wav in {HERE}")
