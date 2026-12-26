import pytest

np = pytest.importorskip("numpy")

from spokencue import Cue, Music, Plan, PlanError, Transcript, Word  # noqa: E402
from spokencue.audio import RATE, loudness, read_audio, write_wav  # noqa: E402
from spokencue.mix import Sounds, mix, mix_plan  # noqa: E402


def hit(before, after=0.2, level=0.5):
    """A sound with a soft lead-in that hits ``before`` seconds after its start."""
    a, b = int(before * RATE), int(after * RATE)
    x = np.concatenate([np.linspace(0, 0.1, a), np.exp(-np.arange(b) / (0.02 * RATE))]) * level
    return np.stack([x, x], 1).astype(np.float32)


def loudest(x, start=0.0, end=None):
    """The time of the loudest sample in a stretch of audio."""
    a = int(start * RATE)
    return (
        a + int(np.abs(x[a : None if end is None else int(end * RATE)]).max(axis=1).argmax())
    ) / RATE


@pytest.fixture
def folder(tmp_path):
    write_wav(tmp_path / "pop.wav", hit(0.05))
    write_wav(tmp_path / "pop_2.wav", hit(0.3, level=0.1))
    write_wav(tmp_path / "riser" / "long one.wav", hit(1.2))
    write_wav(tmp_path / "wind-1.wav", np.full((RATE // 2, 2), 0.2, np.float32))
    return tmp_path


def test_names_of_sounds(folder):
    files = Sounds.folder(folder).files
    assert {name: len(paths) for name, paths in files.items()} == {"pop": 2, "riser": 1, "wind": 1}
    with pytest.raises(FileNotFoundError, match="no such sound folder"):
        Sounds.folder(folder / "nowhere")


def test_every_hit_lands_on_its_cue(folder):
    cues = [Cue(2, sound="pop"), Cue(4, sound="pop"), Cue(6, sound="riser"), Cue(8, sound="pop")]
    m = mix(cues, folder, loudness=None)
    for cue in cues:
        assert loudest(m.audio, cue.time - 0.9, cue.time + 0.9) == pytest.approx(
            cue.time, abs=0.006
        )
    assert [p.file.name for p in m.placed] == ["pop.wav", "pop_2.wav", "long one.wav", "pop.wav"]
    assert m.placed[2].start == pytest.approx(6 - 1.2, abs=0.006)


@pytest.mark.parametrize("rate", [0.5, 2.0])
def test_hits_stay_on_time_when_sped_up_or_slowed_down(folder, rate):
    m = mix([Cue(3, sound="riser", rate=rate)], folder, loudness=None)
    assert loudest(m.audio) == pytest.approx(3, abs=0.012)


def test_a_hit_before_its_own_lead_in_is_still_on_time(folder):
    m = mix([Cue(0.5, sound="riser")], folder, loudness=None)
    assert m.placed[0].start < 0
    assert loudest(m.audio) == pytest.approx(0.5, abs=0.006)


def test_align_start(folder):
    m = mix([Cue(1, sound="riser", align="start")], folder, loudness=None)
    # Its lead-in passes 3 % of the top level after 0.36 s, and it hits after 1.2 s.
    assert loudest(m.audio) == pytest.approx(1 + 1.2 - 0.36, abs=0.01)


def test_levels_are_evened_out_before_gain(folder):
    cues = [Cue(1, sound="pop", pick=0), Cue(2, sound="pop", pick=1, gain=-6)]
    x = mix(cues, folder, loudness=None, effects_gain=0).audio
    first, second = np.abs(x[: RATE * 3 // 2]).max(), np.abs(x[RATE * 3 // 2 :]).max()
    assert first == pytest.approx(0.5, abs=0.01)
    assert second / first == pytest.approx(0.501, abs=0.01)


def test_beds_loop_and_fade(folder):
    m = mix([Cue(1, end=4, sound="wind", fade=0.5)], folder, loudness=None, effects_gain=0)
    level = np.abs(m.audio).max(axis=1)
    assert m.length == 4
    assert not level[:RATE].any()
    assert level[int(1.5 * RATE) : int(3.5 * RATE)].min() == pytest.approx(0.5, abs=0.01)
    assert level[int(1.25 * RATE)] == pytest.approx(0.25, abs=0.01)
    assert level[-1] == 0


def test_long_hits_are_cut_short(tmp_path):
    write_wav(tmp_path / "boom.wav", hit(0.1, 9))
    assert mix([Cue(1, sound="boom")], tmp_path, loudness=None).length < 4.6
    assert mix([Cue(1, sound="boom")], tmp_path, loudness=None, longest_hit=None).length > 9


def test_missing_sounds_are_reported_once(folder):
    cues = [Cue(1, sound="zap"), Cue(2, sound="pop"), Cue(3, sound="zap"), Cue(4)]
    m = mix(cues, folder)
    assert m.missing == ["zap"]
    assert len(m.placed) == 1


def test_music_dips_under_the_voice(folder):
    t = np.arange(4 * RATE) / RATE
    voice = np.where((t > 1.5) & (t < 3), 0.3 * np.sin(2 * np.pi * 3000 * t), 0)
    voice = np.stack([voice, voice], 1).astype(np.float32)
    write_wav(folder / "bed.wav", np.stack([np.sin(2 * np.pi * 100 * t[:RATE])] * 2, 1))
    m = mix([], folder, voice, [Music(str(folder / "bed.wav"))], length=4, loudness=None)
    music = m.audio - voice

    def level(a, b):
        return float(np.sqrt((music[int(a * RATE) : int(b * RATE)] ** 2).mean()))

    assert level(1.25, 1.45) == pytest.approx(0.1, rel=0.05)
    assert 20 * np.log10(level(2, 2.2) / 0.1) == pytest.approx(-7, abs=0.5)
    with pytest.raises(ValueError, match="mix_plan"):
        mix([], folder, voice, [Music("bed.wav", at="a phrase")])


def test_nothing_to_mix(folder):
    m = mix([], folder)
    assert (m.length, m.placed, m.missing) == (0, [], [])


def test_the_final_mix_is_levelled(folder):
    voice = np.random.default_rng(0).normal(0, 0.02, (5 * RATE, 2)).astype(np.float32)
    m = mix([Cue(2, sound="pop")], folder, voice)
    assert loudness(m.audio) == pytest.approx(-14, abs=0.15)
    assert np.abs(m.audio).max() < 0.9


def test_a_whole_plan(folder):
    words = [
        Word(w, i * 0.5, i * 0.5 + 0.5)
        for i, w in enumerate(["one", "two", "three", "four", "five"])
    ]
    Transcript(words).save(folder / "voice.json")
    write_wav(folder / "voice.wav", np.zeros((3 * RATE, 2), np.float32))
    write_wav(folder / "bed.wav", hit(0.1, 1))
    plan = Plan.from_data(
        {
            "transcript": "voice.json",
            "voice": "voice.wav",
            "sounds": ".",
            "loudness": -20,
            "cue": [{"at": "four", "sound": "pop"}],
            "music": [{"file": "bed.wav", "at": "two", "until": "three", "gain": -20}],
        },
        folder,
    )
    m = mix_plan(plan)
    m.write(folder / "out" / "mix.wav")
    assert loudest(read_audio(folder / "out" / "mix.wav")) == pytest.approx(1.5, abs=0.006)
    assert not m.audio[: RATE // 2 - 10].any()
    plan.hit("six")
    with pytest.raises(PlanError):
        mix_plan(plan)
