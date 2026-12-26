import csv
import io
import json
import pickle

import pytest

from spokencue import Cue, Plan, PlanError, Transcript, Word, markers


def say(text, step=0.5, start=0.0):
    return Transcript(
        [Word(w, start + i * step, start + (i + 1) * step) for i, w in enumerate(text.split())]
    )


FIRST = say("The wind howls all night and then a light appears")
SECOND = say("The cold wind howls all night long and then a light appears", 0.6)


def test_hits_and_beds():
    plan = Plan()
    plan.hit("light", sound="ding", name="lamp", offset=-0.1, gain=-3)
    plan.hit("light appears", edge="end")
    plan.hit(1.25)
    plan.bed("wind", "and then", sound="wind", fade=0.5)
    cues = plan.resolve(FIRST)
    assert [(c.name, c.time, c.end) for c in cues] == [
        ("wind", 0.5, 2.5),
        ("1.25", 1.25, None),
        ("lamp", pytest.approx(3.9), None),
        ("light appears", 5.0, None),
    ]
    assert (cues[2].phrase, cues[2].sound, cues[2].gain) == ("light", "ding", -3)


def test_the_same_plan_fits_another_recording():
    plan = Plan()
    plan.hit("light", name="lamp")
    plan.hit("howls")
    plan.hit(2.0, name="logo")
    plan.hit("cold")
    moves = plan.moved(FIRST, SECOND)
    assert [m.name for m in moves] == ["lamp", "howls", "logo", "cold"]
    assert [m.by for m in moves] == [pytest.approx(2.0), pytest.approx(0.8), 0, None]
    assert (moves[3].old, moves[3].new) == (None, pytest.approx(0.6))


def test_all_lost_phrases_are_reported_together():
    plan = Plan()
    plan.hit("the moon", name="moon")
    plan.hit("light")
    plan.hit("lights appear", name="lamp")
    plan.bed("light", "wind", name="backwards")
    with pytest.raises(PlanError) as e:
        plan.resolve(FIRST)
    assert [p.split(":")[0] for p in e.value.problems] == ["moon", "lamp", "backwards"]
    assert 'closest: "light appears"' in e.value.problems[1]
    assert pickle.loads(pickle.dumps(e.value)).problems == e.value.problems


def test_a_bed_must_end_after_it_starts():
    plan = Plan()
    plan.bed(3, 2)
    with pytest.raises(PlanError, match="before it starts"):
        plan.resolve()


def test_phrases_need_a_transcript_and_fixed_times_do_not():
    plan = Plan()
    plan.hit(1)
    assert plan.resolve()[0].time == 1
    plan.hit("wind")
    with pytest.raises(PlanError, match="needs a transcript"):
        plan.resolve()


def test_times_never_go_below_zero():
    plan = Plan()
    plan.hit("the wind", offset=-1)
    assert plan.resolve(FIRST)[0].time == 0


@pytest.mark.parametrize("options", [{"edge": "middle"}, {"align": "end"}, {"rate": 0}, {"nth": 0}])
def test_bad_options_are_refused_at_once(options):
    with pytest.raises(ValueError):
        Plan().hit("wind", **options)


TOML = """
transcript = "voice.json"
sounds = "sounds"
fps = 24

[aliases]
Aurora = "a light"

[[cue]]
at = "Aurora"
name = "lamp"
sound = "ding"
after = "all night"
gain = -6

[[cue]]
at = 1
until = "and then"
sound = "wind"

[[music]]
file = "bed.ogg"
gain = -8
"""


def test_plan_from_toml_and_json(tmp_path):
    FIRST.save(tmp_path / "voice.json")
    (tmp_path / "plan.toml").write_text(TOML, encoding="utf-8")
    plan = Plan.load(tmp_path / "plan.toml")
    assert (plan.fps, plan.sounds_dir) == (24, tmp_path / "sounds")
    assert plan.music[0].file == str(tmp_path / "bed.ogg")
    cues = plan.resolve()
    assert [(c.name, c.time, c.end) for c in cues] == [("1", 1, 2.5), ("lamp", 3.5, None)]

    data = {
        "transcript": "voice.json",
        "sounds": "sounds",
        "aliases": {"Aurora": "a light"},
        "cue": [
            {"at": "Aurora", "name": "lamp", "sound": "ding", "after": "all night", "gain": -6},
            {"at": 1, "until": "and then", "sound": "wind"},
        ],
    }
    (tmp_path / "plan.json").write_text(json.dumps(data), encoding="utf-8")
    assert Plan.load(tmp_path / "plan.json").resolve() == cues


def test_every_mistake_in_a_file_is_named():
    data = {
        "transcrpt": "x",
        "cue": [{"at": "wind", "gian": 3}, {"sound": "pop"}, {"at": "wind", "edge": "top"}],
        "music": [{"gain": 1}],
    }
    with pytest.raises(PlanError) as e:
        Plan.from_data(data)
    text = str(e.value)
    assert len(e.value.problems) == 5
    assert "the plan: unknown setting 'transcrpt' (did you mean 'transcript'?)" in text
    assert "cue 1 (wind): unknown setting 'gian' (did you mean 'gain'?)" in text
    assert "cue 2 (None): 'at' is missing" in text
    assert "cue 3 (wind): edge must be" in text
    assert "music 1: 'file' is missing" in text


def test_broken_toml_names_the_file(tmp_path):
    (tmp_path / "plan.toml").write_text("fps = ", encoding="utf-8")
    with pytest.raises(PlanError, match=r"plan\.toml"):
        Plan.load(tmp_path / "plan.toml")


def test_markers():
    cues = [Cue(1.02, name="a, b", phrase="a b"), Cue(2, end=3.5, name="wind", sound="wind")]
    data = json.loads(markers(cues, 25))
    assert data["fps"] == 25
    assert [(c["frame"], c["end_frame"]) for c in data["cues"]] == [(26, None), (50, 88)]
    rows = list(csv.DictReader(io.StringIO(markers(cues, 25, "csv"))))
    assert [r["name"] for r in rows] == ["a, b", "wind"]
    assert markers(cues, form="audacity") == "1.0200\t1.0200\ta, b\n2.0000\t3.5000\twind\n"
    with pytest.raises(ValueError, match="unknown format"):
        markers(cues, form="xml")
