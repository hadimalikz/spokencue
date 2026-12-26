import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import spokencue
from spokencue import Transcript, Word
from spokencue.cli import main

PLAN = """
transcript = "one.json"
fps = 60

[[cue]]
at = "the tower"
name = "tower"

[[cue]]
at = "signal"
"""


def record(path, text, step):
    Transcript([Word(w, i * step, (i + 1) * step) for i, w in enumerate(text.split())]).save(path)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    record("one.json", "now the tower sends a signal", 0.5)
    record("two.json", "right now the tower sends a signal", 0.4)
    record("lost.json", "now the mast sends a signal", 0.5)
    (tmp_path / "plan.toml").write_text(PLAN, encoding="utf-8")
    return tmp_path


def run(capsys, *args):
    code = main(args)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_find(project, capsys):
    assert run(capsys, "find", "one.json", "the tower", "--fps", "60") == (
        0,
        "    0.500 - 1.500 s   frame 30\n",
        "",
    )
    code, out, err = run(capsys, "find", "one.json", "the towers")
    assert (code, out) == (1, "")
    assert 'closest: "the tower" at 0.50s' in err


def test_check(project, capsys):
    assert run(capsys, "check", "plan.toml") == (0, "OK: 2 cues\n", "")
    code, _, err = run(capsys, "check", "plan.toml", "--transcript", "lost.json")
    assert code == 1
    assert err.startswith("error: tower: 'the tower' is not said in the transcript")


def test_moved(project, capsys):
    code, out, _ = run(capsys, "moved", "plan.toml", "one.json", "two.json")
    assert code == 0
    assert out.splitlines() == [
        "     0.500s ->      0.800s    +0.300s  tower",
        "     2.500s ->      2.400s    -0.100s  signal",
    ]
    code, out, err = run(capsys, "moved", "plan.toml", "one.json", "lost.json")
    assert code == 1
    assert "not said" in out
    assert err == "1 of 2 cues have lost their phrase\n"


def test_markers(project, capsys):
    code, out, _ = run(capsys, "markers", "plan.toml")
    assert code == 0
    assert [c["frame"] for c in json.loads(out)["cues"]] == [30, 150]
    run(capsys, "markers", "plan.toml", "--format", "csv", "--fps", "10", "-o", "m.csv")
    assert (project / "m.csv").read_text(encoding="utf-8").splitlines()[1].startswith("tower,0.5,5")


def test_convert(project, capsys):
    (project / "a.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nhi there\n", encoding="utf-8")
    assert run(capsys, "convert", "a.srt", "a.json")[0] == 0
    assert Transcript.load("a.json").at("hi") == 1


def test_mix(project, capsys):
    np = pytest.importorskip("numpy")
    from spokencue.audio import write_wav

    write_wav("voice.wav", np.random.default_rng(0).normal(0, 0.1, (144000, 2)))
    write_wav("sounds/pop.wav", np.random.default_rng(1).normal(0, 0.1, (4800, 2)))
    text = 'voice = "voice.wav"\nsounds = "sounds"\n' + PLAN + 'sound = "pop"\n'
    (project / "plan.toml").write_text(text, encoding="utf-8")
    assert run(capsys, "check", "plan.toml")[0] == 0
    code, out, _ = run(capsys, "mix", "plan.toml", "-o", "out/mix.wav")
    assert code == 0
    assert out.startswith("out/mix.wav: 3.0s, 1 sounds, -14.0 LUFS")

    (project / "plan.toml").write_text(text.replace('"pop"', '"zap"'), encoding="utf-8")
    for command in ("check", "mix"):
        code, _, err = run(capsys, command, "plan.toml")
        assert code == 1
        assert "no sound file for 'zap'" in err


@pytest.mark.parametrize("args", [("check", "none.toml"), ("find", "none.json", "hi")])
def test_missing_files_give_a_plain_message(project, capsys, args):
    code, _, err = run(capsys, *args)
    assert code == 1
    assert err.startswith("error: ")
    assert "Traceback" not in err


def test_the_core_needs_no_numpy(project):
    code = (
        "import sys; sys.modules['numpy'] = None\n"
        "from spokencue.cli import main\n"
        "assert main(['check', 'plan.toml']) == 0\n"
        "sys.exit(main(['mix', 'plan.toml']))"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(spokencue.__file__).parents[1])}
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, env=env
    )
    assert done.returncode == 1
    assert done.stdout == "OK: 2 cues\n"
    assert "pip install 'spokencue[audio]'" in done.stderr


def test_version(capsys):
    with pytest.raises(SystemExit):
        main(["--version"])
    assert capsys.readouterr().out.strip() == f"spokencue {spokencue.__version__}"
