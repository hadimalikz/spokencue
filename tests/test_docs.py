"""What the README shows has to work, and give the output that it shows."""

import re
import runpy
import shutil
import sys
from pathlib import Path

import pytest

from spokencue import Plan
from spokencue.cli import main

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def blocks(language):
    return re.findall(rf"^```{language}\n(.*?)^```", README, re.M | re.S)


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    pytest.importorskip("numpy")
    folder = tmp_path_factory.mktemp("docs") / "two_takes"
    folder.mkdir()
    for f in (ROOT / "examples" / "two_takes").iterdir():
        if f.suffix in (".py", ".json", ".toml"):
            shutil.copy(f, folder)
    runpy.run_path(str(folder / "make_audio.py"), run_name="__main__")
    return folder


def test_python_blocks(example, monkeypatch):
    monkeypatch.chdir(example)
    names = {}
    checked = 0
    for block in blocks("python"):
        exec(block, names)
        for call, shown in re.findall(r"^(voice\.\S.*?)\s+# ([\d.]+)$", block, re.M):
            assert eval(call, names) == pytest.approx(float(shown)), call
            checked += 1
    assert checked == 3
    assert (example / "mix.wav").exists()
    assert names["satellite"](2.86) == (1200, 0)
    assert names["satellite"](3.86) == (800, 1)


def test_console_blocks(example, monkeypatch, capsys):
    monkeypatch.chdir(example)
    shown = blocks("console")
    assert len(shown) == 3
    for block in shown:
        command, output = block.split("\n", 1)
        words = command.removeprefix("$ spokencue ").split()
        assert main(words) == 0
        assert capsys.readouterr().out == output


def test_the_plan_shown_is_a_valid_one():
    (block,) = blocks("toml")
    import tomllib

    assert [e.label for e in Plan.from_data(tomllib.loads(block)).entries] == ["bars drop", "beam"]


def test_every_plan_setting_is_documented():
    from spokencue.plan import _CUE_KEYS, _MUSIC_KEYS, _PLAN_KEYS

    text = (ROOT / "docs" / "plans.md").read_text(encoding="utf-8")
    documented = set(re.findall(r"`\[*(\w+)\]*`", text))
    assert {*_CUE_KEYS, *_MUSIC_KEYS, *_PLAN_KEYS} <= documented


def test_links_between_files():
    for f in [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")]:
        text = f.read_text(encoding="utf-8")
        for link in re.findall(r"\]\((?!https?:)([^)#]+)|(?:srcset|src)=\"([^\"]+)\"", text):
            target = link[0] or link[1]
            assert (f.parent / target).exists(), f"{f.name} links to {target}"


def test_drawing_example(example, tmp_path, monkeypatch, capsys):
    pytest.importorskip("PIL")
    out = tmp_path / "out.gif"
    monkeypatch.setattr(sys, "argv", ["draw_frames.py", str(example / "take1.json"), str(out)])
    runpy.run_path(str(ROOT / "examples" / "draw_frames.py"), run_name="__main__")
    assert "109 frames" in capsys.readouterr().out
    assert out.stat().st_size > 1000


def test_figure_is_up_to_date():
    figure = runpy.run_path(str(ROOT / "docs" / "make_figure.py"))["figure"]
    for mode in ("light", "dark"):
        assert (ROOT / "docs" / f"takes-{mode}.svg").read_text(encoding="utf-8") == figure(mode)
