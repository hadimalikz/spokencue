from itertools import pairwise

import pytest

from spokencue import EASINGS, Track, bezier, clamp, ease, progress, visible, wiggle


@pytest.mark.parametrize("name", EASINGS)
def test_every_curve_runs_from_0_to_1_without_jumps(name):
    # Exactly 0, so that "if progress(...) > 0" hides what has not started yet.
    assert (ease(name, 0), ease(name, 1)) == (0, 1)
    steps = [ease(name, i / 1000) for i in range(1001)]
    assert max(abs(b - a) for a, b in pairwise(steps)) < 0.03


def test_ease_clamps_time_and_takes_functions():
    assert ease("back", -1) == 0
    assert ease("back", 2) == 1
    assert ease(lambda t: t * 10, 0.5) == 5


def test_unknown_curve_lists_the_known_ones():
    with pytest.raises(ValueError, match=r"unknown easing 'bouncy'.*linear"):
        ease("bouncy", 0.5)


def test_back_overshoots_and_settle_does_not():
    assert max(ease("back", i / 100) for i in range(100)) > 1.05
    assert max(ease("settle", i / 100) for i in range(100)) <= 1


def test_bezier_matches_css_ease_in_out():
    curve = bezier(0.42, 0, 0.58, 1)
    assert curve(0.5) == pytest.approx(0.5, abs=1e-4)
    assert curve(0.25) == pytest.approx(0.1292, abs=1e-3)
    assert curve(0.25) + curve(0.75) == pytest.approx(1, abs=1e-4)


def test_progress():
    assert progress(0.9, 1, 2) == 0
    assert progress(2, 1, 2, "linear") == 0.5
    assert progress(9, 1, 2) == 1
    assert (progress(0.99, 1, 0), progress(1, 1, 0)) == (0, 1)


def test_visible_fades_inside_its_time():
    assert visible(0.99, 1, 3) == 0 == visible(3.01, 1, 3)
    assert visible(2, 1, 3) == 1
    assert 0 < visible(1.1, 1, 3) < 1
    assert visible(3, 1, 3) == pytest.approx(0)
    assert visible(1, 1, 3, fade_in=0) == 1


def test_track_holds_eases_and_sorts():
    track = Track([(2, 100, "linear"), (0, 0), (3, 50, "linear")])
    assert [track(t) for t in (-1, 0, 1, 2, 2.5, 3, 9)] == [0, 0, 50, 100, 75, 50, 50]


def test_track_of_points():
    assert Track([(0, (0, 10)), (1, (10, 30), "linear")])(0.5) == (5, 20)


def test_track_jumps_when_two_keys_share_a_time():
    track = Track([(0, 0), (1, 1), (1, 5), (2, 5)])
    assert (track(0.999) < 1.01, track(1)) == (True, 5)


def test_track_needs_a_key():
    with pytest.raises(ValueError):
        Track([])


def test_wiggle_repeats_exactly_and_stays_in_range():
    values = [wiggle(i / 60, 3, 10, seed=4) for i in range(2000)]
    assert values == [wiggle(i / 60, 3, 10, seed=4) for i in range(2000)]
    assert values != [wiggle(i / 60, 3, 10, seed=5) for i in range(2000)]
    assert max(map(abs, values)) <= 10
    assert max(values) - min(values) > 5
    assert max(abs(b - a) for a, b in pairwise(values)) < 2


def test_clamp():
    assert [clamp(x) for x in (-1, 0.5, 2)] == [0, 0.5, 1]
