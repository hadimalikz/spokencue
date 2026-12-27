import json
import pickle
from types import SimpleNamespace

import pytest

from spokencue import PhraseNotFound, Transcript, Word, normalize


def say(text, start=0.0, step=0.5, aliases=None):
    """A transcript in which every word takes ``step`` seconds, without gaps."""
    words = [Word(w, start + i * step, start + (i + 1) * step) for i, w in enumerate(text.split())]
    return Transcript(words, aliases)


STORY = "A phone with no signal can still reach the other end. The other end is a satellite."


# ------------------------------------------------------------------------------- matching
@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Hello,", "hello"),
        ("Café", "CAFE"),
        ("don't", "dont"),
        ("don\u2019t", "don't"),
        ("STRASSE", "straße"),
        ("İstanbul", "istanbul"),
        ("كِتاب", "كتاب"),  # Arabic with and without vowel marks
        ("ﬁne", "fine"),
    ],
)
def test_normalize_ignores_case_accents_and_punctuation(a, b):
    assert normalize(a) == normalize(b) != ""


def test_normalize_keeps_vowel_signs_that_change_the_word():
    assert normalize("कि") != normalize("की")


def test_phrase_gives_start_and_end():
    t = say(STORY)
    assert t.at("other end") == 4.5
    assert t.end("other end") == 5.5
    span = t.span("the other end")
    assert (span.start, span.end, span.first, span.last) == (4.0, 5.5, 8, 10)


def test_words_are_whole():
    t = say("another end of the bend")
    with pytest.raises(PhraseNotFound):
        t.at("other end")  # inside "another end"
    with pytest.raises(PhraseNotFound):
        t.at("the ben")


@pytest.mark.parametrize("phrase", ["e-mail", "email", "e mail", "E-Mail!"])
def test_tools_may_cut_words_differently(phrase):
    assert say("send an e -mail now").at(phrase) == 1.0
    assert say("send an email now").at(phrase) == 1.0


def test_scripts_without_spaces():
    t = Transcript([Word(c, i, i + 1) for i, c in enumerate("今天天气很好")])
    assert t.at("天气") == 2
    assert t.end("很好") == 6


def test_urdu_phrase():
    t = say("یہ ایک چھوٹی سی کہانی ہے۔")
    assert (t.at("کہانی ہے"), t.end("کہانی ہے")) == (2.0, 3.0)


# ------------------------------------------------------------------------- choosing a match
def test_after_a_time_a_phrase_or_a_span():
    t = say(STORY)
    second = 5.5
    assert t.at("the other end", after=4.1) == second
    assert t.at("the other end", after="the other end") == second
    assert t.at("the other end", after=t.span("signal can")) == 4.0


def test_after_includes_a_phrase_that_starts_exactly_then():
    assert say(STORY).at("the other end", after=4.0) == 4.0


def test_nth_counts_without_overlaps():
    t = say("ha ha ha ha")
    assert t.at("ha", nth=3) == 1.0
    assert t.at("ha ha", nth=2) == 1.0
    with pytest.raises(PhraseNotFound, match="only said 2 times"):
        t.at("ha ha", nth=3)
    with pytest.raises(ValueError, match="nth"):
        t.at("ha", nth=0)


def test_all_places():
    assert [s.start for s in say(STORY).all("the other end")] == [4.0, 5.5]
    assert say(STORY).all("the moon") == []


def test_near_matches_word_forms():
    t = say("she asks him about the towers")
    assert t.near("ask", 0) == 0.5
    assert t.near("tower", 0) == 2.5
    assert t.near("tower", 0, within=1) is None
    assert t.near("him", 1.5) is None


# --------------------------------------------------------------------------------- aliases
def test_alias_finds_both_spellings():
    t = say("from Norvick to Noorvik", aliases={"Noorvik": "Norvick"})
    assert [s.start for s in t.all("Noorvik")] == [0.5, 1.5]
    assert t.at("to Noorvik") == 1.0


def test_alias_of_several_words():
    t = say("on the I S S today", aliases={"Space Station": "ISS"})
    assert (t.at("Space Station"), t.end("space-station")) == (1.0, 2.5)


# --------------------------------------------------------------------------------- mistakes
def test_error_names_the_closest_phrase():
    with pytest.raises(PhraseNotFound) as e:
        say(STORY).at("the other hand")
    assert e.value.suggestion == "the other end."
    assert '"the other end." at 4.00s' in str(e.value)


def test_error_names_every_equally_close_phrase():
    with pytest.raises(PhraseNotFound) as e:
        say("the red tower and the bed tower").at("the led tower")
    message = str(e.value)
    assert '"the red tower" at 0.00s' in message
    assert '"the bed tower" at 2.00s' in message
    # Overlapping stretches of the same place are not named again.
    assert message.count('tower" at') == 2
    assert e.value.suggestion == "the red tower"


def test_suggestion_stays_the_best_when_a_later_phrase_is_closer():
    with pytest.raises(PhraseNotFound) as e:
        say("the red towers and the bed tower").at("the led tower")
    message = str(e.value)
    # Named in spoken order, but the suggestion is the closest one.
    assert message.index("the red towers") < message.index("the bed tower")
    assert e.value.suggestion == "the bed tower"


def test_error_names_at_most_three_close_phrases():
    text = "the red tower the bed tower the fed tower the wed tower"
    with pytest.raises(PhraseNotFound) as e:
        say(text).at("the led tower")
    message = str(e.value)
    assert message.count('tower" at') == 3
    assert "the wed tower" not in message


def test_errors_survive_the_trip_out_of_a_worker_process():
    with pytest.raises(PhraseNotFound) as e:
        say(STORY).at("the other hand")
    copy = pickle.loads(pickle.dumps(e.value))
    assert (str(copy), copy.phrase) == (str(e.value), "the other hand")
    assert copy.suggestion == "the other end."


def test_words_out_of_order_are_still_found():
    t = Transcript([Word("late", 5, 6), Word("early", 1, 2), Word("late", 7, 8)])
    assert (t.at("early", after=0.5), t.at("late", after=6)) == (1, 7)


def test_error_shows_what_is_said_instead():
    with pytest.raises(PhraseNotFound, match=r"after 5\.50s \(next words: The other end is"):
        say(STORY).at("zzz", after=5.5)
    with pytest.raises(PhraseNotFound, match="nothing is said there"):
        say(STORY).at("phone", after=100)


def test_punctuation_alone_cannot_be_looked_up():
    with pytest.raises(ValueError, match="no word"):
        say(STORY).at("...")


def test_empty_transcript():
    t = Transcript([])
    assert (len(t), t.duration) == (0, 0.0)
    with pytest.raises(PhraseNotFound):
        t.at("anything")


def test_times_must_be_numbers():
    with pytest.raises(ValueError, match="no usable time"):
        Transcript([Word("a", float("nan"), 1)])


# --------------------------------------------------------------------------------- formats
WORDS = [("Hello", 0.1, 0.4), ("big", 0.5, 0.7), ("world.", 0.8, 1.2)]
ROWS = [{"word": f" {w}", "start": a, "end": b, "probability": 0.9} for w, a, b in WORDS]

SHAPES = {
    "deepgram": {"results": {"channels": [{"alternatives": [{"words": ROWS}]}]}},
    "whisper": {"text": "Hello", "segments": [{"start": 0, "end": 2, "words": ROWS}]},
    "whisper_two_segments": {"segments": [{"words": ROWS[:1]}, {"words": ROWS[1:]}]},
    "openai_api": {"text": "Hello", "words": ROWS},
    "whisperx": {"word_segments": ROWS},
    "short_keys": {"segments": [{"words": [{"w": w, "s": a, "e": b} for w, a, b in WORDS]}]},
    "speech_to_text_with_spacing": {
        "words": [
            {"text": "Hello", "start": 0.1, "end": 0.4, "type": "word"},
            {"text": " ", "start": 0.4, "end": 0.5, "type": "spacing"},
            {"text": "big", "start": 0.5, "end": 0.7, "type": "word"},
            {"text": "(laughs)", "start": 0.7, "end": 0.8, "type": "audio_event"},
            {"text": "world.", "start": 0.8, "end": 1.2, "type": "word"},
        ]
    },
    "list_of_rows": ROWS,
    "list_of_lists": [list(w) for w in WORDS],
}


@pytest.mark.parametrize("shape", SHAPES)
def test_json_shapes(shape):
    t = Transcript.from_data(SHAPES[shape])
    assert [(w.text, w.start, w.end) for w in t] == WORDS
    assert not any(w.estimated for w in t)


@pytest.mark.parametrize("wrapped", [True, False])
def test_character_times(wrapped):
    text = "Hi  you."
    data = {
        "characters": list(text),
        "character_start_times_seconds": [i / 10 for i in range(len(text))],
        "character_end_times_seconds": [(i + 1) / 10 for i in range(len(text))],
    }
    t = Transcript.from_data({"alignment": data} if wrapped else data)
    assert [(w.text, w.start, w.end) for w in t] == [("Hi", 0.0, 0.2), ("you.", 0.4, 0.8)]


def test_missing_times_are_fitted_in():
    rows = [
        {"word": "in", "start": 1.0, "end": 1.2},
        {"word": "2026"},
        {"word": "we"},
        {"word": "flew", "start": 1.8, "end": 2.0},
    ]
    t = Transcript.from_data({"segments": [{"start": 1, "end": 2, "words": rows}]})
    assert [w.estimated for w in t] == [False, True, True, False]
    assert t.at("2026") == pytest.approx(1.2)
    assert t.end("2026") == pytest.approx(1.6)  # four of six characters
    assert t.span("2026 we").estimated
    assert not t.span("flew").estimated


def test_missing_times_at_the_edges():
    rows = [{"word": "42"}, {"word": "is", "start": 0.5, "end": 0.8}, {"word": "7"}]
    t = Transcript.from_data({"segments": [{"start": 0.1, "end": 1.0, "words": rows}]})
    assert [(w.start, w.end) for w in t] == [(0.1, 0.5), (0.5, 0.8), (0.8, 1.0)]


def test_segments_without_words_are_spread():
    t = Transcript.from_data({"segments": [{"start": 2, "end": 4, "text": "ab cd"}]})
    assert [(w.start, w.end, w.estimated) for w in t] == [(2, 3, True), (3, 4, True)]


def test_faster_whisper_objects():
    words = [SimpleNamespace(word=f" {w}", start=a, end=b) for w, a, b in WORDS]
    segments = iter([SimpleNamespace(words=words), SimpleNamespace(words=None)])
    assert Transcript.from_segments(segments).at("big world") == 0.5


def test_milliseconds():
    rows = [{"text": "Hello", "start": 100, "end": 400}, {"text": "you", "start": 500, "end": 900}]
    with pytest.raises(ValueError, match="milliseconds"):
        Transcript.from_data({"words": rows})
    assert Transcript.from_data({"words": rows}, unit="ms").at("you") == pytest.approx(0.5)


@pytest.mark.parametrize("data", [{}, [], {"text": "hi"}, {"segments": []}, "hi", [{"word": "a"}]])
def test_unusable_data_is_refused(data):
    with pytest.raises(ValueError):
        Transcript.from_data(data)


SRT = """1
00:00:01,000 --> 00:00:03,000
<i>Hello</i> there

2
00:00:04,500 --> 00:00:05,000
Bye
"""
VTT = """WEBVTT

NOTE made by hand

intro
00:01.000 --> 00:03.000 align:start
Hello there

01:00:04.500 --> 01:00:05.000
Bye
"""


@pytest.mark.parametrize(("name", "text", "bye"), [("a.srt", SRT, 4.5), ("a.vtt", VTT, 3604.5)])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_subtitles(tmp_path, name, text, bye, newline):
    f = tmp_path / name
    f.write_bytes(("\ufeff" + text.replace("\n", newline)).encode())
    t = Transcript.load(f)
    assert [w.text for w in t] == ["Hello", "there", "Bye"]
    assert (t.at("hello"), t.at("there"), t.at("bye")) == (1.0, 2.0, bye)
    assert all(w.estimated for w in t)


def test_saving_and_loading(tmp_path):
    t = Transcript([Word("Grüße", 0.25, 1.5), Word("dort", 1.5, 2, True)])
    t.save(tmp_path / "t.json")
    assert Transcript.load(tmp_path / "t.json").words == t.words


def test_loading_names_the_file_in_errors(tmp_path):
    f = tmp_path / "broken.json"
    f.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match=r"broken\.json"):
        Transcript.load(f)
    f.write_text(json.dumps({"language": "en"}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"broken\.json: this JSON holds no"):
        Transcript.load(f)


def test_deepgram_documented_response_preserves_punctuation_and_first_alternative():
    data = {
        "results": {
            "channels": [
                {
                    "alternatives": [
                        {
                            "words": [
                                {
                                    "word": "yeah",
                                    "punctuated_word": "Yeah.",
                                    "start": 0.08,
                                    "end": 0.32,
                                },
                                {
                                    "word": "as",
                                    "punctuated_word": "As",
                                    "start": 0.32,
                                    "end": 0.79999995,
                                },
                            ]
                        },
                        {"words": [{"word": "ignored", "start": 1, "end": 2}]},
                    ]
                },
                {"alternatives": [{"words": [{"word": "also ignored", "start": 3, "end": 4}]}]},
            ]
        }
    }
    transcript = Transcript.from_data(data)
    assert [word.text for word in transcript] == ["Yeah.", "As"]
    assert transcript.at("yeah as") == pytest.approx(0.08)
    assert not any(word.estimated for word in transcript)


@pytest.mark.parametrize("channels", [[], [{"alternatives": []}]])
def test_empty_deepgram_response_has_a_clear_error(channels):
    with pytest.raises(ValueError, match="Deepgram"):
        Transcript.from_data({"results": {"channels": channels}})


@pytest.mark.parametrize(
    "channels",
    [
        ["invalid"],
        [{"alternatives": ["invalid"]}],
        [{"alternatives": [{"words": None}]}],
        [{"alternatives": [{"words": ["invalid"]}]}],
    ],
)
def test_malformed_deepgram_shapes_have_clear_errors(channels):
    with pytest.raises(ValueError, match="Deepgram"):
        Transcript.from_data({"results": {"channels": channels}})
