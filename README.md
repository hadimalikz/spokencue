# spokencue

Time animation, sound effects and edits to **spoken words** instead of timestamps.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/takes-dark.svg">
  <img src="docs/takes-light.svg" alt="The same three cues land on their words in two recordings of a sentence. In the second take they come 1.24, 1.44 and 1.46 seconds later.">
</picture>

You place a sound at 2.86 s because that is where the narrator says "satellite". Then the voice is
recorded again, and every number in your project is wrong. With spokencue you write the word, not the
number. A new recording only needs a new transcript.

- **Phrases, not timestamps.** Finds a phrase however the speech tool cut it into words, in any script.
- **Sounds that hit on the word.** The mixer lines up the loudest moment of each effect, not its start.
- **See what a new take changes.** One command lists every cue that moved and every line that is gone.
- **Works with any renderer.** You get seconds and frame numbers, as Python values, JSON or CSV.

The core is plain Python with no dependencies. Mixing sound also needs numpy.

## Install

Python 3.11 or newer:

```sh
pip install "spokencue[audio] @ git+https://github.com/hadimalikz/spokencue"
```

Leave out `[audio]` if you only need the times.

## Look up words

Give it a transcript with word times, for example from Whisper ([all formats](docs/formats.md)):

```python
from spokencue import Transcript

voice = Transcript.load("take1.json")

voice.at("no signal")  # 0.96
voice.end("no signal")  # 1.72
voice.at("satellite")  # 2.86
```

Say which one you mean when a phrase comes back: `after="reach"`, `after=12.5` or `nth=2`. If a phrase
is not there, the error tells you the closest one that is.

## Animate

Motion is a function of time, so frames can be drawn in any order, by several processes:

```python
from spokencue import progress, visible

start = voice.at("satellite")


def satellite(t):
    """Place and opacity at second t."""
    x = 1200 - 400 * progress(t, start, 0.6, "back")
    return x, visible(t, start, start + 2)
```

[examples/draw_frames.py](examples/draw_frames.py) draws a whole clip this way.

## Plan, and re-record

A plan pins moments to phrases. It has no times in it:

```toml
# plan.toml
transcript = "take1.json"
voice = "take1.wav"
sounds = "sounds"

[[cue]]
at = "no signal"
name = "bars drop"
sound = "pop"

[[cue]]
at = "reach"
name = "beam"
sound = "whoosh"
gain = -4
```

When there is a new recording, ask what it changes:

```console
$ spokencue moved plan.toml take1.json take2.json
     0.960s ->      2.200s    +1.240s  bars drop
     2.360s ->      3.800s    +1.440s  beam
     2.860s ->      4.320s    +1.460s  satellite
```

`spokencue check plan.toml` fails if a phrase or a sound file is missing, which makes it a useful test
to run before a long render. All settings are in [docs/plans.md](docs/plans.md).

## Mix

```console
$ spokencue mix plan.toml -o mix.wav
mix.wav: 4.3s, 3 sounds, -14.0 LUFS, -3.5 dBTP
```

This puts every effect on its word, dips the music under the voice, and brings the result to -14 LUFS
with true peaks under -1 dBTP. The same from Python:

```python
from spokencue import Plan
from spokencue.mix import mix

plan = Plan()
plan.hit("no signal", sound="pop")
plan.hit("satellite", sound="ding", offset=-0.05)

done = mix(plan.resolve(voice), "sounds", voice="take1.wav")
done.write("mix.wav")
```

## Hand the times to another program

```console
$ spokencue markers plan.toml --fps 30 --format csv
name,time,frame,end,end_frame,phrase,sound
bars drop,0.96,29,,,no signal,pop
beam,2.36,71,,,reach,whoosh
satellite,2.86,86,,,satellite,ding
```

Formats are `json`, `csv` and `audacity` (a label track). JSON is easy to read from a Remotion or
After Effects script.

## Try it

```sh
git clone https://github.com/hadimalikz/spokencue
cd spokencue
pip install -e ".[audio]"
python examples/two_takes/make_audio.py
spokencue mix examples/two_takes/plan.toml -o mix.wav
```

## Good to know

- Cues are as exact as your transcript. If a word time is off, its cue is off by the same amount;
  `offset` nudges it. Subtitles only time whole lines, so word times from them are estimates.
- spokencue does not transcribe. Run the speech tool you like first.
- This is a first release. Names may still change before 1.0; the [changelog](CHANGELOG.md) will say so.

## Where it comes from

The timing code grew inside the engine I use for my own narrated videos, and I built this library with
[Claude Code](https://claude.com/claude-code). Before the first release I checked it against that engine:
all 711 phrase lookups in the scene code of seven video projects give the same result, and all 159 sound
effects of one of them land where the engine put them. Its loudness meter agrees with ffmpeg's `ebur128`
to within 0.05 LU on 22 voice tracks.

## Related

- [stable-ts](https://github.com/jianfch/stable-ts) makes Whisper's word times steadier, and can search
  its own results. Its JSON works here.
- [manim-voiceover](https://github.com/ManimCommunity/manim-voiceover) syncs animations to a voice inside
  Manim scenes. If you only use Manim, start there.

## Contributing

Reading one more speech tool's format is a small, self-contained change, and a good first one. See
[CONTRIBUTING.md](CONTRIBUTING.md).

[MIT license](LICENSE)
