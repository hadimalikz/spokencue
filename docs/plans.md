# Plan files

A plan is a TOML or JSON file. File names in it are relative to the plan. A misspelled setting is an
error, with the nearest real one in the message.

## Top level

| Setting | Default | Meaning |
|---|---|---|
| `transcript` | | the transcript that phrases are looked up in |
| `voice` | | the recording, for `mix` |
| `sounds` | | the folder of sound effects |
| `fps` | `30` | frame rate for `markers` |
| `loudness` | `-14` | loudness of the mix, in LUFS |
| `effects_gain` | `-4` | gain of all effects together, in dB |
| `[aliases]` | | `"Correct spelling" = "what the transcript says"` |

## `[[cue]]`: a moment

| Setting | Default | Meaning |
|---|---|---|
| `at` | required | a phrase, or a time in seconds |
| `edge` | `"start"` | `"end"` uses the end of the phrase |
| `after` | `0` | look only after this time, or after the end of this phrase |
| `nth` | `1` | which one, if it is said several times |
| `offset` | `0` | move by this many seconds; negative is earlier |
| `name` | the phrase | a name for your renderer |
| `sound` | | the name of a sound |
| `gain` | `0` | in dB |
| `pick` | takes turns | which file to use, counted from 0, if the sound has several |
| `rate` | `1` | speed of the sound; 2 is twice as fast and an octave higher |
| `align` | `"peak"` | `"start"` puts the start of the sound on the moment, not its loudest point |
| `until` | | makes it last until this phrase starts, or until this time; the sound loops |
| `fade` | `1` | with `until`: fade in and out, in seconds |

```toml
[[cue]]
at = "long night"
until = "and then"
sound = "wind"
gain = -16
```

## `[[music]]`

| Setting | Default | Meaning |
|---|---|---|
| `file` | required | the music file |
| `at`, `until` | whole mix | phrases, or times in seconds |
| `gain` | `0` | in dB, from a level of -20 dBFS |
| `skip` | `0` | start this many seconds into the file |

## The sound folder

A sound is named after its file, without a number at the end. `pop.wav`, `pop_2.wav` and every file in a
subfolder `pop/` are all "pop", and they take turns. WAV files are read directly. Other formats need
[ffmpeg](https://ffmpeg.org).

## How the mix is made

1. Each effect is levelled to -6 dBFS, then gets its gain. The middle of its loudest 10 milliseconds goes
   on the moment. Hits longer than 3.5 seconds are faded out.
2. Music is levelled to -20 dBFS, then gets its gain. It dips by 7 dB while the voice speaks.
3. The voice is left as it is.
4. The sum is brought to `loudness`, with true peaks under -1 dBTP. Peaks are turned down by 9 dB at most.
   If a few loud hits in near silence would need more, the mix stays quieter than `loudness` instead.
