# Transcript formats

`Transcript.load(path)` works out the format by itself. `Transcript.from_data(data)` takes JSON that you
have already parsed.

| Source | What it looks for | Checked with |
|---|---|---|
| faster-whisper | the segments of `model.transcribe(..., word_timestamps=True)`, passed to `Transcript.from_segments(segments)` | real recordings, saved as JSON |
| openai-whisper, stable-ts | `segments` with `words` | the documented shape |
| AssemblyAI | words with acoustic_model, language_model, audio_url and status; milliseconds | three-word excerpt from the official transcript response |
| WhisperX | `segments` with `words`, or `word_segments` | the documented shape |
| OpenAI speech-to-text API | `words`, from `verbose_json` with word timestamps | the documented shape |
| ElevenLabs text to speech | `characters` with start and end times, also inside `alignment` | the documented shape |
| ElevenLabs speech to text | `words` with a `type`; spaces and sound events are skipped | the documented shape |
| SubRip and WebVTT | `.srt` and `.vtt` files | hand-written files |
| Your own | a list of `{"word", "start", "end"}` or of `[word, start, end]` | |

"The documented shape" means the tests use a sample written from the tool's documentation, not a file
from the tool itself. If your file is not read correctly, please
[open an issue](https://github.com/hadimalikz/spokencue/issues) with a few lines of it.

## Times that are guessed

- **Words without times.** WhisperX gives numbers such as "2026" no time. They are fitted between their
  neighbours, by length.
- **Subtitles, and segments without words.** Each line's time is shared between its words, by length.

These words have `estimated=True`, and so does any span that contains one. `spokencue find` marks them.

## Milliseconds

Recognized AssemblyAI responses use milliseconds automatically, based on provider-specific fields. Other formats still require an explicit unit.

Some services give times in milliseconds. spokencue refuses such a file instead of placing everything a
thousand times too late. Pass `unit="ms"`, or `--unit ms` to `spokencue convert`, which writes a file
that every other command reads.

## How phrases are matched

Case, punctuation, spaces and accents do not count, so "e-mail" finds "email" and "Café" finds "cafe".
A phrase has to start and end where words do: "other end" is not found inside "another end".

If the speech tool misspells a name, give an alias with the correct spelling first:

```python
voice = Transcript.load("voice.json", aliases={"Noorvik": "Norvick"})
voice.at("Noorvik")
```
