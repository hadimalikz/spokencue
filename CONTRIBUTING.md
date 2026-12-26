# Contributing

Bug reports, questions and pull requests are welcome. For anything bigger than a fix, please open an
issue first, so that we can agree on it before you spend time.

## Set up

```sh
git clone https://github.com/hadimalikz/spokencue
cd spokencue
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Before you open a pull request, run what CI runs:

```sh
ruff format . && ruff check . && mypy && pytest
```

The tests take a few seconds. A few of them compare with ffmpeg and are skipped if you do not have it.

## Good first changes

**Read one more transcript format.** All readers are in the lower half of
[src/spokencue/transcript.py](src/spokencue/transcript.py):

1. Get a short real file from the tool, and cut it down to a few words.
2. Teach `_from_data` to recognise its shape.
3. Add it to `SHAPES` in [tests/test_transcript.py](tests/test_transcript.py) and to the table in
   [docs/formats.md](docs/formats.md).

**Write one more marker format.** `markers()` in [src/spokencue/plan.py](src/spokencue/plan.py) turns cues
into text. Please say in the pull request which program and version you opened the result in.

## What to keep in mind

- The core (`transcript`, `timing`, `plan`) has no dependencies. Only `audio` and `mix` may use numpy.
- Every fix comes with a test that fails without it.
- Error messages say what is wrong and what to do about it, in plain words.
- Do not add recordings, music or sound effects unless their license allows it. Tests make their own.
- AI tools are fine. You are responsible for what you send: understand it, run it, and say what you
  checked.

By contributing you agree that your work is released under the [MIT license](LICENSE), and to follow the
[code of conduct](CODE_OF_CONDUCT.md).
