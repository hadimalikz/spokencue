# Changelog

This project follows [semantic versioning](https://semver.org). Before 1.0, a new minor version may change
names; this file will say so.

## Unreleased

- Read Deepgram transcripts ([#7](https://github.com/hadimalikz/spokencue/pull/7), by kasapdev).
- When a phrase is not found, the error names up to three close ones instead of one
  ([#6](https://github.com/hadimalikz/spokencue/pull/6), by gravion-ux).

## 0.1.0

First release.

- `Transcript`: read word times from speech tools and subtitles, and find phrases in them.
- `Plan`: pin moments to phrases, work them out for any recording, and compare two recordings.
- `progress`, `visible`, `Track`, `ease` and `wiggle`: motion as a function of time.
- `spokencue.mix`: put sound effects on their words, under a voice and over music, at a set loudness.
- The `spokencue` command: `find`, `check`, `moved`, `markers`, `mix` and `convert`.
