# COCONUT: a co-creative speech rehearsal partner

Group research project for Computational Creativity (Leiden, 2026). The goal is a co-creative
system and a 4-page ICCC paper.

The system helps you write and rehearse a short speech one passage at a time. After each
passage, a partner answers with one contribution. That might be a line using a
rhetorical device you haven't tried, an emotional move along an arc, a delivery choice,
or an echo of how a famous speaker handled a similar line. Its knowledge comes from
analyzing four speeches (Thunberg 2019 and 2018, Malala 2013, King 1963) and from
general public-speaking practice.

**Design:** [`docs/design.md`](docs/design.md) · **What the analysis found:**
[`docs/structures.md`](docs/structures.md)

Based on [bluelijah/AI-Art](https://github.com/bluelijah/AI-Art) at commit `4240cac` (the
"Hidden Structures in Speech" pipeline). This repo starts with a fresh history. The Wikipedia/GDELT
aftermath, the Ripples artwork and the gallery builder were left out.

## Layout

```
docs/design.md            the co-creative system: idea, turn structure, evaluation, open decisions
docs/structures.md        findings from the four speeches (the partner's knowledge)
paper/                    ICCC LaTeX paper (main.tex, references.bib, iccc.sty/.bst)
data/speeches/<id>/       meta.json, sentence tags (annotations.json), LLM call logs
                          (recordings are gitignored: size + copyright)
prompts/                  LLM annotation prompts
output/<id>/              per-speech tables (sentences, delivery, gestures, structure)
output/compare/           all four speeches stacked, plus cross-speech structure
src/speechart/            the analysis library
  delivery.py             audio -> loudness, pitch, pauses (10 ms grid)
  transcribe.py           audio -> word-level transcript (WhisperX)
  reactions.py            audio -> applause / laughter / cheering (PANNs)
  tagging.py              sentences -> rhetorical devices, emotion, intensity (Gemini / Claude)
  timeline.py             shared timeline: frame grid, word table, lead/lag
  process.py              per-item process tables (sentence endings, run-up curves)
  structure.py            sections, arcs, breath groups, gestures, meaning echoes
  compare.py              cross-speech tables and charts
  art/                    wiring portraits, speech bodies, breath scroll, fingerprint, landscape
scripts/                  one runnable script per pipeline step
tests/                    synthetic checks (no models, no network)
```

The co-creative partner itself (`src/` package + UI) is not built yet. See
`docs/design.md`.

## Setup

```bash
uv sync
uv run pytest
```

LLM tagging needs `GEMINI_API_KEY` or `ANTHROPIC_API_KEY` in the environment or in a
gitignored `.env`. First runs of the audio steps download about 2.5 GB of models
(Whisper, the alignment model, PANNs, and a sentence-embedding model).

## Analysis pipeline (corpus)

```bash
uv run python scripts/import_audio.py <speech_id> path/to/video.mp4   # once: video -> audio.wav
uv run python scripts/run_pipeline.py <speech_id>                     # delivery, transcribe, reactions, tag, timeline, draw
uv run python scripts/compare.py <id> <id> ...                         # cross-speech tables and charts
uv run python scripts/find_structure.py <id> <id> ...                  # hidden structures (docs/structures.md)
```

Generated images are not committed. Run `draw.py` / `compare.py` to make them.
