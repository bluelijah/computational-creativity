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

## Setup

You need [uv](https://docs.astral.sh/uv/) (`brew install uv`, or
`curl -LsSf https://astral.sh/uv/install.sh | sh`). uv installs Python 3.11 and every
dependency for you.

```bash
git clone https://github.com/bluelijah/computational-creativity.git
cd computational-creativity
uv sync
uv run pytest
```

Then add an LLM key for your preferred provider. Create a file named `.env` in the repo root. It is gitignored, so it never
gets committed.

```
GEMINI_API_KEY=key-here
MISTRAL_API_KEY=key-here
SPEECHMATICS_API_KEY=key-here
```

Get a free key at [Google AI Studio](https://aistudio.google.com/apikey). To use Claude
instead, set `ANTHROPIC_API_KEY` in your environment and pick "claude" in the app's sidebar.
For Mistral, set `MISTRAL_API_KEY` (environment or `.env`) and pick "mistral".
Only LLMs that keys are provided for are shown in the partner app.

## Running the rehearsal partner

```bash
uv run streamlit run app/partner_app.py
```

Open http://localhost:8501. The first load takes about 30 seconds while the sentence-embedding
model downloads and loads. Each passage then takes 10-20 seconds, because the LLM tags it and
writes a line.

1. In the sidebar, set your topic, the emotional arc to follow (one of the four corpus speeches),
   how many passages you plan, and the mode:
   - **partner**: proposes contributions
   - **mirror**: only shows the analysis (the control condition for the study)
2. Type a passage and click **Add passage**. Each sentence gets its emotion, intensity (0-3),
   rhetorical devices and "(applause line)" if it invites applause.
3. The partner shows one idea at a time. You can **Accept** it (editing the proposed line first
   if you like), ask for **Another idea**, or **Reject** it. It shifts toward the kinds of idea
   you accept.
4. Every action is logged to `sessions/<timestamp>.json`. That file is the study data.

The partner only needs the committed tables in `output/`. No audio or audio models are needed.

## Layout

```
app/partner_app.py        the rehearsal partner's web interface (Streamlit)
docs/design.md            the co-creative system: idea, turn structure, evaluation, open decisions
docs/structures.md        findings from the four speeches (the partner's knowledge)
paper/                    ICCC LaTeX paper (main.tex, references.bib, iccc.sty/.bst)
data/speeches/<id>/       meta.json, sentence tags (annotations.json), LLM call logs
                          (recordings are gitignored: size + copyright)
prompts/                  LLM annotation prompts
output/<id>/              per-speech tables (sentences, delivery, gestures, structure)
output/compare/           all four speeches stacked, plus cross-speech structure
src/speechart/            the analysis library and the partner
  partner.py              the partner: reads a passage, proposes ranked contributions
                          (echo, device, emotion, delivery, practice); session state and logging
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
sessions/                 one JSON log per rehearsal session (gitignored: participant data)
```

## Analysis pipeline (corpus)

You only need this to add speeches to the corpus. On the first run, the audio steps download
about 2.5 GB of models (Whisper, the alignment model, PANNs).

```bash
uv run python scripts/import_audio.py <speech_id> path/to/video.mp4   # once: video -> audio.wav
uv run python scripts/run_pipeline.py <speech_id>                     # delivery, transcribe, reactions, tag, timeline, draw
uv run python scripts/compare.py <id> <id> ...                         # cross-speech tables and charts
uv run python scripts/find_structure.py <id> <id> ...                  # hidden structures (docs/structures.md)
```

Generated images are not committed. Run `draw.py` / `compare.py` to make them.
