# COCONUT: a co-creative speech rehearsal partner

Group research project for Computational Creativity (Leiden, 2026). The goal is a co-creative
system and a 4-page ICCC paper.

The system helps you write and rehearse a short speech one passage at a time, next to a
famous speech you choose. After each passage, two things answer:

- **The partner** offers one contribution at a time. That might be a line using a
  rhetorical device you haven't tried, a move along the chosen speech's emotional arc, a
  delivery choice, a craft note, or an echo of how a famous speaker handled a similar line.
- **The coach** compares your passage with the same part of the chosen speech, point by
  point (emotional charge, devices, sentence length, who you address, applause lines, and
  pace and pauses if you spoke it), and says concretely what to add.

Its knowledge comes from analyzing seven speeches and from general public-speaking practice:

| Speech | Sentences | Tagged with |
|---|---|---|
| Thunberg, UN Climate Action Summit 2019 | 39 | Gemini |
| Thunberg, COP24 2018 | 34 | Gemini |
| Malala Yousafzai, UN 2013 | 125 | Gemini |
| King, "I Have a Dream" 1963 | 100 | Mistral |
| Trump, inauguration 2017 | 122 | Gemini |
| Meloni, CPAC 2022 | 88 | Gemini |
| Wilders, CPAC 2024 | 116 | Gemini |

Farage 2016 is in `data/speeches/` but not tagged yet, so it isn't offered in the app.

**Design:** [`docs/design.md`](docs/design.md) · **Coach:** [`docs/historical-coach.md`](docs/historical-coach.md)
· **What the analysis found:** [`docs/structures.md`](docs/structures.md)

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

On macOS, voice input needs PortAudio first: `brew install portaudio` (before `uv sync`).

Then add an LLM key for your preferred provider. Create a file named `.env` in the repo root. It is gitignored, so it never
gets committed.

```
GEMINI_API_KEY=key-here
MISTRAL_API_KEY=key-here
SPEECHMATICS_API_KEY=key-here
```

Get a free key at [Google AI Studio](https://aistudio.google.com/apikey).
`SPEECHMATICS_API_KEY` is optional: with it, spoken passages are transcribed by Speechmatics
in real time; without it, the app falls back to WhisperX on your machine (slower, and it
downloads a model the first time). To use Claude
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

1. **Setup** (left bar): your topic, the speech to learn from, how many passages you plan
   (3-20), the LLM, and the mode:
   - **partner**: proposes contributions
   - **mirror**: only shows the analysis (the control condition for the study)
2. **Write your first passage** in the box at the bottom. It has two tabs: **Type your
   speech** and **Speak your speech**. Typing first and speaking it afterwards works best:
   the typed text gets the content feedback, the recording adds delivery feedback (pace,
   pauses, sentence endings). Click **Add passage**.
3. After the first passage, Setup folds up and the input box moves to the left bar under
   **Your speech**, so the page is free for the results:
   - **Your speech / the chosen speech**, side by side, one row per passage. Each of your
     sentences gets chips for emotion, intensity (0-3), devices and "(applause line)";
     "What the analysis found" explains them.
   - **Suggestions**: the partner's card (**Accept**, possibly editing the line first;
     **Another idea**; **Reject**) next to the coach's comparison and score.
   - **Analyzed data** (collapsed): scores, the emotional arc against the chosen speech,
     progress over passages, and the full dimension table.
4. The partner shifts toward the kinds of idea you accept. Every action is logged to
   `sessions/<timestamp>.json`. That file is the study data.

The app only needs the committed tables in `output/`. Recorded corpus audio is not needed.

## Layout

```
app/partner_app.py        the rehearsal partner's web interface (Streamlit)
docs/design.md            the co-creative system: idea, turn structure, evaluation, open decisions
docs/historical-coach.md  the coach: scores, weights, comparison with the reference speech
docs/structures.md        findings from the first four speeches (the partner's knowledge)
paper/                    ICCC LaTeX paper (main.tex, references.bib, iccc.sty/.bst)
data/speeches/<id>/       meta.json, sentence tags (annotations.json), LLM call logs
                          (recordings are gitignored: size + copyright)
prompts/                  LLM annotation prompts
output/<id>/              per-speech tables (sentences, delivery, gestures, structure)
output/compare/           all speeches stacked, plus cross-speech structure
src/speechart/            the analysis library and the partner
  partner.py              the partner: reads a passage, proposes ranked contributions
                          (echo, device, emotion, delivery, practice, rewrite); session state and logging
  coach.py                the coach: scores a passage and compares it with the same part of
                          the chosen speech
  delivery.py             audio -> loudness, pitch, pauses (10 ms grid)
  transcribe.py           audio -> word-level transcript (Speechmatics realtime, or WhisperX)
  reactions.py            audio -> applause / laughter / cheering (PANNs)
  tagging.py              sentences -> rhetorical devices, emotion, intensity (Gemini / Mistral / Claude)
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
uv run python scripts/build_coach_profiles.py                          # reference profiles for the coach
```

Generated images are not committed. Run `draw.py` / `compare.py` to make them.
