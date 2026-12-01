# Design: a co-creative speech rehearsal partner

Working draft, 30 Nov 2026. This is the starting point for the group. Nothing
here is final.

## Idea in one line

You write and rehearse a short speech one passage at a time. After each
passage, a partner that has "studied" famous speeches answers with one
contribution: a line, a delivery choice, or an echo from another speaker. You
accept, change, or reject it, and the speech and its portrait grow between the two of you.

## Where this comes from

The earlier project (bluelijah/AI-Art, commit 4240cac) analyzed four speeches
(Thunberg UN 2019, Thunberg COP24 2018, Malala UN 2013, King 1963). It
measured *how* each was spoken, *what* was said, and *how the room
responded*, all on one timeline. Its findings (see `structures.md`) become
the partner's knowledge:

| Finding from the analysis | What the partner does with it |
|---|---|
| Rhetorical devices per sentence (Atkinson's claptrap: contrast, list of three, anaphora, punchline...) | knows which devices you've used and which you haven't; offers one you haven't |
| Emotion + intensity per sentence (anger, grief, defiance, resolve, hope...) | reads the emotion of each passage and tracks your emotional arc |
| Emotional arcs (King's steady crescendo, Thunberg 2019's "valley of numbers" then peak, Malala's quiet start and plateau) | you pick a target arc; the partner shows where you are on it and what the next passage could do |
| Voice backing the words (Thunberg 2019: more intense = louder; Thunberg 2018: intense = flatter, lower) | when wording and delivery disagree, it offers both styles as a choice, not a correction |
| Six breath-group gestures (flat, fall, rise, arch-crash, arch-fall, cascade) and each speaker's mix | names the gestures you used and suggests where another would land |
| Meaning echoes between speakers (Malala's "my dreams are the same" ↔ King's "I have a dream today") | finds the corpus line closest to yours and shows how its speaker delivered it |
| Applause predictions vs. real applause | marks "completion points" that invite a reaction, and is open about how often that prediction was wrong (18-25% hit rate) |

## Regular speech practices (second knowledge source)

General public-speaking guidance, kept as an editable rule list. Each rule
needs a real source before it goes in the paper.

- Pause before and after the line you want remembered.
- End statements on a falling pitch; rising endings sound like questions.
- Vary pace; slow down for numbers and key claims.
- Use groups of three; use contrast pairs ("not X, but Y").
- Short sentences for emphasis after long ones.
- Cut filler words (um, uh, like, you know).
- Bookend: return to the opening image or phrase at the close.
- Concrete story or testimony before abstraction or statistics.

Most of these can be checked from the signals we already extract (pauses,
end pitch, words per second, fillers in the transcript, devices).

## The turn

1. **Human turn.** Write a passage, or speak it into the mic.
2. **Partner listens.** It transcribes (`transcribe.py`), measures delivery
   (`delivery.py`), tags devices, emotion and intensity (`tagging.py`), and
   classifies breath-group gestures (`structure.py`).
3. **Partner contributes one thing**, taking turns like the Drawing
   Apprentice instead of piling on advice:
   - *Echo*: "This is close to Malala's '...'; she let it fall and paused 1.2 s."
   - *Device offer*: a next line or rewrite using a device you haven't used.
   - *Emotion move*: "Your arc is flat at intensity 1. King rises here; want to?"
   - *Delivery choice*: two ways to speak the line (Thunberg 2019 vs 2018 style).
   - *Practice nudge*: one rule from the list above, tied to a moment.
4. **Human responds**: accept, edit, or reject (logged). The partner shifts
   toward the kinds of contribution you accept.
5. **Shared artifact**: the script with delivery marks, plus a live
   *Hidden Wiring* portrait that adds a ring per passage.

## Evaluation sketch

- Conditions: **partner** (it contributes) vs. **mirror** (it only shows the
  analysis, no suggestions). Within-subjects, order counterbalanced.
- Participants: 6-10 classmates, each makes a ~1-minute speech per condition.
- Measures: Creativity Support Index, accept/edit/reject counts per
  contribution type, time engaged, and a short structured interview.
- Optional: an outside rater blind-rates the final speeches.

## Open decisions for the group

- Text first, or voice from day one? (Voice is the interesting part, but
  WhisperX is slow on CPU. Wizard of Oz could cover live delivery feedback.)
- Interface: Streamlit or Gradio for a fast web UI?
- Paper type: technical (needs the user study) or system description.
- Which LLM generates the partner's lines (Gemini key exists; Claude is supported).
- Grow the corpus? Transcripts alone are enough for the devices, emotion and echoes features.
