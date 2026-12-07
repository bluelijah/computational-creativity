# Design: a co-creative speech rehearsal partner

Working draft, started 30 Nov 2026, updated 7 Dec 2026 to match the running prototype
(`app/partner_app.py`). "Open decisions" at the end says what is settled and what isn't.

## Idea in one line

You write and rehearse a short speech one passage at a time. After each
passage, a partner that has "studied" famous speeches answers with one
contribution: a line, a delivery choice, or an echo from another speaker. You
accept, change, or reject it. Next to the partner, a coach compares each passage
with the same part of the famous speech you chose and says concretely what is missing.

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

### Corpus now

The app uses seven speeches: the four above plus Trump (inauguration 2017), Meloni
(CPAC 2022) and Wilders (CPAC 2024), imported from a-ma-dor/ai-and-art and re-tagged
with Gemini (five runs per speech, majority vote). King is still tagged with Mistral
and its text starts with the introducer's line; Farage 2016 is not tagged yet. The
structure findings in `structures.md` still cover only the first four.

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

1. **Human turn.** Write a passage, or speak it into the mic (typing first, then
   speaking the same text, gives both content and delivery feedback).
2. **Partner listens.** It transcribes (`transcribe.py`), measures delivery
   (`delivery.py`), tags devices, emotion and intensity (`tagging.py`), and
   classifies breath-group gestures (`structure.py`).
3. **Partner contributes one thing**, taking turns like the Drawing
   Apprentice instead of piling on advice:
   - *Echo*: "This is close to Malala's '...'; she let it fall and paused 1.2 s."
   - *Device offer*: a next line or rewrite using a device you haven't used.
   - *Emotion move*: "Your arc is flat at intensity 1. King rises here; want to?"
   - *Delivery choice*: two ways to speak the line (Thunberg 2019 vs 2018 style).
   - *Practice nudge*: one rule from the list above, tied to a moment (shown as
     a "Craft notes" card listing every rule the passage breaks).
   - *Rewrite*: the passage rewritten in the chosen speaker's manner, with notes.

   Device and rewrite contributions come with up to three LLM-written lines to
   pick from and edit before accepting.
4. **Human responds**: accept, edit, or reject (logged). The partner shifts
   toward the kinds of contribution you accept.
5. **Coach answers too** (both modes): a score out of 100 and a side-by-side
   comparison with the matching fifth of the chosen speech (see
   `historical-coach.md`). Each row names one aspect (emotional charge, devices,
   sentence length, addressee, applause lines; pace, pauses and sentence endings
   if spoken), gives your value and theirs, and says what to add, with an
   example line from the speech. Short or empty passages are scaled down hard
   (a mic check scores about 1/100).
6. **Shared artifact**: the script with tags, shown next to the chosen speech.
   The *Hidden Wiring* portrait from the original plan is not built yet.

## Interface (as built)

Streamlit, one page, red (#E81B23) for you and blue (#083A90) for the reference
speech, everything else neutral.

- **Left bar**: Setup (topic, speech to learn from, planned passages 3-20, mode,
  LLM). It folds up after the first passage, and the input box (tabs: *Type your
  speech*, *Speak your speech*) moves under **Your speech** in the left bar so the
  results have the page.
- **Main page**, top to bottom: your speech and the chosen speech side by side
  (one row per passage, each sentence with chips and an explanation); the
  suggestions (partner card next to coach comparison); the analyzed data,
  collapsed by default (scores, arc chart, progress, dimension table).

## Evaluation sketch

- Conditions: **partner** (it contributes) vs. **mirror** (it only shows the
  analysis, no suggestions). Within-subjects, order counterbalanced.
- Participants: 6-10 classmates, each makes a ~1-minute speech per condition.
- Measures: Creativity Support Index, accept/edit/reject counts per
  contribution type, time engaged, and a short structured interview.
- Optional: an outside rater blind-rates the final speeches.

## Open decisions for the group

Settled by the prototype:

- **Text and voice**: both. Typing is the main path; voice goes through
  Speechmatics realtime when a key is set, otherwise WhisperX locally.
- **Interface**: Streamlit.
- **LLM**: Gemini by default; Mistral and Claude also work, and the app offers
  whichever has a key.
- **Corpus**: grown to seven speeches (see above).

Still open:

- Paper type: technical (needs the user study) or system description.
- The study itself: participants, task, questionnaire, and the script that
  turns `sessions/*.json` into results.
- Re-tag King with Gemini (and drop the introducer's line) so all speeches are
  tagged the same way; tag Farage 2016.
- Whether to build the live portrait, or drop it from the paper.
