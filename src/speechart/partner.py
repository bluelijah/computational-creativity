"""The co-creative rehearsal partner (text-first prototype).

One turn: the human adds a passage -> the partner reads it (devices, emotion,
intensity via the same LLM tagger used on the corpus) -> the partner proposes
candidate contributions, ranked by what this user has accepted so far -> the
human accepts, edits or rejects one. Everything is logged per session.

Contribution types:
  echo      the closest corpus sentence and how its speaker delivered it
  device    a next line using a rhetorical device not yet in the draft (LLM)
  emotion   where the draft sits on a chosen emotional arc, and the next move
  delivery  how to end a line built for a reaction, from corpus measurements
  practice  a general public-speaking rule, triggered by the draft's text
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "output" / "compare" / "sentences_all.csv"
SESSIONS = ROOT / "sessions"

DEVICE_LABEL = {
    "CONTRAST": "a contrast (not X, but Y)", "LIST_OF_THREE": "a list of three",
    "ANAPHORA": "anaphora (repeat an opening phrase)", "RHETORICAL_QUESTION": "a rhetorical question",
    "DIRECT_ADDRESS": "direct address (\"you\")", "STATISTIC": "a statistic",
    "PERSONAL_TESTIMONY": "personal testimony", "ACCUSATION": "an accusation",
    "PUZZLE_SOLUTION": "a puzzle and its solution", "WARNING": "a warning",
    "PUNCHLINE": "a punchline",
}
FILLERS = re.compile(r"\b(um+|uh+|you know|kind of|sort of|basically|literally)\b", re.I)


# ---------------------------------------------------------------- corpus

def load_corpus() -> pd.DataFrame:
    c = pd.read_csv(CORPUS)
    c["devices"] = c["devices"].fillna("NONE")
    c["reaction_after"] = c["reaction_after"].fillna("")
    c["pos"] = c.groupby("speech_id").cumcount() / c.groupby("speech_id").seg_id.transform("count")
    return c


def _bins(c: pd.DataFrame, bins: int) -> pd.Series:
    return np.minimum((c.pos * bins).astype(int), bins - 1)


def corpus_arcs(c: pd.DataFrame, bins: int = 5) -> dict[str, list[float]]:
    """Mean AI-rated intensity per fifth of each speech (the arcs in docs/structures.md)."""
    t = c.assign(b=_bins(c, bins)).groupby(["speech", "b"]).intensity.mean().unstack()
    return {s: [round(float(v), 2) for v in row] for s, row in t.iterrows()}


# Per-sentence delivery metrics of the corpus that a recorded passage can be
# compared against (same definitions as process.ending_stats).
ARC_METRICS = ["intensity", "pace_wps_last5s", "pause_after_s", "pitch_fall_st", "peak_loudness_rel_db"]


def arc_profiles(c: pd.DataFrame, bins: int = 5) -> dict[str, dict[str, list[float]]]:
    """Mean of each ARC_METRIC per fifth of each speech: the reference arc for every metric."""
    t = c.assign(b=_bins(c, bins)).groupby(["speech", "b"])[ARC_METRICS].mean().unstack()
    return {s: {m: [round(float(v), 2) for v in row[m]] for m in ARC_METRICS} for s, row in t.iterrows()}


def applause_endings(c: pd.DataFrame) -> dict:
    """How sentences followed by applause ended, vs. all other sentences."""
    hit = c.reaction_after.str.contains("applause")
    f = lambda d: {"pitch_fall_st": float(d.pitch_fall_st.median()), "pause_s": float(d.pause_after_s.median()),
                   "n": int(len(d))}
    return {"applause": f(c[hit]), "other": f(c[~hit])}


class Embedder:
    def __init__(self):
        from sentence_transformers import SentenceTransformer

        from speechart.art.fingerprint import EMBED_MODEL
        self.model = SentenceTransformer(EMBED_MODEL, device="cpu")

    def __call__(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True)


# ---------------------------------------------------------------- reading a passage

def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def read_passage(sentences: list[str], draft_so_far: str, provider: str = "gemini") -> pd.DataFrame:
    """Tag the new sentences with the corpus tagger; the earlier draft is context only."""
    from speechart import tagging

    segs = pd.DataFrame({"seg_id": range(len(sentences)), "text": sentences})
    context = ("A speech a user is drafting and rehearsing with a co-creative partner. "
               f"Earlier passages (context only, do not annotate): {draft_so_far[-1500:] or '(none yet)'}")
    tag = {"gemini": tagging.tag_with_gemini, "claude": tagging.tag_with_claude,
           "mistral": tagging.tag_with_mistral}[provider]
    return tagging.to_table(tag(segs, context)).assign(text=sentences)


def generate(prompt: str, provider: str = "gemini") -> str:
    """One short free-text generation (used for device offers)."""
    if provider == "gemini":
        import os

        import certifi
        from google import genai
        from google.genai import types

        from speechart.tagging import GEMINI_MODEL, _gemini_key
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        client = genai.Client(api_key=_gemini_key(), http_options=types.HttpOptions(api_version="v1beta"))
        r = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        return r.text.strip().strip('"')
    if provider == "mistral":
        from mistralai.client import Mistral

        from speechart.tagging import MISTRAL_MODEL, _mistral_key
        r = Mistral(api_key=_mistral_key()).chat.complete(
            model=MISTRAL_MODEL, max_tokens=300,
            messages=[{"role": "user", "content": prompt}])
        content = r.choices[0].message.content
        if isinstance(content, list):
            content = "".join(c.text for c in content if hasattr(c, "text"))
        return (content or "").strip().strip('"')
    import anthropic

    from speechart.tagging import MODEL
    r = anthropic.Anthropic().messages.create(model=MODEL, max_tokens=300,
                                              messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in r.content if b.type == "text").strip().strip('"')


# ---------------------------------------------------------------- session state

@dataclass
class Contribution:
    kind: str
    headline: str
    body: str
    line: str = ""        # text the human can accept into the draft (device offers, rewrites, marks)
    score: float = 0.0
    options: list = field(default_factory=list)   # alternative lines the human can pick from


@dataclass
class Session:
    topic: str = ""
    target_arc: str = "King 1963"
    planned_passages: int = 5
    mode: str = "partner"                       # "partner" or "mirror" (evaluation conditions)
    passages: list[dict] = field(default_factory=list)   # {"text", "tags": [rows], "marks": [str]}
    log: list[dict] = field(default_factory=list)
    accepted: dict = field(default_factory=dict)          # kind -> [accepted, shown]

    @property
    def draft(self) -> str:
        return " ".join(p["text"] for p in self.passages)

    def tags(self) -> pd.DataFrame:
        rows = [r for p in self.passages for r in p["tags"]]
        return pd.DataFrame(rows)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1, default=str))


def acceptance(session: Session, kind: str) -> float:
    a, n = session.accepted.get(kind, [0, 0])
    return (a + 1) / (n + 2)   # Laplace: starts at 0.5 for every kind


# ---------------------------------------------------------------- contributions

DEVICE_WHY = {
    "CONTRAST": "Two halves set against each other give the audience a clear 'before the comma / after the comma' "
                "structure, and the second half lands as the point.",
    "LIST_OF_THREE": "Three parallel items feel complete; the audience hears the rhythm and knows when to react.",
    "ANAPHORA": "Repeating an opening phrase builds momentum and turns a passage into a refrain people remember.",
    "RHETORICAL_QUESTION": "A question pulls the listener in: they answer it in their head, and the answer is yours.",
    "DIRECT_ADDRESS": "Speaking to 'you' makes the room responsible; it turns a description into a demand.",
    "STATISTIC": "One concrete number makes a claim checkable and serious; more than one blurs.",
    "PERSONAL_TESTIMONY": "Your own experience is the one thing nobody can argue with; it earns the right to the rest.",
    "ACCUSATION": "Naming who is to blame gives the anger a target and the audience a side to take.",
    "PUZZLE_SOLUTION": "Set up a question or puzzle, hold it, then resolve it: the payoff gives the room a cue.",
    "WARNING": "Spelling out consequences raises the stakes of everything said before.",
    "PUNCHLINE": "A short, quotable closing line is what gets repeated afterwards; build to it and stop.",
}


def _delivery_phrase(m: pd.Series) -> str:
    parts = []
    if pd.notna(m.get("pitch_fall_st")):
        parts.append(f"pitch {'fell' if m.pitch_fall_st < 0 else 'rose'} {abs(m.pitch_fall_st):.1f} st at the end")
    if pd.notna(m.get("pause_after_s")):
        parts.append(f"{m.pause_after_s:.1f} s silence after")
    if pd.notna(m.get("pace_wps_last5s")):
        parts.append(f"{m.pace_wps_last5s * 60:.0f} words/min")
    if m.get("reaction_after"):
        parts.append(f"the room answered with **{m.reaction_after}**")
    return "; ".join(parts) or "delivery not measured"


def _devices(d: str) -> str:
    names = [x.replace("_", " ").lower() for x in str(d).split("|") if x != "NONE"]
    return ", ".join(names) or "no device"


def _llm_json(prompt: str, provider: str) -> dict:
    from speechart.coach import parse_json_reply
    return parse_json_reply(generate(prompt, provider))


def candidates(session: Session, corpus: pd.DataFrame, corpus_emb: np.ndarray, embed: Embedder,
               provider: str = "gemini", generate_lines: bool = True) -> list[Contribution]:
    """Every contribution the partner could make now, best first. Each is a full, explained idea."""
    if not session.passages:
        return []
    last = session.passages[-1]
    tags = session.tags()
    sents = [r["text"] for r in last["tags"]]
    out: list[Contribution] = []
    k = len(session.passages)
    fifth = min(int((k - 1) / max(session.planned_passages, 1) * 5), 4)
    target = corpus[corpus.speech == session.target_arc]
    target_name = session.target_arc.split()[0]

    # echo: the three closest corpus lines (different speakers first) and how they were delivered
    sims = embed(sents) @ corpus_emb.T
    order = np.dstack(np.unravel_index(np.argsort(-sims, axis=None), sims.shape))[0]
    picks, seen = [], set()
    for i, j in order:
        m = corpus.iloc[j]
        if m.speech in seen or corpus.iloc[j].text in {c.text for _, c, _ in picks}:
            continue
        picks.append((i, m, float(sims[i, j])))
        seen.add(m.speech)
        if len(picks) == 3:
            break
    if picks:
        i0, best, sim0 = picks[0]
        lines = [f"**Your line:** “{sents[i0]}”", ""]
        for i, m, sim in picks:
            lines.append(f"- **{m.speech}** ({sim:.2f} similar): “{m.text}”  \n"
                         f"  {m.emotion.lower()}, intensity {m.intensity}, {_devices(m.devices)}. "
                         f"Delivery: {_delivery_phrase(m)}.")
        how = []
        if pd.notna(best.get("pitch_fall_st")) and best.pitch_fall_st < -1.5:
            how.append("let your voice drop at the end instead of trailing up")
        elif pd.notna(best.get("pitch_fall_st")) and best.pitch_fall_st > 1:
            how.append("lift the end of the line, as a challenge")
        if pd.notna(best.get("pause_after_s")) and best.pause_after_s > 1.5:
            how.append(f"hold about {min(best.pause_after_s, 3):.1f} s of silence before going on")
        if best.intensity >= 2:
            how.append("give it the weight of a line you mean, not a transition")
        lines += ["", "**Try it like this:** " + ("; ".join(how) if how else
                  f"match {best.speech.split()[0]}'s steady, plain delivery") + "."]
        mark = f"“{sents[i0]}”: " + ("; ".join(how) if how else "steady, plain delivery")
        out.append(Contribution("echo", f"Your line echoes {best.speech}", "\n".join(lines),
                                line=mark, score=sim0))

    # device: one the draft hasn't used, with why it works, real examples, and three lines to pick from
    used = {d for ds in tags.devices for d in ds.split("|")}
    unused = [d for d in DEVICE_LABEL if d not in used]
    if unused:
        # prefer devices the target speaker actually leans on
        shares = target.devices.str.split("|").explode().value_counts()
        unused.sort(key=lambda d: -shares.get(d, 0))
        dev = unused[0] if shares.get(unused[0], 0) else unused[np.random.default_rng(k).integers(len(unused))]
        pool = target[target.devices.str.contains(dev)]
        pool = pool if len(pool) >= 2 else corpus[corpus.devices.str.contains(dev)]
        examples = pool.sample(min(2, len(pool)), random_state=k)
        options: list[str] = []
        if generate_lines:
            try:
                data = _llm_json(
                    f"You are a speechwriting partner. Topic: {session.topic or 'unspecified'}.\n"
                    f"Speech so far:\n{session.draft}\n\n"
                    f"Write THREE different candidate next sentences (each at most 25 words) that continue the "
                    f"speech naturally and use {DEVICE_LABEL[dev]}. Make them genuinely different in angle. Keep "
                    f"the speaker's voice; lean toward the style of {session.target_arc}. "
                    'Reply with JSON only: {"lines": ["...", "...", "..."]}', provider)
                options = [str(x).strip().strip('"') for x in data.get("lines", []) if str(x).strip()][:3]
            except Exception:
                options = []
        share = shares.get(dev, 0) / max(len(target), 1)
        body = [f"Your draft hasn't used **{DEVICE_LABEL[dev]}** yet.",
                f"{DEVICE_WHY[dev]}",
                f"{target_name} uses it in {share:.0%} of sentences." if share else "",
                "", "**How the corpus does it:**"]
        body += [f"- {e.speech}: “{e.text}”" for e in examples.itertuples()]
        if options:
            body += ["", "**Three ways you could continue** (pick one below, then edit):"]
            body += [f"{n}. {o}" for n, o in enumerate(options, 1)]
        out.append(Contribution("device", f"Try {DEVICE_LABEL[dev]}", "\n".join(x for x in body if x is not None),
                                line=options[0] if options else "", options=options, score=0.6))

    # emotion: the whole arc so far against the target, and what the next passage should do
    arcs = corpus_arcs(corpus)
    arc = arcs.get(session.target_arc)
    if arc:
        here = float(np.mean([r["intensity"] for r in last["tags"]]))
        nxt = min(int(k / max(session.planned_passages, 1) * 5), 4)
        want_now, want_next = arc[fifth], arc[nxt]
        move = "raise" if want_next - here > 0.4 else "lower" if here - want_next > 0.4 else "hold"
        rows = ["| Passage | You | " + target_name + " |", "|---|---|---|"]
        for n, p in enumerate(session.passages):
            f = min(int(n / max(session.planned_passages, 1) * 5), 4)
            mine = np.mean([r["intensity"] for r in p["tags"]]) if p["tags"] else float("nan")
            rows.append(f"| {n + 1} | {mine:.1f} | {arc[f]:.1f} |")
        seg = target[np.minimum((target.pos * 5).astype(int), 4) == nxt]
        emo = seg.emotion.value_counts().index[0].lower() if len(seg) else "resolve"
        ex = seg[seg.intensity >= max(round(want_next), 1)]
        ex = ex.sample(min(2, len(ex)), random_state=k) if len(ex) else seg.head(0)
        body = [f"Your last passage reads at **{here:.1f}** (0-3); {target_name} sat at **{want_now:.1f}** here "
                f"and moves to **{want_next:.1f}** next.", "", *rows, "",
                *{"raise": [f"**Next passage: push higher.**",
                            f"- Aim for intensity **{want_next:.1f}**",
                            "- Make a sharper claim",
                            "- Name a target: who or what is to blame, or must act",
                            "- Use shorter sentences",
                            f"- Lean into **{emo}**, {target_name}'s main emotion in this stretch"],
                  "lower": [f"**Next passage: come down.**",
                            f"- Drop to intensity **{want_next:.1f}**",
                            "- Give the room a breath: a plain fact or a quieter image",
                            "- Then build again toward the end of the passage",
                            f"- Stay with **{emo}**, the main emotion here"],
                  "hold": [f"**Next passage: hold this level.**",
                           f"- Stay near intensity **{want_next:.1f}**",
                           "- Deepen the point you just made rather than starting a new one",
                           f"- Keep the emotion at **{emo}**"]}[move]]
        if len(ex):
            body += ["", f"**What that stretch of {target_name} sounds like:**"]
            body += [f"- “{e.text}” ({e.emotion.lower()}, {e.intensity})" for e in ex.itertuples()]
        out.append(Contribution("emotion", f"Emotional arc: {move}", "\n".join(body),
                                score=0.4 + abs(want_next - here) / 3))

    # delivery: every line built for a reaction, and how such lines were delivered in the corpus
    claps = [r for r in last["tags"] if r["invites_applause"]]
    if claps:
        e = applause_endings(corpus)
        fall, other = abs(e["applause"]["pitch_fall_st"]), abs(e["other"]["pitch_fall_st"])
        body = ["These lines end on a **completion point**, the moment a room knows it may react:"]
        body += [f"- “{r['text']}” ({_devices(r['devices'])})" for r in claps]
        body += ["", f"In the corpus, lines that drew applause ended with a median pitch fall of **{fall:.1f} "
                 f"semitones** (other lines: {other:.1f}). The speakers then stopped and let the room answer; "
                 f"other lines were followed by only {e['other']['pause_s']:.1f} s.",
                 "", "**Rehearse it:** say the line through to the last word without speeding up, drop the "
                 "final word, then count two seconds in silence before you continue.",
                 "", "_Caveat: the tagger's applause predictions were right only 18-25% of the time._"]
        out.append(Contribution("delivery", f"{len(claps)} line{'s' if len(claps) > 1 else ''} built for a "
                                f"reaction", "\n".join(body),
                                line=f"“{claps[-1]['text']}”: ↘ end low, then hold the silence (2 s or more)",
                                score=0.55))

    # craft notes: every rule the passage triggers, in one card
    text = last["text"]
    notes = []
    fillers = FILLERS.findall(text)
    if fillers:
        notes.append(f"**Cut the filler** ({', '.join(sorted(set(f.lower() for f in fillers)))}): it "
                     "signals uncertainty. Pause silently instead.")
    lens = [len(s.split()) for s in sents]
    if any(n > 25 for n in lens):
        notes.append(f"**Follow long with short:** you have a {max(lens)}-word sentence. Split it, or follow it "
                     "with a sentence of five words or fewer; short sentences carry the emphasis.")
    if len(lens) >= 3 and max(lens) - min(lens) < 4:
        notes.append("**Vary sentence length:** your sentences are all about the same length, which flattens "
                     "the rhythm. Make one much shorter.")
    words = [w.strip(".,!?;:").lower() for w in text.split()]
    common = pd.Series([w for w in words if len(w) > 4]).value_counts()
    if len(common) and common.iloc[0] >= 3 and "ANAPHORA" not in used:
        notes.append(f"**Repetition without design:** “{common.index[0]}” appears {common.iloc[0]} times. "
                     "Either make it a deliberate refrain (same place in each sentence) or vary it.")
    if "STATISTIC" in used and "PERSONAL_TESTIMONY" not in used:
        notes.append("**Story before statistic:** you have numbers but no personal story yet. A concrete "
                     "experience makes the number matter.")
    if k == 1 and re.match(r"^\s*(hello|hi|good (morning|evening|afternoon)|thank you)\b", text, re.I):
        notes.append("**Open with a hook, not a greeting:** a greeting spends your first seconds of attention. "
                     "Start with an image, a claim or a question, and thank people after.")
    if not any(r["intensity"] >= 2 for r in last["tags"]):
        notes.append("**Say what you mean:** no sentence here carries real charge. Which one line would you "
                     "defend if challenged? Make that one sharper.")
    if k >= session.planned_passages - 1 and k > 1:
        notes.append(f"**Bookend:** close by returning to your opening: “{session.passages[0]['tags'][0]['text']}”")
    if notes:
        out.append(Contribution("practice", f"Craft notes ({len(notes)})", "\n".join(f"- {n}" for n in notes),
                                score=0.45 + 0.05 * len(notes)))

    # rewrite: the passage reworked in the target speaker's manner, with what changed and why
    if generate_lines and len(text.split()) >= 6:
        try:
            data = _llm_json(
                f"You are a speechwriting partner working WITH the speaker, not replacing them. "
                f"Topic: {session.topic or 'unspecified'}.\nSpeech so far:\n{session.draft}\n\n"
                f"Rewrite ONLY the latest passage:\n“{text}”\n\nKeep its meaning and the speaker's own "
                f"words where they work. Bring in the rhetorical manner of {session.target_arc} (its devices, "
                "rhythm and emotional pitch) without imitating or quoting that speaker. Keep it within "
                f"{max(40, int(len(text.split()) * 1.4))} words. Then list 2-3 short notes on what you changed "
                'and why. Reply with JSON only: {"rewrite": "...", "notes": ["...", "..."]}', provider)
            rw = str(data.get("rewrite", "")).strip()
            if rw:
                body = [f"**A reworked version in the manner of {target_name}:**", "", f"> {rw}", "",
                        "**What changed:**"] + [f"- {n}" for n in data.get("notes", [])][:3]
                body += ["", "_Accept replaces your latest passage; edit it first if you like._"]
                out.append(Contribution("rewrite", "A stronger take on your passage", "\n".join(body),
                                        line=rw, score=0.58))
        except Exception:
            pass

    for c in out:   # this user's taste, and don't repeat last turn's kind
        c.score *= 0.5 + acceptance(session, c.kind)
        if session.log and session.log[-1].get("kind") == c.kind:
            c.score *= 0.6
    return sorted(out, key=lambda c: -c.score)


# ---------------------------------------------------------------- explaining the tags in plain language

EMOTION_NOTE = {
    "ANGER": "anger: the wording is accusing or indignant",
    "GRIEF": "grief: the wording mourns a loss or names suffering",
    "FEAR": "fear: the wording warns of danger",
    "DEFIANCE": "defiance: the wording refuses, resists or stands up to someone",
    "RESOLVE": "resolve: a calm, determined commitment",
    "DISBELIEF": "disbelief: the wording is incredulous ('how can you...')",
    "IRONY": "irony: it says one thing and means another, often to expose hypocrisy",
    "HOPE": "hope: the wording looks forward to something better",
    "NEUTRAL": "neutral: informational, no emotional coloring",
}
INTENSITY_NOTE = {0: "flat (informational)", 1: "mild", 2: "strong", 3: "peak (the most charged lines)"}
ADDRESSEE_NOTE = {"LEADERS": "the people in power / in the room", "YOUTH": "young people", "WORLD": "everyone",
                  "SELF": "yourself", "NONE": "nobody in particular"}


def tag_chip(r: dict) -> str:
    """A short, readable label for one tagged sentence."""
    devs = [DEVICE_LABEL.get(d, d).split(" (")[0] for d in str(r["devices"]).split("|") if d != "NONE"]
    bits = [f"{r['emotion'].lower()}, {INTENSITY_NOTE.get(int(r['intensity']), '').split(' (')[0]}"]
    if devs:
        bits.append(" + ".join(devs))
    if r.get("invites_applause"):
        bits.append("(applause line)")
    return " · ".join(bits)


def explain_sentence(r: dict) -> str:
    """Everything the analysis says about one sentence, in plain language (markdown)."""
    lines = [f"**“{r['text']}”**"]
    lines.append(f"- **Emotion:** {EMOTION_NOTE.get(r['emotion'], r['emotion'].lower())}.")
    lines.append(f"- **Intensity {int(r['intensity'])}/3:** {INTENSITY_NOTE.get(int(r['intensity']), '')}. "
                 "How charged the wording is, judged from the words alone.")
    devs = [d for d in str(r["devices"]).split("|") if d != "NONE"]
    if devs:
        for d in devs:
            lines.append(f"- **Device: {DEVICE_LABEL.get(d, d)}.** {DEVICE_WHY.get(d, '')}")
    else:
        lines.append("- **No rhetorical device:** a plain statement. Fine for setting up, weak for landing a point.")
    if r.get("addressee"):
        lines.append(f"- **Spoken to:** {ADDRESSEE_NOTE.get(r['addressee'], r['addressee'].lower())}.")
    if r.get("invites_applause"):
        lines.append("- **(Applause line):** it ends on a *completion point* (a punchline, the end of a contrast or "
                     "a list of three) that tells a room it may react. This is the AI's prediction from the "
                     "wording; in the corpus such predictions came true only about 1 time in 4–5.")
    if r.get("note"):
        lines.append(f"- _Tagger's note: {r['note']}_")
    return "\n".join(lines)


def segment_summary(seg: pd.DataFrame) -> str:
    """One line describing a part of a reference speech."""
    if not len(seg):
        return ""
    devs = seg.devices.str.split("|").explode()
    devs = devs[devs != "NONE"].value_counts().head(3)
    dv = ", ".join(f"{DEVICE_LABEL.get(d, d).split(' (')[0]} {n / len(seg):.0%}" for d, n in devs.items())
    claps = int(seg.reaction_after.astype(str).str.contains("applause").sum())
    return (f"intensity {seg.intensity.mean():.1f}/3 · mostly {seg.emotion.value_counts().index[0].lower()}"
            + (f" · {dv}" if dv else "") + (f" · {claps} applause" if claps else ""))
