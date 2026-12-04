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
    line: str = ""        # text the human can accept into the draft (device offers)
    score: float = 0.0


@dataclass
class Session:
    topic: str = ""
    target_arc: str = "King 1963 (excerpt)"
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

def candidates(session: Session, corpus: pd.DataFrame, corpus_emb: np.ndarray, embed: Embedder,
               provider: str = "gemini", generate_lines: bool = True) -> list[Contribution]:
    """Every contribution the partner could make now, best first."""
    if not session.passages:
        return []
    last = session.passages[-1]
    tags = session.tags()
    out: list[Contribution] = []

    # echo: nearest corpus sentence to any sentence of the last passage
    sents = [r["text"] for r in last["tags"]]
    sims = embed(sents) @ corpus_emb.T
    i, j = np.unravel_index(np.argmax(sims), sims.shape)
    m, sim = corpus.iloc[j], float(sims[i, j])
    delivery = []
    if pd.notna(m.pitch_fall_st):
        delivery.append(f"pitch {'fell' if m.pitch_fall_st < 0 else 'rose'} {abs(m.pitch_fall_st):.1f} semitones at the end")
    if pd.notna(m.pause_after_s):
        delivery.append(f"then {m.pause_after_s:.1f} s of silence")
    reaction = f", and the room answered with {m.reaction_after}" if m.reaction_after else ""
    out.append(Contribution(
        "echo", f"Your line echoes {m.speech}",
        f"“{sents[i]}”\n\nis close to {m.speech}: “{m.text}” "
        f"({m.emotion.lower()}, intensity {m.intensity}). In delivery, {m.speech.split()[0]}'s "
        f"{' and '.join(delivery) or 'ending was not measured'}{reaction}.",
        score=sim))

    # device: one the draft hasn't used yet, written by the LLM
    used = {d for ds in tags.devices for d in ds.split("|")}
    unused = [d for d in DEVICE_LABEL if d not in used]
    if unused:
        rng = np.random.default_rng(len(session.passages))
        dev = unused[rng.integers(len(unused))]
        example = corpus[corpus.devices.str.contains(dev)].sample(1, random_state=len(session.passages)).iloc[0]
        line = ""
        if generate_lines:
            emo = last["tags"][-1]["emotion"].lower()
            line = generate(
                f"You are a speechwriting partner. The speech so far (topic: {session.topic or 'unspecified'}):\n"
                f"{session.draft}\n\nWrite ONE next sentence (at most 25 words) that continues it naturally "
                f"and uses {DEVICE_LABEL[dev]}. Keep the speaker's voice and a {emo} tone. "
                "Reply with the sentence only.", provider)
        out.append(Contribution(
            "device", f"Try {DEVICE_LABEL[dev]}",
            f"Your draft hasn't used {DEVICE_LABEL[dev]} yet. {example.speech} did: “{example.text}”",
            line=line, score=0.6))

    # emotion: position on the target arc
    arcs = corpus_arcs(corpus)
    arc = arcs.get(session.target_arc)
    if arc:
        k = len(session.passages)
        fifth = min(int(k / max(session.planned_passages, 1) * 5), 4)
        here = float(np.mean([r["intensity"] for r in last["tags"]]))
        want = arc[fifth]
        move = "raise" if want - here > 0.4 else "lower" if here - want > 0.4 else "hold"
        ex = corpus[(corpus.speech == session.target_arc) & (corpus.intensity == round(want))]
        ex = ex.sample(1, random_state=k).iloc[0] if len(ex) else None
        body = (f"Your last passage reads at intensity {here:.1f} (0-3). At this point in "
                f"{session.target_arc}, the speech sat at {want:.1f}. "
                + {"raise": "Push the next passage higher.", "lower": "Let the next passage breathe: come down.",
                   "hold": "You're on the arc: hold this level."}[move])
        if ex is not None:
            body += f" For example: “{ex.text}” ({ex.emotion.lower()})."
        out.append(Contribution("emotion", f"Emotional arc: {move}", body, score=0.4 + abs(want - here) / 3))

    # delivery: lines built to invite a reaction
    claps = [r for r in last["tags"] if r["invites_applause"]]
    if claps:
        e = applause_endings(corpus)
        fall, other = abs(e["applause"]["pitch_fall_st"]), abs(e["other"]["pitch_fall_st"])
        mark = f"“{claps[-1]['text']}”: ↘ end low, then hold the silence (2 s or more)"
        out.append(Contribution(
            "delivery", "A line built for a reaction",
            f"“{claps[-1]['text']}” ends on a completion point. In the corpus, lines that drew applause "
            f"ended with a median pitch fall of {fall:.1f} semitones (other lines: {other:.1f}). "
            f"The speakers then stopped and let the room answer; other lines were followed by only "
            f"{e['other']['pause_s']:.1f} s. Mark it: ↘ end low, then hold. "
            "Note: the tagger's applause predictions were right only 18-25% of the time.",
            line=mark, score=0.55))

    # practice: rules triggered by the text
    text = last["text"]
    rules = []
    if FILLERS.search(text):
        rules.append(("Cut the filler", f"“{FILLERS.search(text).group(0)}” weakens the line. Say it without."))
    long = [s for s in sents if len(s.split()) > 25]
    if long:
        rules.append(("Follow long with short", f"A {len(long[0].split())}-word sentence: follow it with a short one, "
                      "or split it. Short sentences land emphasis."))
    if "STATISTIC" in used and "PERSONAL_TESTIMONY" not in used:
        rules.append(("Story before statistic", "You have numbers but no personal story yet. "
                      "A concrete experience makes the number matter."))
    if len(session.passages) >= session.planned_passages - 1 and len(session.passages) > 1:
        rules.append(("Bookend", f"Close by returning to your opening: “{session.passages[0]['tags'][0]['text']}”"))
    for head, body in rules:
        out.append(Contribution("practice", head, body, score=0.5))

    for c in out:   # this user's taste, and don't repeat last turn's kind
        c.score *= 0.5 + acceptance(session, c.kind)
        if session.log and session.log[-1].get("kind") == c.kind:
            c.score *= 0.6
    return sorted(out, key=lambda c: -c.score)
