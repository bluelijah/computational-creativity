"""Speech rehearsal partner: text-first prototype.

    uv run streamlit run app/partner_app.py
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from speechart import partner as P
from speechart.tagging import _gemini_key, _mistral_key
st.set_page_config(page_title="Rehearsal Partner", page_icon="🎙️", layout="wide")


@st.cache_resource(show_spinner="Loading the corpus and the embedding model…")
def resources():
    corpus = P.load_corpus()
    embed = P.Embedder()
    return corpus, embed, embed(corpus.text.tolist()), P.corpus_arcs(corpus)


corpus, embed, corpus_emb, arcs = resources()
ss = st.session_state
if "session" not in ss:
    ss.session = P.Session()
    ss.cands, ss.idx = [], 0
    ss.path = P.SESSIONS / f"{datetime.now():%Y-%m-%dT%H%M%S}.json"
S: P.Session = ss.session


def log(action: str, c: P.Contribution | None = None, **extra):
    S.log.append({"time": datetime.now().isoformat(timespec="seconds"), "turn": len(S.passages),
                  "action": action, **({"kind": c.kind, "headline": c.headline, "line": c.line} if c else {}),
                  **extra})
    if c and action in ("accept", "edit", "reject"):
        a, n = S.accepted.get(c.kind, [0, 0])
        S.accepted[c.kind] = [a + (action != "reject"), n + 1]
    S.save(ss.path)


def add_text(text: str, new_passage: bool, delivery: dict | None = None):
    sents = P.split_sentences(text)
    rows = P.read_passage(sents, S.draft, ss.provider).to_dict("records")
    if new_passage or not S.passages:
        S.passages.append({"text": text, "tags": rows, "marks": [], **({"audio": delivery} if delivery else {})})
    else:
        S.passages[-1]["text"] += " " + text
        S.passages[-1]["tags"] += rows
        if delivery:
            S.passages[-1]["audio"] = delivery


def add_audio(audio_bytes: bytes):
    """Transcribe a recording, extract delivery features, add as a new passage."""
    from speechart.delivery import extract_delivery
    from speechart.transcribe import speechmatics_available, transcribe, transcribe_speechmatics

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(audio_bytes)
        tmp = Path(f.name)
    try:
        if speechmatics_available():
            segments, words = transcribe_speechmatics(tmp)
        else:
            segments, words = transcribe(tmp)
        text = " ".join(segments["text"].tolist()).strip()
        if not text:
            return None
        frames, pauses = extract_delivery(tmp)
        voiced = frames.dropna(subset=["pitch_hz"])
        word_count = 0
        speaking_rate_wpm = None
        if isinstance(words, pd.DataFrame) and "word" in words:
            aligned_words = words.dropna(subset=["word"])
            word_count = int(aligned_words["word"].astype(str).str.strip().ne("").sum())
            if word_count and {"start", "end"}.issubset(aligned_words.columns):
                speech_duration = float(aligned_words["end"].max() - aligned_words["start"].min())
                if speech_duration > 0:
                    speaking_rate_wpm = round(word_count / speech_duration * 60, 1)
        delivery = {
            "duration_s": round(float(frames["time"].iloc[-1]), 1) if len(frames) else 0.0,
            "word_count": word_count,
            "speaking_rate_wpm": speaking_rate_wpm,
            "n_pauses": int(len(pauses)),
            "longest_pause_s": round(float(pauses["duration"].max()), 2) if len(pauses) else 0.0,
            "pitch_mean_hz": round(float(voiced["pitch_hz"].mean()), 1) if len(voiced) else None,
            "pitch_range_hz": round(float(voiced["pitch_hz"].max() - voiced["pitch_hz"].min()), 1) if len(voiced) else None,
            "loudness_mean_db": round(float(frames["loudness_db"].mean()), 1),
        }
        add_text(text, new_passage=True, delivery=delivery)
        return text
    finally:
        tmp.unlink(missing_ok=True)


def refresh_candidates():
    ss.cands = P.candidates(S, corpus, corpus_emb, embed, ss.provider) if S.mode == "partner" else []
    ss.idx = 0
    for c in ss.cands[:1]:
        log("shown", c)


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("Setup")
    S.topic = st.text_input("What is your speech about?", S.topic)
    S.target_arc = st.selectbox("Emotional arc to follow", list(arcs), index=list(arcs).index(S.target_arc)
                                if S.target_arc in arcs else 0)
    S.planned_passages = st.slider("Planned passages", 3, 10, S.planned_passages)
    S.mode = st.radio("Mode", ["partner", "mirror"], horizontal=True,
                      help="partner: proposes contributions. mirror: only shows the analysis (control condition).")

    def _has_key(fn) -> bool:
        try:
            fn()
            return True
        except RuntimeError:
            return False

    available_llm_providers = []
    if _has_key(_gemini_key):
        available_llm_providers.append("gemini")
    if _has_key(_mistral_key):
        available_llm_providers.append("mistral")
    if os.environ.get("ANTHROPIC_API_KEY") or (Path(__file__).resolve().parents[1] / ".env").exists() and \
    any(l.startswith("ANTHROPIC_API_KEY=") for l in (Path(__file__).resolve().parents[1] / ".env").read_text().splitlines()):
        available_llm_providers.append("claude")
        
    ss.provider = st.radio("LLM", available_llm_providers, horizontal=True)
    from speechart.transcribe import speechmatics_available
    st.caption("🎙️ Transcription: " + ("Speechmatics realtime" if speechmatics_available() else "WhisperX (local)"))

   
    st.caption(f"Session log: `{ss.path.relative_to(P.ROOT)}`")

# ---------------------------------------------------------------- main

st.title("Rehearsal Partner")
st.caption("Write your speech one passage at a time. The partner has studied Thunberg, Yousafzai and King, "
           "and answers each passage with one idea you can take, change or leave.")

left, right = st.columns([3, 2], gap="large")


with left:
    st.subheader("Your speech")
    st.subheader("Arc")
    target = arcs[S.target_arc]
    n = max(S.planned_passages, len(S.passages))
    rows = []
    for k in range(n):
        f = min(int(k / S.planned_passages * 5), 4)
        mine = (sum(r["intensity"] for r in S.passages[k]["tags"]) / len(S.passages[k]["tags"])
                if k < len(S.passages) else None)
        rows.append({"passage": k + 1, S.target_arc: target[f], "you": mine})
    st.line_chart(pd.DataFrame(rows).set_index("passage"), y_label="intensity (0-3)")
    
    if not S.passages:
        st.info("No passages yet. Start with your opening below.")
    for k, p in enumerate(S.passages):
        with st.container(border=True):
            st.markdown(f"**{k + 1}.** {p['text']}")
            chips = []
            for r in p["tags"]:
                devs = ", ".join(d.replace("_", " ").lower() for d in r["devices"].split("|") if d != "NONE")
                chips.append(f"`{r['emotion'].lower()} {r['intensity']}`" + (f" · {devs}" if devs else "")
                             + (" · 👏" if r["invites_applause"] else ""))
            st.caption("  \n".join(chips))
            if p.get("audio"):
                a = p["audio"]
                stats = [f"⏱ {a['duration_s']}s"]
                if a.get("speaking_rate_wpm") is not None:
                    stats.append(f"{a['speaking_rate_wpm']} words/min")
                if a.get("pitch_mean_hz"):
                    stats.append(f"pitch {a['pitch_mean_hz']} Hz (range {a.get('pitch_range_hz', 0)} Hz)")
                stats.append(f"loudness {a['loudness_mean_db']} dB")
                if a["n_pauses"]:
                    stats.append(f"{a['n_pauses']} pause{'s' if a['n_pauses'] > 1 else ''}"
                                 f" (longest {a['longest_pause_s']}s)")
                st.caption("🎙️ " + " · ".join(stats))
            for m in p["marks"]:
                st.markdown(f"> {m}")

st.html("""
<style>
.st-key-audio_text_tabs {
    position: fixed;
    bottom: 0;
    z-index:1000;
    padding: 3em;
    max-width: 60rem;
}
</style>
""")
tab1, tab2 = st.tabs(["Audio", "Text"], key="audio_text_tabs")
with tab1:
    st.caption("Record yourself saying the next passage out loud. "
                "The partner will transcribe it and analyse your delivery.")
    recording = st.audio_input("Record a passage (focus this control and press Space)", sample_rate=16000)
    if recording is not None:
        audio_bytes = recording.getvalue()
        fingerprint = hashlib.sha256(audio_bytes).hexdigest()
        # st.audio_input keeps returning the last recording on every rerun;
        # only process each distinct recording once.
        if ss.get("last_audio_fp") == fingerprint:
            st.caption("Recording already processed. Record a new passage to continue.")
        else:
            ss.last_audio_fp = fingerprint
            with st.spinner("Transcribing and analysing your delivery…"):
                text = add_audio(audio_bytes)
            if text:
                log("passage", text=text, source="audio")
                refresh_candidates()
                st.success(f"Transcribed: “{text[:120]}{'…' if len(text) > 120 else ''}”")
                st.rerun()
            else:
                st.warning("Could not hear any speech in that recording. Try again.")
with tab2.form("passage", clear_on_submit=True):
    text = st.text_area("Next passage", height=120,
                        placeholder="Type a few sentences, as you would say them out loud.")
    if st.form_submit_button("Add passage", type="primary") and text.strip():
        with st.spinner("The partner is reading your passage…"):
            add_text(text.strip(), new_passage=True)
            log("passage", text=text.strip())
            refresh_candidates()
        st.rerun()

with right:
    st.subheader("Partner")
    if S.mode == "mirror":
        st.info("Mirror mode: the analysis is shown under each passage; the partner makes no suggestions.")
    elif not ss.cands:
        st.write("Waiting for your first passage.")
    elif ss.idx >= len(ss.cands):
        st.write("That's all I have for this passage. Add the next one.")
    else:
        c = ss.cands[ss.idx]
        with st.container(border=True):
            st.caption(c.kind.upper())
            st.markdown(f"### {c.headline}")
            st.markdown(c.body)
            line = st.text_input("Proposed line (edit freely)", c.line, key=f"line{len(S.log)}") if c.line else ""
            a, b, r = st.columns(3)
            if a.button("Accept", type="primary", use_container_width=True):
                edited = line != c.line
                with st.spinner("Adding…"):
                    if c.kind == "device" and line:
                        add_text(line, new_passage=False)
                    elif c.kind == "delivery":
                        S.passages[-1]["marks"].append(line or c.line)
                    log("edit" if edited else "accept", c, final=line)
                ss.idx = len(ss.cands)
                st.rerun()
            if b.button("Another idea", use_container_width=True):
                log("skip", c)
                ss.idx += 1
                if ss.idx < len(ss.cands):
                    log("shown", ss.cands[ss.idx])
                st.rerun()
            if r.button("Reject", use_container_width=True):
                log("reject", c)
                ss.idx += 1
                if ss.idx < len(ss.cands):
                    log("shown", ss.cands[ss.idx])
                st.rerun()

    if S.accepted:
        st.caption("What you take: " + ", ".join(f"{k} {a}/{n}" for k, (a, n) in S.accepted.items()))

st.space(220)
