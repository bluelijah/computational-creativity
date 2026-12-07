"""Speech rehearsal partner.

    uv run streamlit run app/partner_app.py

Layout, top to bottom: your speech next to the speech you chose (part by part),
then the suggestions (the partner's idea and the coach's comparison), then the
analyzed data (collapsed), and the input box pinned at the bottom.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from speechart import coach as C
from speechart import partner as P
from speechart.tagging import _gemini_key, _mistral_key

st.set_page_config(page_title="Rehearsal Partner", layout="wide")

RED, BLUE = "#E81B23", "#083A90"
ROOT = Path(__file__).resolve().parents[1]


@st.cache_resource(show_spinner="Loading the corpus and the embedding model…")
def resources():
    corpus = P.load_corpus()
    embed = P.Embedder()
    metas = {}
    for sid, label in corpus.groupby("speech_id").speech.first().items():
        f = ROOT / "data" / "speeches" / sid / "meta.json"
        metas[label] = json.loads(f.read_text()) if f.exists() else {}
    return corpus, embed, embed(corpus.text.tolist()), P.corpus_arcs(corpus), P.arc_profiles(corpus), metas


corpus, embed, corpus_emb, arcs, profiles, metas = resources()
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


def replace_last(text: str):
    """Swap the latest passage for a reworked version (keeps its recorded delivery, if any)."""
    earlier = " ".join(p["text"] for p in S.passages[:-1])
    rows = P.read_passage(P.split_sentences(text), earlier, ss.provider).to_dict("records")
    S.passages[-1].update({"text": text, "tags": rows})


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
        aligned_words = None
        if isinstance(words, pd.DataFrame) and "word" in words:
            aligned_words = words.dropna(subset=["word"])
            word_count = int(aligned_words["word"].astype(str).str.strip().ne("").sum())
            if word_count and {"start", "end"}.issubset(aligned_words.columns):
                speech_duration = float(aligned_words["end"].max() - aligned_words["start"].min())
                if speech_duration > 0:
                    speaking_rate_wpm = round(word_count / speech_duration * 60, 1)
        # Passage-ending delivery, with the same definitions as process.ending_stats,
        # so the values line up with the corpus metrics.
        t = frames["time"].to_numpy()
        loud = frames["loudness_db"].to_numpy()
        pit = frames["pitch_hz"].to_numpy()
        end_t = (float(aligned_words["end"].max())
                 if aligned_words is not None and {"start", "end"}.issubset(aligned_words.columns) and len(aligned_words)
                 else float(t[-1]))
        p_end = float(np.nanmean(pit[(t >= end_t - 0.5) & (t <= end_t)]))
        p_before = float(np.nanmean(pit[(t >= end_t - 1.5) & (t < end_t - 0.5)]))
        pitch_fall_st = (round(12 * np.log2(p_end / p_before), 2)
                         if np.isfinite(p_end) and np.isfinite(p_before) and p_before > 0 else None)
        peak_loudness_rel_db = (round(float(np.nanmax(loud[(t >= end_t - 3.0) & (t <= end_t)]))
                                      - float(np.nanmean(loud)), 2)
                                if len(frames) else None)
        delivery = {
            "duration_s": round(float(frames["time"].iloc[-1]), 1) if len(frames) else 0.0,
            "word_count": word_count,
            "speaking_rate_wpm": speaking_rate_wpm,
            "n_pauses": int(len(pauses)),
            "longest_pause_s": round(float(pauses["duration"].max()), 2) if len(pauses) else 0.0,
            "mean_pause_s": round(float(pauses["duration"].mean()), 2) if len(pauses) else 0.0,
            "pitch_mean_hz": round(float(voiced["pitch_hz"].mean()), 1) if len(voiced) else None,
            "pitch_range_hz": round(float(voiced["pitch_hz"].max() - voiced["pitch_hz"].min()), 1) if len(voiced) else None,
            "pitch_fall_st": pitch_fall_st,
            "loudness_mean_db": round(float(frames["loudness_db"].mean()), 1),
            "peak_loudness_rel_db": peak_loudness_rel_db,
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


def bin_of(k: int) -> int:
    return min(int(k / max(S.planned_passages, 1) * 5), 4)


# ---------------------------------------------------------------- styling

st.html(f"""
<style>
.rp-masthead {{ border-bottom: 3px solid {RED}; padding: 0.2rem 0 0.9rem; margin-bottom: 1.2rem; }}
.rp-eyebrow {{ font-size: 0.78rem; font-weight: 700; letter-spacing: 0.22em; text-transform: uppercase; color: {RED}; }}
.rp-title {{ font-family: 'Libre Baskerville', serif; font-size: 2rem; font-weight: 700; line-height: 1.2; margin: 0.2rem 0 0.3rem; }}
.rp-sub {{ font-size: 0.98rem; opacity: 0.75; max-width: 52rem; }}
.rp-col-head {{ font-size: 0.78rem; font-weight: 700; letter-spacing: 0.16em; text-transform: uppercase;
               padding-bottom: 0.35rem; border-bottom: 3px solid currentColor; margin-bottom: 0.2rem; }}
.rp-col-head small {{ display: block; letter-spacing: 0; text-transform: none; font-weight: 400; opacity: 0.75;
                      font-size: 0.85rem; margin-top: 0.15rem; }}
.rp-you {{ color: {RED}; }}
.rp-them {{ color: {BLUE}; }}
.rp-speech {{ font-family: 'Libre Baskerville', serif; font-size: 1.05rem; line-height: 1.7; margin: 0; }}
.rp-ref {{ font-family: 'Libre Baskerville', serif; font-size: 0.95rem; line-height: 1.65; margin: 0 0 0.5rem; }}
.rp-num {{ font-weight: 700; color: {RED}; margin-right: 0.45rem; font-family: sans-serif; }}
.rp-section {{ font-size: 0.78rem; font-weight: 700; letter-spacing: 0.2em; text-transform: uppercase;
              margin: 1.6rem 0 0.4rem; opacity: 0.8; }}
.rp-gap {{ color: {RED}; font-weight: 700; }}
.rp-ok {{ color: #1E7B45; font-weight: 700; }}
.rp-next {{ border: 2px dashed rgba(127,127,127,0.35); border-radius: 0.5rem; padding: 1rem; opacity: 0.8; }}
/* sticky on Streamlit's wrapper around the keyed container (the container itself fills its wrapper) */
div:has(> .st-key-composer) {{ position: sticky; bottom: 0.75rem; z-index: 1000; }}
.st-key-composer {{
    padding: 0.6rem 1.1rem 0.9rem; margin-top: 1.5rem;
    background: #FFFFFF; border: 1px solid #E5E7EB; border-top: 4px solid {BLUE}; border-radius: 0.6rem;
    box-shadow: 0 10px 28px rgba(17, 24, 39, 0.14);
}}
/* input box: blue tab highlight, blue active tab, blue Add passage button */
[class*="st-key-composer"] .react-aria-SelectionIndicator {{ background-color: {BLUE} !important; }}
[class*="st-key-composer"] [data-testid="stTab"][aria-selected="true"],
[class*="st-key-composer"] [data-testid="stTab"][aria-selected="true"] p {{ color: {BLUE} !important; }}
.st-key-composer_side {{ border-top: 4px solid {BLUE}; padding-top: 0.5rem; }}
section[data-testid="stSidebar"] {{ min-width: 24rem; }}
/* start the sidebar at the same height as the page title (eyebrow) on the right */
[data-testid="stSidebarUserContent"] {{ padding-top: 23px; }}
.st-key-add_passage button {{ background-color: {BLUE} !important; border-color: {BLUE} !important; color: #FFFFFF !important; }}
.st-key-add_passage button:hover {{ background-color: #0A4BB8 !important; border-color: #0A4BB8 !important; }}
@media (prefers-color-scheme: dark) {{
  [class*="st-key-composer"] [data-testid="stTab"][aria-selected="true"],
  [class*="st-key-composer"] [data-testid="stTab"][aria-selected="true"] p {{ color: #7EA6EE !important; }}
  .rp-them {{ color: #7EA6EE; }}
  .rp-ok {{ color: #5FD08F; }}
  .st-key-composer {{ background: #1A1D23; border-color: #2B2F38; box-shadow: 0 10px 28px rgba(0,0,0,0.5); }}
}}
</style>
""")

# ---------------------------------------------------------------- sidebar: setup (collapses after passage 1)

with st.sidebar, st.expander("Setup", expanded=not S.passages, icon=":material/tune:"):
    S.topic = st.text_input("What is your speech about?", S.topic)
    choices = list(arcs)
    S.target_arc = st.selectbox("Speech to learn from", choices,
                                index=choices.index(S.target_arc) if S.target_arc in choices else 0,
                                format_func=lambda s: f"{s}: {metas.get(s, {}).get('title', '')}")
    S.planned_passages = st.slider("Planned passages", 3, 20, S.planned_passages,
                                   help="Your speech is mapped onto the chosen speech in five parts; "
                                        "this sets how many passages make up the whole.")
    S.mode = st.radio("Mode", ["partner", "mirror"], horizontal=True,
                      help="partner: proposes ideas. mirror: only shows the analysis (control condition).")

    def _has_key(fn) -> bool:
        try:
            fn()
            return True
        except RuntimeError:
            return False

    available = []
    if _has_key(_gemini_key):
        available.append("gemini")
    if _has_key(_mistral_key):
        available.append("mistral")
    env = ROOT / ".env"
    if os.environ.get("ANTHROPIC_API_KEY") or (env.exists() and any(
            l.startswith("ANTHROPIC_API_KEY=") for l in env.read_text().splitlines())):
        available.append("claude")
    ss.provider = st.radio("LLM", available, horizontal=True)
    from speechart.transcribe import speechmatics_available
    st.caption("Transcription: " + ("Speechmatics realtime" if speechmatics_available() else "WhisperX (local)"))
    st.caption(f"Session log: `{ss.path.relative_to(P.ROOT)}`")

# ---------------------------------------------------------------- masthead

ref_name = S.target_arc
ref_short = ref_name.split()[0]
meta = metas.get(ref_name, {})
target = corpus[corpus.speech == ref_name]
target_bins = np.minimum((target.pos * 5).astype(int), 4)

st.html(f"""
<div class="rp-masthead">
  <div class="rp-eyebrow">Rehearsal Partner</div>
  <div class="rp-title">Take the podium.</div>
  <div class="rp-sub">Write or speak your speech one passage at a time, next to
  {html.escape(meta.get('speaker', ref_name))}'s “{html.escape(meta.get('title', ''))}”. After each passage the
  partner offers one idea and the coach shows, point by point, how your passage compares with the same part of
  their speech.</div>
</div>
""")


def ref_part(part: int, height: int = 230):
    seg = target[target_bins == part]
    st.caption(f"Part {part + 1} of 5 · {P.segment_summary(seg)}")
    with st.container(height=height, border=False):
        for r in seg.itertuples():
            clap = " (applause)" if "applause" in str(r.reaction_after) else ""
            st.markdown(f'<p class="rp-ref">{html.escape(r.text)}{clap}</p>', unsafe_allow_html=True)


# ---------------------------------------------------------------- 1. your speech | their speech

head_l, head_r = st.columns(2, gap="large")
head_l.html('<div class="rp-col-head rp-you">Your speech'
            f'<small>{html.escape(S.topic) if S.topic else "Set your topic in the sidebar"}</small></div>')
head_r.html(f'<div class="rp-col-head rp-them">{html.escape(ref_name)}'
            f'<small>{html.escape(meta.get("title", ""))} · {html.escape(meta.get("venue", ""))}</small></div>')

for k, p in enumerate(S.passages):
    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        st.markdown(f'<p class="rp-speech"><span class="rp-num">{k + 1}</span>{html.escape(p["text"])}</p>',
                    unsafe_allow_html=True)
        st.caption("  \n".join(P.tag_chip(r) for r in p["tags"]))
        for m in p["marks"]:
            st.markdown(f"> **Delivery mark:** {m}")
        if p.get("audio"):
            a = p["audio"]
            stats = [f"{a['duration_s']} s long"]
            if a.get("speaking_rate_wpm") is not None:
                stats.append(f"{a['speaking_rate_wpm']:.0f} words/min")
            if a.get("pitch_fall_st") is not None:
                stats.append(f"end pitch {a['pitch_fall_st']:+.1f} st")
            if a["n_pauses"]:
                stats.append(f"{a['n_pauses']} pauses (longest {a['longest_pause_s']} s)")
            st.caption("Recorded: " + " · ".join(stats))
        with st.expander("What the analysis found in this passage"):
            for r in p["tags"]:
                st.markdown(P.explain_sentence(r))
    with right, st.container(border=True):
        ref_part(bin_of(k))

# the next slot: where your next passage goes, next to what comes next in their speech
left, right = st.columns(2, gap="large")
with left:
    st.html('<div class="rp-next">' + ("Start with your opening in the box below. Type it, or record it out loud."
                                       if not S.passages else
                                       f"Passage {len(S.passages) + 1} goes here: write it in the left bar under "
                                       f"<b>Your speech</b>. On the right: what {ref_short} does at this point.") + "</div>")
with right, st.container(border=True):
    st.markdown(f"**Coming up in {ref_short}'s speech**")
    ref_part(bin_of(len(S.passages)), height=200)

# ---------------------------------------------------------------- 2. suggestions

all_scores: list[C.CoachScore] = []
if S.passages:
    profile = C.build_reference_profile(corpus, ref_name)
    for k, p in enumerate(S.passages):
        all_scores.append(C.score_passage(
            p["tags"], p["text"], profile, delivery=p.get("audio"), bin_index=bin_of(k),
            provider=ss.provider, generate_fn=P.generate if S.mode == "partner" else None,
            reference=C.reference_segment(corpus, ref_name, bin_of(k))))

st.html('<div class="rp-section">Suggestions</div>')
sug_l, sug_r = st.columns(2, gap="large")

with sug_l:
    st.subheader("Partner")
    if S.mode == "mirror":
        st.info("Mirror mode: you see the comparison and the data, but the partner makes no suggestions.")
    elif not ss.cands:
        st.caption("The partner answers each passage with one idea you can take, change or leave.")
    elif ss.idx >= len(ss.cands):
        st.caption("That's all the ideas for this passage. Add the next one.")
    else:
        c = ss.cands[ss.idx]
        with st.container(border=True):
            st.caption(f"{c.kind.upper()} · idea {ss.idx + 1} of {len(ss.cands)}")
            st.markdown(f"### {c.headline}")
            st.markdown(c.body)
            key = f"{len(S.log)}_{ss.idx}"
            line = c.line
            if c.options:
                pick = st.radio("Pick a line", c.options, key=f"pick{key}")
                line = st.text_area("Edit it before you accept", pick, key=f"edit{key}_{c.options.index(pick)}",
                                    height=80)
            elif c.kind == "rewrite":
                line = st.text_area("Edit the rewrite before you accept", c.line, key=f"edit{key}", height=140)
            elif c.line:
                line = st.text_input("Mark to add to your passage (edit freely)", c.line, key=f"edit{key}")
            a, b, r = st.columns(3)
            accept_label = {"device": "Add this line", "rewrite": "Use this version",
                            "echo": "Add delivery mark", "delivery": "Add delivery mark"}.get(c.kind, "Take it on")
            if a.button(accept_label, type="primary", use_container_width=True, key=f"acc{key}"):
                with st.spinner("Updating your speech…"):
                    if c.kind == "device" and line:
                        add_text(line, new_passage=False)
                    elif c.kind == "rewrite" and line:
                        replace_last(line)
                    elif c.kind in ("echo", "delivery") and line:
                        S.passages[-1]["marks"].append(line)
                    log("edit" if line != c.line else "accept", c, final=line)
                ss.idx = len(ss.cands)
                st.rerun()
            if b.button("Another idea", use_container_width=True, key=f"skip{key}"):
                log("skip", c)
                ss.idx += 1
                if ss.idx < len(ss.cands):
                    log("shown", ss.cands[ss.idx])
                st.rerun()
            if r.button("Reject", use_container_width=True, key=f"rej{key}"):
                log("reject", c)
                ss.idx += 1
                if ss.idx < len(ss.cands):
                    log("shown", ss.cands[ss.idx])
                st.rerun()

with sug_r:
    st.subheader("Coach")
    if not all_scores:
        st.caption(f"After your first passage, the coach compares it with the same part of {ref_short}'s speech.")
    else:
        latest = all_scores[-1]
        st.caption(f"Passage {len(all_scores)} compared with part {bin_of(len(all_scores) - 1) + 1} of "
                   f"{ref_name}. Score **{latest.overall:.0f}/100**.")
        for row in latest.comparison:
            with st.container(border=True):
                flag = ('<span class="rp-gap">● gap</span>' if row["gap"] else '<span class="rp-ok">● close</span>')
                st.markdown(f"**{row['aspect']}** &nbsp; {flag}", unsafe_allow_html=True)
                cy, ct = st.columns(2)
                cy.markdown(f'<span class="rp-you">**You:**</span> {html.escape(row["you"])}', unsafe_allow_html=True)
                ct.markdown(f'<span class="rp-them">**{html.escape(ref_short)}:**</span> {html.escape(row["them"])}',
                            unsafe_allow_html=True)
                st.markdown(row["advice"])
                if row.get("example"):
                    st.caption(f"How {ref_short} does it: {row['example']}")
        st.markdown(f"**Next practice objective:** {latest.next_objective}")

# ---------------------------------------------------------------- 3. analyzed data (collapsed)

st.html('<div class="rp-section">Analyzed data</div>')
with st.expander("Scores, arc and delivery data", expanded=False):
    if not all_scores:
        st.caption("Nothing to show yet.")
    else:
        latest = all_scores[-1]
        dash = lambda v: "—" if v is None else f"{v:.0f}"
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Overall", f"{latest.overall:.0f}/100")
        m2.metric("Sound like them", dash(latest.sound_like), help="From your recorded delivery; — for typed passages.")
        m3.metric("Speak like them", dash(latest.speak_like))
        m4.metric("Move people like them", dash(latest.move_like))
        if latest.penalties:
            st.caption("Score held down by: " + "; ".join(latest.penalties) + ".")

        def fixed_chart(rows: list[dict], title: str, domain=None):
            chart = alt.Chart(pd.DataFrame(rows)).mark_line(point=True, strokeWidth=2.5).encode(
                x=alt.X("passage:O", title="passage", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("value:Q", title=title,
                        scale=alt.Scale(domain=domain) if domain else alt.Undefined),
                color=alt.Color("who:N", scale=alt.Scale(domain=["You", ref_short], range=[RED, BLUE]),
                                legend=alt.Legend(orient="top", title=None)),
            ).properties(height=220)   # no .interactive(): fixed, no zoom or pan
            st.altair_chart(chart, use_container_width=True)

        prof = profiles[ref_name]
        n = max(S.planned_passages, len(S.passages))
        charts = [("intensity", "emotional intensity (0-3)", lambda v: v,
                   lambda p: float(np.mean([r["intensity"] for r in p["tags"]])) if p["tags"] else None)]
        if any(p.get("audio") for p in S.passages):
            charts += [("pace_wps_last5s", "pace (words/min)", lambda v: v * 60,
                        lambda p: (p.get("audio") or {}).get("speaking_rate_wpm")),
                       ("pause_after_s", "pause length (s)", lambda v: v,
                        lambda p: (p.get("audio") or {}).get("mean_pause_s")),
                       ("pitch_fall_st", "pitch at the end (semitones)", lambda v: v,
                        lambda p: (p.get("audio") or {}).get("pitch_fall_st"))]
        cols = st.columns(min(2, len(charts)))
        for i, (metric, label, ref_fn, you_fn) in enumerate(charts):
            rows = []
            for k in range(n):
                rows.append({"passage": k + 1, "who": ref_short, "value": ref_fn(prof[metric][bin_of(k)])})
                if k < len(S.passages) and you_fn(S.passages[k]) is not None:
                    rows.append({"passage": k + 1, "who": "You", "value": you_fn(S.passages[k])})
            with cols[i % len(cols)]:
                fixed_chart(rows, label, domain=[0, 3] if metric == "intensity" else None)

        if len(all_scores) > 1:
            st.markdown("**Progress**")
            st.altair_chart(alt.Chart(pd.DataFrame(
                [{"passage": i + 1, "overall": s.overall} for i, s in enumerate(all_scores)])).mark_line(
                point=True, color=RED, strokeWidth=2.5).encode(
                x=alt.X("passage:O", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("overall:Q", scale=alt.Scale(domain=[0, 100]))).properties(height=180),
                use_container_width=True)

        st.markdown("**Dimension breakdown (latest passage)**")
        st.dataframe(pd.DataFrame({
            "Dimension": ["Speaking delivery", "Historical authenticity", "Rhetorical techniques",
                          "Communication effectiveness", "Emotional expression", "Substance"],
            "Score": [latest.speaking_delivery if latest.sound_like is not None else None,
                      latest.historical_authenticity, latest.rhetorical_techniques,
                      latest.communication_effectiveness, latest.emotional_expression,
                      round(latest.substance * 100, 1)],
        }), hide_index=True, use_container_width=True)
        if latest.speaking_metrics:
            st.dataframe(pd.DataFrame([{"Speaking metric": k.replace("_", " "), "Value": v}
                                       for k, v in latest.speaking_metrics.items()]),
                         hide_index=True, use_container_width=True)
        if S.accepted:
            st.caption("Ideas you took, by kind: " + ", ".join(f"{k} {a}/{n}" for k, (a, n) in S.accepted.items()))

# ---------------------------------------------------------------- input box (pinned to the bottom, full width)

HOW_TO = ("Build your speech first: type it passage by passage in **Type your speech** and work with the "
          "partner's ideas until the text is right. Then switch to **Speak your speech** and read it out loud, "
          "passage by passage: you get recommendations on how to say and present it (pace, pauses, how your "
          "sentences end) compared with the speech you chose.")

def render_composer(key: str, text_height: int):
    """The Type / Speak entry box. `key` picks the styling: pinned in the page, or in the sidebar."""
    with st.container(key=key):
        st.markdown(":material/info: **Type first, then speak.**", help=HOW_TO)
        tab_text, tab_audio = st.tabs(["Type your speech", "Speak your speech"])
        with tab_text, st.container(border=True):
            with st.form("passage", clear_on_submit=True, border=False):
                text = st.text_area("Next passage", height=text_height, label_visibility="collapsed",
                                    placeholder="Type a few sentences, as you would say them out loud.")
                if st.form_submit_button("Add passage", type="primary", key="add_passage") and text.strip():
                    with st.spinner("The partner is reading your passage…"):
                        add_text(text.strip(), new_passage=True)
                        log("passage", text=text.strip())
                        refresh_candidates()
                    st.rerun()
        with tab_audio, st.container(border=True):
            recording = st.audio_input("Read your next passage out loud (focus this control and press Space)",
                                       sample_rate=16000)
            if recording is not None:
                audio_bytes = recording.getvalue()
                fingerprint = hashlib.sha256(audio_bytes).hexdigest()
                # st.audio_input keeps returning the last recording on every rerun;
                # only process each distinct recording once.
                if ss.get("last_audio_fp") == fingerprint:
                    st.caption("Recording already processed. Record a new passage to continue.")
                else:
                    ss.last_audio_fp = fingerprint
                    with st.spinner("Transcribing and analyzing your delivery…"):
                        text = add_audio(audio_bytes)
                    if text:
                        log("passage", text=text, source="audio")
                        with st.spinner("The partner is thinking…"):
                            refresh_candidates()
                        st.rerun()
                    else:
                        st.warning("Could not hear any speech in that recording. Try again.")


if not S.passages:
    render_composer("composer", 100)          # first passage: a big box pinned to the bottom of the page
else:
    with st.sidebar:                          # afterwards: tucked into the left bar so the results stay readable
        st.markdown("#### Your speech")
        st.caption(f"Passage {len(S.passages) + 1} of {S.planned_passages}")
        render_composer("composer_side", 180)
