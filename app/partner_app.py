"""Speech rehearsal partner: text-first prototype.

    uv run streamlit run app/partner_app.py
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from speechart import partner as P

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


def add_text(text: str, new_passage: bool):
    sents = P.split_sentences(text)
    rows = P.read_passage(sents, S.draft, ss.provider).to_dict("records")
    if new_passage or not S.passages:
        S.passages.append({"text": text, "tags": rows, "marks": []})
    else:
        S.passages[-1]["text"] += " " + text
        S.passages[-1]["tags"] += rows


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
    ss.provider = st.radio("LLM", ["gemini", "claude", "mistral"], horizontal=True)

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
    st.caption(f"Session log: `{ss.path.relative_to(P.ROOT)}`")

# ---------------------------------------------------------------- main

st.title("Rehearsal Partner")
st.caption("Write your speech one passage at a time. The partner has studied Thunberg, Yousafzai and King, "
           "and answers each passage with one idea you can take, change or leave.")

left, right = st.columns([3, 2], gap="large")

with left:
    st.subheader("Your speech")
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
            for m in p["marks"]:
                st.markdown(f"> {m}")

    with st.form("passage", clear_on_submit=True):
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
