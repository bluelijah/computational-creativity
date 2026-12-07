"""Historical speaking coach: scores a rehearsal passage against a reference arc.

Builds on the partner's arc profiles (partner.arc_profiles) and delivery
measurements. Three separate scores, per docs/historical-coach.md §8:

- Sound like them  : vocal delivery, rhythm, pace, intonation  (from audio)
- Speak like them  : vocabulary, sentence structure, rhetorical devices (from tags)
- Move people like them : persuasiveness, emotional impact, storytelling (LLM)

Plus the eight general speaking-performance metrics (§1) and a weighted
overall score (§6).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- reference profiles

# The ten MVP metrics from historical-coach.md §8, mapped onto the signals
# the pipeline already extracts. Each entry: (metric name, source, target range).
MVP_METRICS = [
    "speaking_pace",       # words per minute, from audio
    "vocal_variety",       # pitch and intensity variation, from audio
    "fluency",             # filler words and repetitions, from transcript
    "articulation",        # pronunciation clarity (proxy: word count vs duration)
    "rhetorical_devices",  # frequency and quality, from LLM tags
    "vocabulary_similarity",   # linguistic comparison vs reference
    "sentence_structure",  # sentence length similarity vs reference
    "emotional_expression",    # audio + contextual analysis
    "persuasiveness",      # LLM evaluation
    "historical_style",    # combined reference-based score
]

# Weighting from historical-coach.md §6
WEIGHTS = {
    "speaking_performance": 0.25,
    "historical_authenticity": 0.30,
    "communication_effectiveness": 0.25,
    "learning_improvement": 0.15,
    "user_experience": 0.05,
}

# Target speaking pace range (WPM) from §1
TARGET_WPM = (130, 160)

FILLER_PATTERN = re.compile(r"\b(um+|uh+|er+|ah+|you know|kind of|sort of|basically|literally|like)\b", re.I)


@dataclass
class ReferenceProfile:
    """Everything the coach knows about one corpus speech's style."""
    speech: str
    arc: dict[str, list[float]]          # per-bin reference for each ARC metric
    device_shares: dict[str, float]      # share of sentences carrying each device
    emotion_shares: dict[str, float]     # share of sentences per emotion
    mean_intensity: float
    mean_pace_wpm: float | None
    mean_pause_s: float | None
    mean_pitch_fall_st: float | None
    mean_peak_loudness_rel_db: float | None
    mean_sentence_words: float


def build_reference_profile(corpus: pd.DataFrame, speech: str, bins: int = 5) -> ReferenceProfile:
    """Build a reference profile for one speech from the corpus table."""
    from speechart.partner import arc_profiles

    sub = corpus[corpus.speech == speech]
    profiles = arc_profiles(corpus, bins)
    arc = profiles.get(speech, {})

    dev_counts = sub.devices.fillna("NONE").str.split("|").explode()
    dev_counts = dev_counts[dev_counts != "NONE"]
    device_shares = (dev_counts.value_counts() / max(len(sub), 1)).to_dict()

    emotion_shares = (sub.emotion.value_counts() / max(len(sub), 1)).to_dict()

    return ReferenceProfile(
        speech=speech,
        arc=arc,
        device_shares=device_shares,
        emotion_shares=emotion_shares,
        mean_intensity=float(sub.intensity.mean()) if len(sub) else 0.0,
        mean_pace_wpm=float(sub.pace_wps_last5s.mean() * 60) if "pace_wps_last5s" in sub and len(sub) else None,
        mean_pause_s=float(sub.pause_after_s.mean()) if "pause_after_s" in sub and len(sub) else None,
        mean_pitch_fall_st=float(sub.pitch_fall_st.mean()) if "pitch_fall_st" in sub and len(sub) else None,
        mean_peak_loudness_rel_db=float(sub.peak_loudness_rel_db.mean()) if "peak_loudness_rel_db" in sub and len(sub) else None,
        mean_sentence_words=float(sub.text.str.split().str.len().mean()) if len(sub) else 0.0,
    )


# ---------------------------------------------------------------- speaking performance (§1)

def speaking_performance(delivery: dict | None, passage_text: str = "") -> dict[str, float | None]:
    """The eight general speaking metrics from §1, computed from audio + transcript.

    Returns a dict with keys: pace_wpm, vocal_variety, articulation, fluency,
    pausing, confidence, intonation, energy. Values are 0-100 where applicable,
    or raw values (e.g. WPM) where noted.
    """
    out: dict[str, float | None] = {k: None for k in
                                    ["pace_wpm", "vocal_variety", "articulation", "fluency",
                                     "pausing", "confidence", "intonation", "energy"]}
    if not delivery:
        # text-only: only fluency can be estimated
        if passage_text:
            words = len(passage_text.split())
            fillers = len(FILLER_PATTERN.findall(passage_text))
            out["fluency"] = round(max(0.0, 100 - fillers / max(words, 1) * 500), 1)
        return out

    wpm = delivery.get("speaking_rate_wpm")
    if wpm is not None:
        out["pace_wpm"] = wpm
        lo, hi = TARGET_WPM
        mid = (lo + hi) / 2
        spread = (hi - lo) / 2
        out["pace_score"] = round(max(0.0, 100 - abs(wpm - mid) / spread * 50), 1)

    pitch_range = delivery.get("pitch_range_hz")
    pitch_mean = delivery.get("pitch_mean_hz")
    if pitch_range is not None and pitch_mean:
        # vocal variety: pitch range relative to mean (coefficient of variation proxy)
        cv = pitch_range / pitch_mean if pitch_mean > 0 else 0
        out["vocal_variety"] = round(min(100.0, cv * 200), 1)

    # articulation: proxy via word count vs duration (mumbling = fewer clear words per second)
    wc, dur = delivery.get("word_count", 0), delivery.get("duration_s", 0)
    if wc and dur and dur > 0:
        wps = wc / dur
        out["articulation"] = round(min(100.0, wps / 4.0 * 100), 1)  # 4 wps = clear speech ceiling

    # fluency: filler rate from transcript + pause regularity
    if passage_text:
        words = len(passage_text.split())
        fillers = len(FILLER_PATTERN.findall(passage_text))
        filler_rate = fillers / max(words, 1) * 100
        out["fluency"] = round(max(0.0, 100 - filler_rate * 10), 1)
    elif delivery.get("n_pauses") is not None and dur:
        # no transcript: use pause count as proxy
        pauses_per_min = delivery["n_pauses"] / (dur / 60) if dur else 0
        out["fluency"] = round(max(0.0, 100 - pauses_per_min * 5), 1)

    # pausing: strategic use of silence (target ~2-5 pauses per minute, longest > 1s)
    n_pauses = delivery.get("n_pauses", 0)
    longest = delivery.get("longest_pause_s", 0)
    if dur and dur > 0:
        ppm = n_pauses / (dur / 60)
        pause_score = 100 if 2 <= ppm <= 6 else max(0.0, 100 - abs(ppm - 4) * 25)
        if longest >= 1.0:
            pause_score = min(100.0, pause_score + 10)
        out["pausing"] = round(pause_score, 1)

    # confidence: vocal stability (inverse of pitch range relative to mean)
    if pitch_range is not None and pitch_mean and pitch_mean > 0:
        stability = 1 - min(1.0, (pitch_range / pitch_mean) * 0.5)
        out["confidence"] = round(stability * 100, 1)

    # intonation: pitch variation (similar to vocal variety but focused on emphasis)
    if pitch_range is not None and pitch_mean and pitch_mean > 0:
        out["intonation"] = round(min(100.0, (pitch_range / pitch_mean) * 150), 1)

    # energy: loudness dynamics
    peak_rel = delivery.get("peak_loudness_rel_db")
    loud_mean = delivery.get("loudness_mean_db")
    if peak_rel is not None:
        out["energy"] = round(min(100.0, max(0.0, peak_rel + 10) * 10), 1)

    return out


# ---------------------------------------------------------------- historical authenticity (§2)

def historical_authenticity(passage_tags: list[dict], profile: ReferenceProfile,
                            passage_text: str = "",
                            delivery: dict | None = None,
                            bin_index: int = 0) -> dict[str, float]:
    """How closely the passage replicates the reference speech's style.

    Returns scores 0-100 for: vocabulary_similarity, sentence_structure,
    rhetorical_devices, speech_rhythm, emotional_delivery, historical_style.
    """
    out: dict[str, float] = {}
    if not passage_tags:
        return {k: 0.0 for k in ["vocabulary_similarity", "sentence_structure", "rhetorical_devices",
                                 "speech_rhythm", "emotional_delivery", "historical_style"]}

    tags_df = pd.DataFrame(passage_tags)

    # rhetorical devices: overlap between used devices and reference device shares
    used_devices = set()
    for ds in tags_df["devices"]:
        used_devices.update(d for d in str(ds).split("|") if d != "NONE")
    if profile.device_shares:
        overlap = sum(profile.device_shares.get(d, 0) for d in used_devices)
        total_ref = sum(profile.device_shares.values())
        out["rhetorical_devices"] = round(min(100.0, overlap / max(total_ref, 0.01) * 100), 1) if total_ref > 0 else 50.0
    else:
        out["rhetorical_devices"] = 50.0

    # sentence structure: similarity in mean sentence length
    sent_lens: list[int] = []
    if passage_text:
        sents = re.split(r"(?<=[.!?])\s+", passage_text.strip())
        sent_lens = [len(s.split()) for s in sents if s.strip()]
    if sent_lens and profile.mean_sentence_words > 0:
        mean_len = sum(sent_lens) / len(sent_lens)
        diff = abs(mean_len - profile.mean_sentence_words) / max(profile.mean_sentence_words, 1)
        out["sentence_structure"] = round(max(0.0, 100 - diff * 50), 1)
    else:
        out["sentence_structure"] = 50.0

    # vocabulary similarity: emotion distribution overlap (proxy without embeddings here)
    passage_emotions = tags_df["emotion"].value_counts(normalize=True).to_dict()
    if profile.emotion_shares:
        overlap = sum(min(passage_emotions.get(e, 0), share)
                      for e, share in profile.emotion_shares.items())
        out["vocabulary_similarity"] = round(overlap * 100, 1)
    else:
        out["vocabulary_similarity"] = 50.0

    # speech rhythm: compare delivery metrics to reference arc bin
    arc = profile.arc
    if arc and delivery and bin_index < len(arc.get("intensity", [])):
        rhythm_score = 100.0
        # compare pace
        ref_pace = arc.get("pace_wps_last5s", [None] * 5)[bin_index]
        user_wpm = delivery.get("speaking_rate_wpm")
        if ref_pace is not None and user_wpm is not None:
            ref_wpm = ref_pace * 60
            pace_diff = abs(user_wpm - ref_wpm) / max(ref_wpm, 1)
            rhythm_score -= min(40, pace_diff * 100)
        # compare pause
        ref_pause = arc.get("pause_after_s", [None] * 5)[bin_index]
        user_pause = delivery.get("mean_pause_s")
        if ref_pause is not None and user_pause is not None and ref_pause > 0:
            pause_diff = abs(user_pause - ref_pause) / max(ref_pause, 0.1)
            rhythm_score -= min(30, pause_diff * 50)
        # compare pitch fall
        ref_fall = arc.get("pitch_fall_st", [None] * 5)[bin_index]
        user_fall = delivery.get("pitch_fall_st")
        if ref_fall is not None and user_fall is not None and abs(ref_fall) > 0.1:
            fall_diff = abs(user_fall - ref_fall) / max(abs(ref_fall), 0.5)
            rhythm_score -= min(30, fall_diff * 50)
        out["speech_rhythm"] = round(max(0.0, rhythm_score), 1)
    else:
        out["speech_rhythm"] = 50.0

    # emotional delivery: intensity match to reference arc bin
    if arc and bin_index < len(arc.get("intensity", [])):
        ref_intensity = arc["intensity"][bin_index]
        user_intensity = float(tags_df["intensity"].mean()) if "intensity" in tags_df else None
        if user_intensity is not None:
            diff = abs(user_intensity - ref_intensity) / 3.0
            out["emotional_delivery"] = round(max(0.0, 100 - diff * 100), 1)
        else:
            out["emotional_delivery"] = 50.0
    else:
        out["emotional_delivery"] = 50.0

    # historical style: combined score
    components = [out.get("vocabulary_similarity", 50), out.get("sentence_structure", 50),
                  out.get("rhetorical_devices", 50), out.get("speech_rhythm", 50),
                  out.get("emotional_delivery", 50)]
    out["historical_style"] = round(float(np.mean(components)), 1)

    return out


# ---------------------------------------------------------------- communication effectiveness (§3)

STRICT_EVAL_PROMPT = (
    "You are a demanding speech coach judging one passage of a speech in rehearsal. Grade it the way a "
    "speechwriting professor would grade it, not the way a friend would. Calibration:\n"
    "- 0-10: not a speech passage (greetings only, mic checks, fragments, filler, 'hello, testing').\n"
    "- 10-35: says something but flat, vague or clumsy; no clear point or device.\n"
    "- 35-60: competent amateur: a clear point, some craft, little that would move a room.\n"
    "- 60-80: strong: vivid, well built, deliberate rhetoric, a line people might remember.\n"
    "- 80-100: exceptional, comparable to the best passages of famous political speeches. Rare.\n"
    "Most rehearsal passages belong between 15 and 55. Score each dimension separately and reply with "
    "JSON only, no code fence:\n"
    '{"clarity": N, "persuasiveness": N, "storytelling": N, "emotional_impact": N, '
    '"engagement": N, "coherence": N, "memorability": N, "call_to_action": N}\n\n'
)
_LLM_CACHE: dict[tuple[str, str], dict[str, float]] = {}


def parse_json_reply(raw: str) -> dict:
    """Parse an LLM's JSON reply, tolerating ```json fences and text around the object."""
    import json

    text = raw.strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"no JSON object in reply: {raw[:80]!r}")
    return json.loads(text[start:end + 1])


# ---------------------------------------------------------------- substance (how much there is to judge)

TARGET_PASSAGE_WORDS = 30


def substance(passage_tags: list[dict], passage_text: str) -> tuple[float, list[str]]:
    """A 0-1 multiplier for how much speech there is to judge, plus the reasons it is low.

    Length: full credit from TARGET_PASSAGE_WORDS words; a three-word mic check gets ~0.16.
    Content: sentences carrying no device and no emotional charge pull it down to 0.35.
    """
    words = len(passage_text.split())
    length = min(1.0, words / TARGET_PASSAGE_WORDS) ** 0.8
    reasons = []
    if words < TARGET_PASSAGE_WORDS:
        reasons.append(f"only {words} word{'s' if words != 1 else ''}: a passage needs about "
                       f"{TARGET_PASSAGE_WORDS} to make a point")
    if passage_tags:
        tags = pd.DataFrame(passage_tags)
        device_share = float(tags["devices"].astype(str).map(
            lambda d: any(x != "NONE" for x in d.split("|"))).mean())
        charge = float(tags["intensity"].mean()) / 3 if "intensity" in tags else 0.0
    else:
        device_share = charge = 0.0
    content = 0.35 + 0.65 * min(1.0, (device_share + charge) / 1.2)
    if device_share == 0:
        reasons.append("no rhetorical device in any sentence")
    if charge < 0.2:
        reasons.append("emotionally flat (intensity near 0)")
    return round(length * content, 3), reasons


def communication_effectiveness(passage_tags: list[dict], passage_text: str = "",
                                provider: str = "gemini",
                                generate_fn=None) -> dict[str, float]:
    """LLM-evaluated communication effectiveness metrics from §3.

    Returns 0-100 scores for: clarity, persuasiveness, storytelling,
    emotional_impact, engagement, coherence, memorability, call_to_action.
    Falls back to heuristic estimates when no LLM is available.
    """
    keys = ["clarity", "persuasiveness", "storytelling", "emotional_impact",
            "engagement", "coherence", "memorability", "call_to_action"]
    if not passage_text:
        return {k: 50.0 for k in keys}

    if generate_fn is not None:
        cache_key = (passage_text, provider)
        if cache_key in _LLM_CACHE:
            return dict(_LLM_CACHE[cache_key])
        try:
            raw = generate_fn(STRICT_EVAL_PROMPT + f"Passage:\n{passage_text[:1500]}", provider)
            data = parse_json_reply(raw)
            scores = {k: round(min(100.0, max(0.0, float(data.get(k, 0)))), 1) for k in keys}
            _LLM_CACHE[cache_key] = scores
            return dict(scores)
        except Exception:
            pass  # fall through to heuristics

    # heuristic fallback from tags
    tags_df = pd.DataFrame(passage_tags) if passage_tags else pd.DataFrame()
    scores = {k: 50.0 for k in keys}
    if len(tags_df):
        mean_intensity = float(tags_df["intensity"].mean()) if "intensity" in tags_df else 1.5
        scores["emotional_impact"] = round(min(100, mean_intensity / 3 * 100), 1)
        has_devices = tags_df["devices"].astype(str).str.contains("|").any() or \
                      (tags_df["devices"].astype(str) != "NONE").any()
        scores["persuasiveness"] = round(50 + (20 if has_devices else 0) + mean_intensity * 5, 1)
        scores["engagement"] = round(min(100, 40 + mean_intensity * 15), 1)
        if "invites_applause" in tags_df:
            applause_share = tags_df["invites_applause"].mean()
            scores["memorability"] = round(30 + applause_share * 70, 1)
    return scores


# ---------------------------------------------------------------- overall score (§6)

@dataclass
class CoachScore:
    """The full coaching score for one passage."""
    overall: float
    speaking_delivery: float
    historical_authenticity: float
    rhetorical_techniques: float
    communication_effectiveness: float
    emotional_expression: float
    speaking_metrics: dict = field(default_factory=dict)
    authenticity_metrics: dict = field(default_factory=dict)
    effectiveness_metrics: dict = field(default_factory=dict)
    sound_like: float | None = None      # None for text-only passages (no audio to judge)
    speak_like: float = 0.0
    move_like: float = 0.0
    what_went_well: str = ""
    what_to_improve: str = ""
    next_objective: str = ""
    substance: float = 1.0
    penalties: list = field(default_factory=list)
    comparison: list = field(default_factory=list)   # side-by-side rows vs the reference (compare_with_reference)


def score_passage(passage_tags: list[dict], passage_text: str, profile: ReferenceProfile,
                  delivery: dict | None = None, bin_index: int = 0,
                  provider: str = "gemini", generate_fn=None,
                  reference: pd.DataFrame | None = None) -> CoachScore:
    """Score one passage against the reference profile, producing the full dashboard."""
    sp = speaking_performance(delivery, passage_text)
    ha = historical_authenticity(passage_tags, profile, passage_text, delivery, bin_index)
    ce = communication_effectiveness(passage_tags, passage_text, provider, generate_fn)

    # speaking delivery score (average of available speaking metrics, 0-100)
    sp_keys = ["vocal_variety", "articulation", "fluency", "pausing", "confidence", "intonation", "energy"]
    sp_vals = [sp[k] for k in sp_keys if sp.get(k) is not None]
    if sp.get("pace_score") is not None:
        sp_vals.append(sp["pace_score"])
    has_audio = bool(delivery)
    speaking_delivery = round(float(np.mean(sp_vals)), 1) if (sp_vals and has_audio) else None
    subst, penalties = substance(passage_tags, passage_text)

    # historical authenticity score
    ha_keys = ["vocabulary_similarity", "sentence_structure", "rhetorical_devices",
               "speech_rhythm", "emotional_delivery"]
    ha_vals = [ha.get(k, 50) for k in ha_keys]
    hist_auth = round(float(np.mean(ha_vals)), 1)

    # rhetorical techniques
    rhetorical = ha.get("rhetorical_devices", 50.0)

    # communication effectiveness
    ce_keys = ["clarity", "persuasiveness", "storytelling", "emotional_impact",
               "engagement", "coherence", "memorability", "call_to_action"]
    ce_vals = [ce.get(k, 50) for k in ce_keys]
    comm_eff = round(float(np.mean(ce_vals)), 1)

    # emotional expression
    emotional = ha.get("emotional_delivery", 50.0)

    # three separate scores (§8); missing measurements are left out, not counted as 50
    sound_vals = [v for v in (sp.get("vocal_variety"), sp.get("intonation"), sp.get("pausing"),
                              ha.get("speech_rhythm") if has_audio else None) if v is not None]
    sound_like = round(float(np.mean(sound_vals)), 1) if (has_audio and sound_vals) else None
    speak_like = round(subst * float(np.mean([
        ha.get("vocabulary_similarity", 0), ha.get("sentence_structure", 0),
        ha.get("rhetorical_devices", 0),
    ])), 1)
    move_like = round(subst * float(np.mean([
        ce.get("persuasiveness", 0), ce.get("emotional_impact", 0),
        ce.get("storytelling", 0), ce.get("engagement", 0),
    ])), 1)

    # weighted overall (§6 weighting over the parts that could be measured, scaled to 0-100),
    # then multiplied by substance so a mic check or a greeting cannot score well
    parts = [(hist_auth, WEIGHTS["historical_authenticity"]),
             (comm_eff, WEIGHTS["communication_effectiveness"])]
    if speaking_delivery is not None:
        parts.append((speaking_delivery, WEIGHTS["speaking_performance"]))
    raw = sum(v * w for v, w in parts) / sum(w for _, w in parts)
    overall = round(raw * subst, 1)

    # feedback text
    strengths = []
    if rhetorical >= 70:
        strengths.append("strong use of rhetorical devices")
    if emotional >= 70:
        strengths.append("good emotional delivery")
    if speaking_delivery is not None and speaking_delivery >= 70:
        strengths.append("solid vocal delivery")
    if ce.get("persuasiveness", 0) >= 70:
        strengths.append("persuasive language")
    if subst < 0.5:
        strengths = []   # nothing to praise in a passage this thin
    what_went_well = ("Strong " + " and ".join(strengths) + ".") if strengths else \
        "Nothing stands out yet."

    improvements = []
    if sp.get("pausing") is not None and sp["pausing"] < 60:
        improvements.append("introduce more deliberate pauses")
    if sp.get("vocal_variety") is not None and sp["vocal_variety"] < 60:
        improvements.append("greater vocal variation")
    if ha.get("speech_rhythm", 100) < 60:
        improvements.append("closer match to the reference speech's rhythm")
    if ce.get("clarity", 100) < 60:
        improvements.append("sharper message clarity")
    improvements = penalties + improvements
    what_to_improve = ("Work on: " + "; ".join(improvements) + ".") if improvements else \
        "Maintain this level and aim for even more impact."

    # next practice objective
    if subst < 0.5:
        next_obj = (f"Say something with a point: about {TARGET_PASSAGE_WORDS} words, one clear claim, "
                    "and one rhetorical device (a contrast or a list of three).")
    elif sp.get("pausing") is not None and sp["pausing"] < 60:
        next_obj = "Deliver the next passage using three deliberate rhetorical pauses."
    elif ha.get("rhetorical_devices", 100) < 60:
        next_obj = "Use at least two rhetorical devices you haven't tried yet in the next passage."
    elif emotional < 60:
        next_obj = "Push the emotional intensity of the next passage to match the reference arc."
    else:
        next_obj = "Deliver the next passage with a stronger emotional crescendo."

    comparison: list[dict] = []
    if reference is not None and len(reference):
        comparison = compare_with_reference(passage_tags, passage_text, reference, profile.speech, delivery)
        what_went_well, what_to_improve, next_obj = feedback_from_comparison(
            comparison, profile.speech, subst, penalties)

    return CoachScore(
        comparison=comparison,
        overall=overall,
        speaking_delivery=speaking_delivery if speaking_delivery is not None else 0.0,
        historical_authenticity=hist_auth,
        rhetorical_techniques=rhetorical,
        communication_effectiveness=comm_eff,
        emotional_expression=emotional,
        speaking_metrics={k: v for k, v in sp.items() if v is not None},
        authenticity_metrics=ha,
        effectiveness_metrics=ce,
        sound_like=sound_like,
        speak_like=speak_like,
        move_like=move_like,
        what_went_well=what_went_well,
        what_to_improve=what_to_improve,
        next_objective=next_obj,
        substance=subst,
        penalties=penalties,
    )


def progress_summary(all_scores: list[CoachScore]) -> dict:
    """Learning & improvement metrics (§4) across multiple passages."""
    if not all_scores:
        return {"n_passages": 0, "avg_overall": None, "improvement": None,
                "trend": "no data"}
    overalls = [s.overall for s in all_scores]
    first, last = overalls[0], overalls[-1]
    return {
        "n_passages": len(all_scores),
        "avg_overall": round(float(np.mean(overalls)), 1),
        "first_overall": round(first, 1),
        "latest_overall": round(last, 1),
        "improvement": round(last - first, 1),
        "trend": "improving" if last > first else "stable" if last == first else "declining",
    }


# ---------------------------------------------------------------- side-by-side comparison with the reference

def reference_segment(corpus: pd.DataFrame, speech: str, bin_index: int, bins: int = 5) -> pd.DataFrame:
    """The sentences of the reference speech in the same part (fifth) as the passage."""
    sub = corpus[corpus.speech == speech]
    b = np.minimum((sub.pos * bins).astype(int), bins - 1)
    return sub[b == bin_index]


def _device_set(tags: pd.DataFrame) -> pd.Series:
    """Share of sentences carrying each device."""
    if not len(tags):
        return pd.Series(dtype=float)
    d = tags["devices"].astype(str).str.split("|").explode()
    return (d[d != "NONE"].value_counts() / len(tags))


def compare_with_reference(passage_tags: list[dict], passage_text: str, ref: pd.DataFrame,
                           speech: str, delivery: dict | None = None) -> list[dict]:
    """Concrete, aspect-by-aspect comparison of one passage with the matching part of the reference.

    Each row: aspect, you, them, gap (bool), advice (what to actually do), example (a real line of theirs).
    """
    from speechart.partner import DEVICE_LABEL, DEVICE_WHY

    name = speech.split()[0]
    rows: list[dict] = []
    if not len(ref) or not passage_tags:
        return rows
    you = pd.DataFrame(passage_tags)

    # emotional charge
    yi, ti = float(you.intensity.mean()), float(ref.intensity.mean())
    yemo = you.emotion.value_counts().index[0].lower()
    temo = ref.emotion.value_counts().index[0].lower()
    same = ref[ref.emotion.str.lower() == temo]
    top = (same if len(same) else ref).sort_values("intensity", ascending=False).iloc[0]
    gap = ti - yi > 0.5
    rows.append({
        "aspect": "Emotional charge",
        "you": f"{yi:.1f}/3, mostly {yemo}", "them": f"{ti:.1f}/3, mostly {temo}", "gap": gap or yi - ti > 0.8,
        "advice": (f"{name} is running hotter here. Stop describing and take a position: name what is at stake "
                   f"and who will pay for it, in a {temo} register." if gap else
                   f"You are more charged than {name} at this point. Earn it: one plain, calm sentence first makes "
                   "the next strong one land." if yi - ti > 0.8 else
                   f"Your charge matches {name} at this point of the speech."),
        "example": f"“{top.text}” ({top.emotion.lower()}, {int(top.intensity)}/3)",
    })

    # rhetorical devices: what they use here that you don't
    ys, ts = _device_set(you), _device_set(ref)
    missing = [d for d in ts.index if d not in ys.index and ts[d] >= 0.15][:2]
    shared = [d for d in ys.index if d in ts.index]
    fmt = lambda s: ", ".join(f"{d.replace('_', ' ').lower()} {v:.0%}" for d, v in s.head(3).items()) or "none"
    if missing:
        advice = []
        examples = []
        for d in missing:
            ex = ref[ref.devices.str.contains(d)].iloc[0]
            advice.append(f"**Add {DEVICE_LABEL.get(d, d.lower())}** ({ts[d]:.0%} of {name}'s sentences here). "
                          f"{DEVICE_WHY.get(d, '')}")
            examples.append(f"“{ex.text}”")
        rows.append({"aspect": "Rhetorical devices", "you": fmt(ys), "them": fmt(ts), "gap": True,
                     "advice": " ".join(advice), "example": " · ".join(examples)})
    else:
        rows.append({"aspect": "Rhetorical devices", "you": fmt(ys), "them": fmt(ts), "gap": False,
                     "advice": (f"You use the same tools as {name} here ("
                                + ", ".join(d.replace('_', ' ').lower() for d in shared) + ")." if shared else
                                f"{name} uses few devices in this stretch; plain speech is the right call."),
                     "example": ""})

    # sentence length
    ylen = np.mean([len(t.split()) for t in you.text]) if "text" in you else len(passage_text.split())
    tlen = float(ref.text.str.split().str.len().mean())
    short = ref[ref.text.str.split().str.len() <= max(6, tlen * 0.6)]
    gap = abs(ylen - tlen) / max(tlen, 1) > 0.4
    rows.append({
        "aspect": "Sentence length",
        "you": f"{ylen:.0f} word{'s' if round(ylen) != 1 else ''}", "them": f"{tlen:.0f} words", "gap": gap,
        "advice": (f"Your sentences are much longer than {name}'s. Split each one at its main verb; end on the "
                   "word that matters most." if gap and ylen > tlen else
                   f"Your sentences are much shorter than {name}'s. Let one sentence build: add the reason or the "
                   "image after the claim." if gap else "Your sentence length is in line with theirs."),
        "example": f"“{short.iloc[0].text}”" if gap and ylen > tlen and len(short) else "",
    })

    # who is spoken to
    yad = you.addressee.value_counts().index[0] if "addressee" in you else "NONE"
    tad = ref.addressee.value_counts().index[0]
    if tad != "NONE" and yad != tad:
        ex = ref[ref.addressee == tad].iloc[0]
        rows.append({"aspect": "Who you speak to", "you": "nobody in particular" if yad == "NONE" else yad.lower(),
                     "them": tad.lower(), "gap": True,
                     "advice": f"{name} talks to the {tad.lower()} here. Pick a listener and say 'you' to them; "
                               "a speech addressed to no one moves no one.",
                     "example": f"“{ex.text}”"})

    # lines built for a reaction
    ya, ta = float(you.invites_applause.mean()), float(ref.invites_applause.mean())
    real = int(ref.reaction_after.astype(str).str.contains("applause").sum())
    if ta - ya > 0.15:
        ex = ref[ref.invites_applause.astype(bool)].iloc[0]
        rows.append({"aspect": "Lines built for a reaction", "you": f"{ya:.0%} of sentences",
                     "them": f"{ta:.0%} ({real} real applause here)", "gap": True,
                     "advice": "Give the room a cue: end one sentence on a short, complete punchline (the second "
                               "half of a contrast, or the third item of a list), then stop.",
                     "example": f"“{ex.text}”"})

    # delivery, only for recorded passages
    if delivery:
        wpm = delivery.get("speaking_rate_wpm")
        twpm = float(ref.pace_wps_last5s.mean() * 60) if ref.pace_wps_last5s.notna().any() else None
        if wpm and twpm:
            gap = abs(wpm - twpm) / twpm > 0.2
            rows.append({"aspect": "Pace", "you": f"{wpm:.0f} words/min", "them": f"{twpm:.0f} words/min",
                         "gap": gap,
                         "advice": (f"Slow down to about {twpm:.0f} words/min: breathe at every full stop." if gap and wpm > twpm
                                    else f"Pick up to about {twpm:.0f} words/min; drive through the middle of "
                                         "sentences and slow only for the last words." if gap
                                    else "Your pace matches theirs."), "example": ""})
        mp, tp = delivery.get("mean_pause_s"), float(ref.pause_after_s.median())
        if mp is not None:
            gap = mp < tp * 0.6
            rows.append({"aspect": "Pauses", "you": f"{mp:.1f} s", "them": f"{tp:.1f} s after a sentence",
                         "gap": gap,
                         "advice": (f"Hold your pauses longer, about {tp:.1f} s after each sentence. Silence is "
                                    "where the audience takes the point in." if gap else "Your pauses are long enough."),
                         "example": ""})
        pf, tf = delivery.get("pitch_fall_st"), float(ref.pitch_fall_st.median())
        if pf is not None and np.isfinite(tf):
            gap = tf < -1 and pf > tf + 1.5
            rows.append({"aspect": "Sentence endings", "you": f"pitch {pf:+.1f} st",
                         "them": f"pitch {tf:+.1f} st", "gap": gap,
                         "advice": ("Your endings stay up; theirs fall. Drop your voice on the final word so the "
                                    "sentence sounds finished and certain." if gap else "Your endings fall like theirs."),
                         "example": ""})
    for r in rows:
        r["gap"] = bool(r["gap"])
    return rows


def feedback_from_comparison(rows: list[dict], speech: str, subst: float, penalties: list[str]) -> tuple[str, str, str]:
    """What went well / what to improve / next objective, written from the comparison rows."""
    name = speech.split()[0]
    good = [r for r in rows if not r["gap"]]
    gaps = [r for r in rows if r["gap"]]
    if subst < 0.5:
        well = "Nothing to build on yet: this passage is too thin to compare with " + name + "."
    elif good:
        well = " ".join(f"**{r['aspect']}:** {r['advice']}" for r in good[:2])
    else:
        well = f"Nothing matches {name} yet; that is what the next passage is for."
    improve_parts = [f"**Too thin to judge:** {'; '.join(penalties)}."] if penalties and subst < 0.5 else []
    improve_parts += [f"**{r['aspect']}** (you {r['you']}, {name} {r['them']}): {r['advice']}" for r in gaps[:3]]
    improve = "\n\n".join(improve_parts) or f"You are close to {name} on every measure; push for one memorable line."
    if subst < 0.5:
        nxt = ("Write about 30 words that make one claim about your topic, using a contrast "
               "(“not X, but Y”) or a list of three.")
    elif gaps:
        g = gaps[0]
        nxt = g["advice"] + (f" Model: {g['example']}" if g.get("example") else "")
    else:
        nxt = f"Keep {name}'s level and write the line you want quoted tomorrow."
    return well, improve, nxt
