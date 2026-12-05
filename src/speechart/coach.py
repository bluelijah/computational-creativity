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
        try:
            prompt = (
                "You are evaluating a speech passage for communication effectiveness. "
                "Score each dimension 0-100 and reply as JSON only:\n"
                '{"clarity": N, "persuasiveness": N, "storytelling": N, "emotional_impact": N, '
                '"engagement": N, "coherence": N, "memorability": N, "call_to_action": N}\n\n'
                f"Passage:\n{passage_text[:1500]}"
            )
            import json as _json
            raw = generate_fn(prompt, provider)
            data = _json.loads(raw)
            return {k: round(float(data.get(k, 50)), 1) for k in keys}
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
    sound_like: float = 0.0
    speak_like: float = 0.0
    move_like: float = 0.0
    what_went_well: str = ""
    what_to_improve: str = ""
    next_objective: str = ""


def score_passage(passage_tags: list[dict], passage_text: str, profile: ReferenceProfile,
                  delivery: dict | None = None, bin_index: int = 0,
                  provider: str = "gemini", generate_fn=None) -> CoachScore:
    """Score one passage against the reference profile, producing the full dashboard."""
    sp = speaking_performance(delivery, passage_text)
    ha = historical_authenticity(passage_tags, profile, passage_text, delivery, bin_index)
    ce = communication_effectiveness(passage_tags, passage_text, provider, generate_fn)

    # speaking delivery score (average of available speaking metrics, 0-100)
    sp_keys = ["vocal_variety", "articulation", "fluency", "pausing", "confidence", "intonation", "energy"]
    sp_vals = [sp[k] for k in sp_keys if sp.get(k) is not None]
    if sp.get("pace_score") is not None:
        sp_vals.append(sp["pace_score"])
    speaking_delivery = round(float(np.mean(sp_vals)), 1) if sp_vals else 50.0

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

    # three separate scores (§8)
    sound_like = round(float(np.mean([
        sp.get("vocal_variety") or 50, sp.get("intonation") or 50,
        sp.get("pausing") or 50, ha.get("speech_rhythm", 50),
    ])), 1)
    speak_like = round(float(np.mean([
        ha.get("vocabulary_similarity", 50), ha.get("sentence_structure", 50),
        ha.get("rhetorical_devices", 50),
    ])), 1)
    move_like = round(float(np.mean([
        ce.get("persuasiveness", 50), ce.get("emotional_impact", 50),
        ce.get("storytelling", 50), ce.get("engagement", 50),
    ])), 1)

    # weighted overall (§6 weighting, learning/user-experience tracked separately)
    overall = round(
        speaking_delivery * WEIGHTS["speaking_performance"]
        + hist_auth * WEIGHTS["historical_authenticity"]
        + comm_eff * WEIGHTS["communication_effectiveness"]
    , 1)

    # feedback text
    strengths = []
    if rhetorical >= 70:
        strengths.append("strong use of rhetorical devices")
    if emotional >= 70:
        strengths.append("good emotional delivery")
    if speaking_delivery >= 70:
        strengths.append("solid vocal delivery")
    if ce.get("persuasiveness", 0) >= 70:
        strengths.append("persuasive language")
    what_went_well = ("Strong " + " and ".join(strengths) + ".") if strengths else \
        "Keep going — every passage builds skill."

    improvements = []
    if sp.get("pausing") is not None and sp["pausing"] < 60:
        improvements.append("introduce more deliberate pauses")
    if sp.get("vocal_variety") is not None and sp["vocal_variety"] < 60:
        improvements.append("greater vocal variation")
    if ha.get("speech_rhythm", 100) < 60:
        improvements.append("closer match to the reference speech's rhythm")
    if ce.get("clarity", 100) < 60:
        improvements.append("sharper message clarity")
    what_to_improve = ("Work on " + ", ".join(improvements) + ".") if improvements else \
        "Maintain this level and aim for even more impact."

    # next practice objective
    if sp.get("pausing") is not None and sp["pausing"] < 60:
        next_obj = "Deliver the next passage using three deliberate rhetorical pauses."
    elif ha.get("rhetorical_devices", 100) < 60:
        next_obj = "Use at least two rhetorical devices you haven't tried yet in the next passage."
    elif emotional < 60:
        next_obj = "Push the emotional intensity of the next passage to match the reference arc."
    else:
        next_obj = "Deliver the next passage with a stronger emotional crescendo."

    return CoachScore(
        overall=overall,
        speaking_delivery=speaking_delivery,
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
