"""Synthetic checks for the historical speaking coach (no models, no network)."""

import numpy as np
import pandas as pd
import pytest

from speechart import coach as C


@pytest.fixture
def corpus():
    """A tiny synthetic corpus with two speeches."""
    rows = []
    for speech, base_int in [("King 1963", 2.0), ("Thunberg 2019", 2.3)]:
        for i in range(10):
            rows.append({
                "speech_id": speech.lower().replace(" ", "_"),
                "speech": speech,
                "seg_id": i,
                "text": f"Sentence number {i} of {speech} with some words in it.",
                "devices": "CONTRAST|PUNCHLINE" if i % 3 == 0 else "NONE",
                "emotion": "ANGER" if i % 2 == 0 else "RESOLVE",
                "intensity": base_int + (i % 3) * 0.2,
                "reaction_after": "applause" if i == 8 else "",
                "pace_wps_last5s": 2.0 + i * 0.05,
                "pause_after_s": 1.0 + (i % 3) * 0.3,
                "pitch_fall_st": -2.0 - (i % 4) * 0.5,
                "peak_loudness_rel_db": 3.0 + (i % 3),
            })
    df = pd.DataFrame(rows)
    # arc_profiles() needs the pos column that load_corpus() adds
    df["pos"] = df.groupby("speech_id").cumcount() / df.groupby("speech_id").seg_id.transform("count")
    return df


@pytest.fixture
def profile(corpus):
    return C.build_reference_profile(corpus, "King 1963")


def test_reference_profile_has_arc_and_shares(profile):
    assert profile.speech == "King 1963"
    assert "intensity" in profile.arc
    assert len(profile.arc["intensity"]) == 5
    assert "CONTRAST" in profile.device_shares
    assert "ANGER" in profile.emotion_shares
    assert profile.mean_sentence_words > 0


def test_speaking_performance_text_only():
    out = C.speaking_performance(None, "Um, this is a test sentence with some filler words, you know.")
    assert out["fluency"] is not None and out["fluency"] < 100  # fillers detected
    assert out["pace_wpm"] is None  # no audio


def test_speaking_performance_with_audio():
    delivery = {
        "duration_s": 30.0, "word_count": 75, "speaking_rate_wpm": 150.0,
        "n_pauses": 2, "longest_pause_s": 1.5, "mean_pause_s": 0.8,
        "pitch_mean_hz": 200.0, "pitch_range_hz": 80.0,
        "pitch_fall_st": -3.0, "loudness_mean_db": -25.0, "peak_loudness_rel_db": 5.0,
    }
    out = C.speaking_performance(delivery, "A clear passage without fillers.")
    assert out["pace_wpm"] == 150.0
    assert out["pace_score"] == pytest.approx(100 - abs(150 - 145) / 15 * 50, abs=0.2)  # 145 is dead center
    assert out["vocal_variety"] is not None and 0 <= out["vocal_variety"] <= 100
    assert out["pausing"] is not None and out["pausing"] > 50  # good pause usage
    assert out["fluency"] == pytest.approx(100.0)  # no fillers


def test_speaking_performance_bad_pace():
    delivery = {"duration_s": 10.0, "word_count": 5, "speaking_rate_wpm": 30.0,
                "n_pauses": 0, "longest_pause_s": 0.0, "mean_pause_s": 0.0,
                "pitch_mean_hz": 200.0, "pitch_range_hz": 10.0,
                "pitch_fall_st": 0.0, "loudness_mean_db": -40.0, "peak_loudness_rel_db": 0.0}
    out = C.speaking_performance(delivery, "Slow.")
    assert out["pace_score"] < 50  # far from target


def test_historical_authenticity_matches_reference(profile):
    tags = [{"text": "We will not be silenced.", "devices": "CONTRAST|PUNCHLINE",
             "emotion": "ANGER", "intensity": 3, "invites_applause": True}]
    delivery = {"speaking_rate_wpm": 140.0, "mean_pause_s": 1.0, "pitch_fall_st": -2.0}
    out = C.historical_authenticity(tags, profile, "We will not be silenced.", delivery, bin_index=2)
    assert 0 <= out["rhetorical_devices"] <= 100
    assert 0 <= out["historical_style"] <= 100
    assert out["emotional_delivery"] > 0  # intensity 3 vs reference ~2.x


def test_historical_authenticity_empty():
    profile = C.ReferenceProfile(speech="X", arc={}, device_shares={}, emotion_shares={},
                                 mean_intensity=0, mean_pace_wpm=None, mean_pause_s=None,
                                 mean_pitch_fall_st=None, mean_peak_loudness_rel_db=None,
                                 mean_sentence_words=0)
    out = C.historical_authenticity([], profile)
    assert all(v == 0.0 for v in out.values())


def test_communication_effectiveness_heuristic():
    tags = [{"devices": "CONTRAST|PUNCHLINE", "emotion": "ANGER", "intensity": 3,
             "invites_applause": True}]
    out = C.communication_effectiveness(tags, "A punchy line that lands.", generate_fn=None)
    assert set(out.keys()) == {"clarity", "persuasiveness", "storytelling", "emotional_impact",
                               "engagement", "coherence", "memorability", "call_to_action"}
    assert out["emotional_impact"] == pytest.approx(100.0)  # intensity 3/3
    assert out["memorability"] > 50  # invites_applause=True


def test_communication_effectiveness_with_llm():
    def fake_generate(prompt, provider):
        return '{"clarity": 80, "persuasiveness": 75, "storytelling": 60, "emotional_impact": 85, ' \
               '"engagement": 70, "coherence": 90, "memorability": 65, "call_to_action": 55}'
    out = C.communication_effectiveness([], "Some text.", generate_fn=fake_generate)
    assert out["clarity"] == 80.0
    assert out["coherence"] == 90.0


def test_communication_effectiveness_llm_fallback():
    def bad_generate(prompt, provider):
        raise RuntimeError("API down")
    tags = [{"devices": "CONTRAST", "emotion": "ANGER", "intensity": 2, "invites_applause": False}]
    out = C.communication_effectiveness(tags, "Text.", generate_fn=bad_generate)
    assert out["emotional_impact"] == pytest.approx(2 / 3 * 100, abs=1)


def test_score_passage_full(profile):
    tags = [{"text": "We must act now.", "devices": "CONTRAST|PUNCHLINE",
             "emotion": "ANGER", "intensity": 3, "invites_applause": True}]
    delivery = {"duration_s": 5.0, "word_count": 12, "speaking_rate_wpm": 144.0,
                "n_pauses": 2, "longest_pause_s": 1.2, "mean_pause_s": 0.9,
                "pitch_mean_hz": 210.0, "pitch_range_hz": 90.0,
                "pitch_fall_st": -3.5, "loudness_mean_db": -22.0, "peak_loudness_rel_db": 6.0}
    sc = C.score_passage(tags, "We must act now.", profile, delivery=delivery, bin_index=2)
    assert 0 <= sc.overall <= 100
    assert 0 <= sc.sound_like <= 100
    assert 0 <= sc.speak_like <= 100
    assert 0 <= sc.move_like <= 100
    assert sc.what_went_well
    assert sc.what_to_improve
    assert sc.next_objective
    # overall should be a weighted combination
    expected = round(
        sc.speaking_delivery * C.WEIGHTS["speaking_performance"]
        + sc.historical_authenticity * C.WEIGHTS["historical_authenticity"]
        + sc.communication_effectiveness * C.WEIGHTS["communication_effectiveness"], 1)
    assert sc.overall == pytest.approx(expected, abs=0.2)


def test_score_passage_text_only(profile):
    tags = [{"text": "A simple statement.", "devices": "NONE",
             "emotion": "NEUTRAL", "intensity": 1, "invites_applause": False}]
    sc = C.score_passage(tags, "A simple statement.", profile, delivery=None, bin_index=0)
    assert sc.overall > 0
    assert sc.speaking_metrics  # at least fluency


def test_progress_summary():
    tags = [{"text": "X.", "devices": "NONE", "emotion": "NEUTRAL", "intensity": 1,
             "invites_applause": False}]
    profile = C.ReferenceProfile(speech="X", arc={"intensity": [1, 1, 1, 1, 1]},
                                 device_shares={}, emotion_shares={"NEUTRAL": 1.0},
                                 mean_intensity=1, mean_pace_wpm=None, mean_pause_s=None,
                                 mean_pitch_fall_st=None, mean_peak_loudness_rel_db=None,
                                 mean_sentence_words=5)
    scores = [C.score_passage(tags, "X.", profile, bin_index=i) for i in range(3)]
    prog = C.progress_summary(scores)
    assert prog["n_passages"] == 3
    assert prog["avg_overall"] is not None
    assert prog["trend"] in ("improving", "stable", "declining")


def test_progress_summary_empty():
    prog = C.progress_summary([])
    assert prog["n_passages"] == 0
    assert prog["trend"] == "no data"


def test_weights_sum_to_one():
    total = sum(C.WEIGHTS.values())
    assert total == pytest.approx(1.0)


def test_mvp_metrics_list():
    assert len(C.MVP_METRICS) == 10
    assert "speaking_pace" in C.MVP_METRICS
    assert "historical_style" in C.MVP_METRICS
