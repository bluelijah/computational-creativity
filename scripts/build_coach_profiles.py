"""Build reference profiles for every corpus speech (the coach's knowledge base).

Usage:
    uv run python scripts/build_coach_profiles.py

Reads output/compare/sentences_all.csv and writes
output/compare/coach_profiles.json: per speech, the arc profile, device
shares, emotion shares, and mean delivery metrics the coach scores against
(docs/historical-coach.md §7: build a reference profile per figure).
"""

import json
import sys
from pathlib import Path

import pandas as pd

from speechart.coach import build_reference_profile
from speechart.partner import load_corpus

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    corpus = load_corpus()
    speeches = sorted(corpus.speech.unique())
    profiles = {}
    for speech in speeches:
        p = build_reference_profile(corpus, speech)
        profiles[speech] = {
            "arc": p.arc,
            "device_shares": p.device_shares,
            "emotion_shares": p.emotion_shares,
            "mean_intensity": p.mean_intensity,
            "mean_pace_wpm": p.mean_pace_wpm,
            "mean_pause_s": p.mean_pause_s,
            "mean_pitch_fall_st": p.mean_pitch_fall_st,
            "mean_peak_loudness_rel_db": p.mean_peak_loudness_rel_db,
            "mean_sentence_words": p.mean_sentence_words,
        }
        print(f"{speech}: intensity {p.mean_intensity:.2f}, "
              f"pace {p.mean_pace_wpm:.0f} wpm" if p.mean_pace_wpm else f"{speech}: no pace data",
              f"devices {len(p.device_shares)}")

    out = ROOT / "output" / "compare" / "coach_profiles.json"
    out.write_text(json.dumps(profiles, indent=2, default=str) + "\n")
    print(f"\nwrote {out.relative_to(ROOT)} ({len(profiles)} profiles)")


if __name__ == "__main__":
    main()
