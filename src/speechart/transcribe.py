"""Word-level transcript: what is said, and exactly when.

Two backends, same output:
- Speechmatics realtime (WebSocket) when SPEECHMATICS_API_KEY is set —
  cloud STT with word-level timestamps, no local model needed.
- WhisperX in two passes (default):
  1. Whisper (faster-whisper backend) transcribes into segments.
  2. A wav2vec2 model force-aligns each word to the audio, giving word
     start/end times precise enough to measure the pause after each word.

Audio is passed in as an array, so no system ffmpeg is needed.

Output tables (both in seconds):
- segments : seg_id, start, end, text
- words    : word, start, end, score, seg_id
  (score = alignment confidence; words the aligner could not place,
   usually numbers, get times interpolated from their neighbours)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

WHISPER_SR = 16_000


@dataclass(frozen=True)
class TranscribeConfig:
    model: str = "large-v3-turbo"   # good accuracy, ~8x faster than large-v3
    language: str = "en"
    device: str = "cpu"             # CTranslate2 has no Apple GPU backend
    compute_type: str = "int8"      # fastest on CPU


def _transcribe_in_child(conn, audio: np.ndarray, cfg: TranscribeConfig):
    """Load faster-whisper and transcribe inside a clean child process."""
    try:
        from faster_whisper import WhisperModel

        model = WhisperModel(cfg.model, device=cfg.device, compute_type=cfg.compute_type, cpu_threads=4)
        segments, _info = model.transcribe(audio, language=cfg.language)
        conn.send([{"start": s.start, "end": s.end, "text": s.text} for s in segments])
    except Exception as e:
        conn.send(e)
    finally:
        conn.close()


def _faster_whisper_segments(audio: np.ndarray, cfg: TranscribeConfig) -> list[dict]:
    """Transcribe with faster-whisper in a spawned subprocess.

    torch and ctranslate2 each ship their own libiomp5.dylib, and on macOS
    instantiating a ctranslate2 model in a process that already imported
    torch aborts with "OMP: Error #15" (leaking a semaphore on the way out).
    The app always has torch loaded (the embedder), so the whisper model has
    to live in a child process that never imports torch.
    """
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe()
    proc = ctx.Process(target=_transcribe_in_child, args=(child_conn, audio, cfg))
    proc.start()
    try:
        result = parent_conn.recv()
    finally:
        proc.join()
        parent_conn.close()
    if isinstance(result, Exception):
        raise result
    return result


def transcribe(audio_path: str | Path, cfg: TranscribeConfig = TranscribeConfig()) -> tuple[pd.DataFrame, pd.DataFrame]:
    import certifi
    import whisperx  # heavy import, keep it local

    # python.org macOS builds ship without CA certificates, which breaks the
    # model downloads (torch.hub / urllib). Point them at certifi's bundle.
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())

    audio, _ = librosa.load(str(audio_path), sr=WHISPER_SR, mono=True)
    audio = audio.astype(np.float32)

    segments = _faster_whisper_segments(audio, cfg)

    align_model, meta = whisperx.load_align_model(language_code=cfg.language, device=cfg.device)
    aligned = whisperx.align(segments, align_model, meta, audio, cfg.device,
                             interpolate_method="nearest")

    seg_rows, word_rows = [], []
    for i, seg in enumerate(aligned["segments"]):
        seg_rows.append((i, seg["start"], seg["end"], seg["text"].strip()))
        for w in seg.get("words", []):
            word_rows.append((w["word"], w.get("start"), w.get("end"), w.get("score"), i))

    segments = pd.DataFrame(seg_rows, columns=["seg_id", "start", "end", "text"])
    words = pd.DataFrame(word_rows, columns=["word", "start", "end", "score", "seg_id"])
    words = _fill_missing_times(words)
    return segments, words


def _fill_missing_times(words: pd.DataFrame) -> pd.DataFrame:
    """Unaligned words (e.g. '2019', '50%') come back without times.
    Place them between their neighbours so every word sits on the timeline."""
    w = words.copy()
    w["aligned"] = w["start"].notna()
    w["start"] = w["start"].astype(float).interpolate(limit_direction="both")
    w["end"] = w["end"].astype(float).interpolate(limit_direction="both")
    w["end"] = np.maximum(w["end"], w["start"])
    return w


# ---------------------------------------------------------------- Speechmatics realtime (official SDK)


def _speechmatics_key() -> str | None:
    """SPEECHMATICS_API_KEY from the environment, else from the gitignored .env file."""
    if os.environ.get("SPEECHMATICS_API_KEY"):
        return os.environ["SPEECHMATICS_API_KEY"]
    env = Path(__file__).resolve().parents[2] / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("SPEECHMATICS_API_KEY="):
                val = line.split("=", 1)[1].strip()
                return val or None
    return None


def speechmatics_available() -> bool:
    if _speechmatics_key() is None:
        return False
    try:
        import speechmatics.rt  # noqa: F401
        return True
    except ImportError:
        return False


def transcribe_speechmatics(audio_path: str | Path, language: str = "en") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream a WAV file through the Speechmatics realtime API via the official speechmatics-rt SDK.

    Returns the same (segments, words) tables as transcribe() so callers
    can swap backends freely. Word timings come from Speechmatics directly
    (start_time / end_time per word in the AddTranscript results).
    """
    import asyncio
    import io

    from speechmatics.rt import (
        AsyncClient, AudioEncoding, AudioFormat, Model,
        ServerMessageType, TranscriptResult, TranscriptionConfig,
    )

    key = _speechmatics_key()
    if not key:
        raise RuntimeError("Set SPEECHMATICS_API_KEY (environment or .env)")

    # python.org builds of Python ship without system root certificates, so the
    # WebSocket TLS handshake fails; use certifi's bundle (as tagging.py does).
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())

    audio, _ = librosa.load(str(audio_path), sr=WHISPER_SR, mono=True)
    pcm = (audio * 32767).astype(np.int16).tobytes()  # s16le, 16 kHz mono

    async def _run() -> tuple[list[dict], list[dict]]:
        seg_rows: list[dict] = []
        word_rows: list[dict] = []

        async with AsyncClient(api_key=key) as client:
            @client.on(ServerMessageType.ADD_TRANSCRIPT)
            def handle_final(msg: dict) -> None:
                result = TranscriptResult.from_message(msg)
                seg_id = len(seg_rows)
                text = (result.metadata.transcript or "").strip()
                if text:
                    seg_rows.append({
                        "seg_id": seg_id,
                        "start": result.metadata.start_time,
                        "end": result.metadata.end_time,
                        "text": text,
                    })
                for r in result.results:
                    if r.type != "word" or not r.alternatives:
                        continue
                    word_rows.append({
                        "word": r.alternatives[0].content,
                        "start": r.start_time,
                        "end": r.end_time,
                        "score": r.alternatives[0].confidence,
                        "seg_id": seg_id,
                    })

            await client.transcribe(
                io.BytesIO(pcm),
                transcription_config=TranscriptionConfig(
                    language=language, model=Model.ENHANCED, max_delay=2.0,
                ),
                audio_format=AudioFormat(
                    encoding=AudioEncoding.PCM_S16LE,
                    sample_rate=WHISPER_SR,
                    chunk_size=4096,
                ),
            )
        return seg_rows, word_rows

    seg_rows, word_rows = asyncio.run(_run())
    segments = pd.DataFrame(seg_rows, columns=["seg_id", "start", "end", "text"])
    words = pd.DataFrame(word_rows, columns=["word", "start", "end", "score", "seg_id"])
    if len(words):
        words = _fill_missing_times(words)
    return segments, words
