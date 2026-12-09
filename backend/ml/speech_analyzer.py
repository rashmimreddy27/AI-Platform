"""Acoustic Speech Signal Processing (DSP) & ML Delivery Analyzer.

Analyzes 16-bit PCM WAV recordings using NumPy & SciPy:
- Voice Activity Detection (RMS energy adaptive thresholding)
- Speaking rate (WPM), pause ratio, mean pause duration, long hesitations
- Fundamental frequency (F0) contour via frame autocorrelation (pitch std, range in semitones)
- Volume/energy dynamics & filler word disfluency rate
- Trained RandomForestClassifier + GradientBoostingRegressor scoring
"""

from __future__ import annotations

import io
import re
import wave
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.signal import medfilt

from backend.data.knowledge_base import FILLER_WORDS, HEDGING_PHRASES
from backend.ml.train_models import ARTIFACTS_DIR, ensure_models_trained


def _read_wav_bytes(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode PCM WAV bytes into mono float32 signal in [-1, 1] and sample rate."""
    with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    return data, sample_rate


def _estimate_frame_f0(frame: np.ndarray, sr: int, fmin: float = 75.0, fmax: float = 340.0) -> float | None:
    """Estimate fundamental frequency (Hz) on a voiced frame via normalized autocorrelation."""
    energy = float(np.mean(frame ** 2))
    if energy < 1e-5:
        return None
    centered = frame - np.mean(frame)
    ac = np.correlate(centered, centered, mode="full")[len(centered) - 1 :]
    if ac[0] <= 1e-8:
        return None
    ac = ac / ac[0]

    min_lag = max(1, int(sr / fmax))
    max_lag = min(len(ac) - 1, int(sr / fmin))
    if max_lag <= min_lag:
        return None

    segment = ac[min_lag : max_lag + 1]
    peak_idx = int(np.argmax(segment))
    peak_val = float(segment[peak_idx])
    if peak_val < 0.38:
        return None
    lag = min_lag + peak_idx
    return float(sr / lag)


def count_fillers_and_hedges(transcript: str) -> dict[str, Any]:
    """Detect filler words and hedging language in transcript."""
    low = (transcript or "").lower()
    words = re.findall(r"\b[a-z']+\b", low)
    filler_counts: dict[str, int] = {}
    total_fillers = 0

    for fw in FILLER_WORDS:
        hits = len(re.findall(rf"\b{re.escape(fw)}\b", low))
        if hits > 0:
            filler_counts[fw] = hits
            total_fillers += hits

    hedge_hits: list[str] = [h for h in HEDGING_PHRASES if re.search(rf"\b{re.escape(h)}\b", low)]
    return {
        "word_count": len(words),
        "total_fillers": total_fillers,
        "filler_breakdown": filler_counts,
        "hedging_phrases": hedge_hits,
    }


def analyze_speech(
    transcript: str,
    audio_bytes: bytes | None = None,
    duration_seconds: float | None = None,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Analyze speech audio (if provided) and transcript fluency using DSP + trained ML models."""
    out_dir = artifacts_dir or ARTIFACTS_DIR
    ensure_models_trained(out_dir)
    speech_bundle = joblib.load(out_dir / "speech_models.joblib")
    tier_clf = speech_bundle["tier_clf"]
    score_reg = speech_bundle["score_reg"]

    text_stats = count_fillers_and_hedges(transcript)
    word_count = text_stats["word_count"]

    if audio_bytes:
        signal, sr = _read_wav_bytes(audio_bytes)
        total_dur = max(len(signal) / float(sr), 0.5)
        peak = float(np.max(np.abs(signal))) if len(signal) else 0.0
        if peak > 1e-4:
            signal = signal / peak

        frame_len = max(1, int(0.025 * sr))
        hop_len = max(1, int(0.010 * sr))
        n_frames = max(1, 1 + (len(signal) - frame_len) // hop_len)

        rms_vals = np.empty(n_frames, dtype=np.float64)
        pitches: list[float] = []
        pitch_series: list[float | None] = []

        for i in range(n_frames):
            start = i * hop_len
            frame = signal[start : start + frame_len]
            if len(frame) < frame_len:
                frame = np.pad(frame, (0, frame_len - len(frame)))
            rms = float(np.sqrt(np.mean(frame ** 2)))
            rms_vals[i] = rms

        # Adaptive VAD threshold using noise floor & median speech level
        noise_floor = float(np.percentile(rms_vals, 15))
        speech_ref = float(np.percentile(rms_vals, 80))
        vad_thresh = max(0.025, noise_floor + 0.18 * (speech_ref - noise_floor))
        voiced_mask = rms_vals >= vad_thresh

        # Smooth brief 1-2 frame dropouts using median filter
        if len(voiced_mask) >= 5:
            voiced_mask = medfilt(voiced_mask.astype(np.float32), kernel_size=5) > 0.5

        active_frames = int(np.sum(voiced_mask))
        pause_ratio = float(1.0 - (active_frames / max(len(voiced_mask), 1)))

        # Measure contiguous silence runs (> 150ms) inside speaking window
        frame_dt = hop_len / float(sr)
        pause_durations: list[float] = []
        run = 0
        # Trim leading/trailing silence before counting internal pauses
        voiced_indices = np.where(voiced_mask)[0]
        if len(voiced_indices) >= 2:
            first_v, last_v = int(voiced_indices[0]), int(voiced_indices[-1])
            for flag in voiced_mask[first_v : last_v + 1]:
                if not flag:
                    run += 1
                elif run > 0:
                    dur_s = run * frame_dt
                    if dur_s >= 0.15:
                        pause_durations.append(dur_s)
                    run = 0
            # Recompute pause_ratio over active speaking span for accurate pacing
            span_len = max(last_v - first_v + 1, 1)
            pause_ratio = float(1.0 - (np.sum(voiced_mask[first_v : last_v + 1]) / span_len))

        mean_pause_s = float(np.mean(pause_durations)) if pause_durations else 0.35
        long_pauses = sum(1 for d in pause_durations if d >= 0.75)

        # Estimate F0 pitch on voiced frames (subsample every 2nd frame for speed)
        for i in range(0, n_frames, 2):
            if voiced_mask[i]:
                start = i * hop_len
                frame = signal[start : start + frame_len]
                if len(frame) == frame_len:
                    f0 = _estimate_frame_f0(frame, sr)
                    if f0 is not None:
                        pitches.append(f0)
                        pitch_series.append(round(f0, 1))
                    else:
                        pitch_series.append(None)

        if len(pitches) >= 3:
            pitch_arr = np.asarray(pitches, dtype=np.float64)
            mean_pitch_hz = float(np.mean(pitch_arr))
            pitch_std_hz = float(np.std(pitch_arr))
            p10, p90 = np.percentile(pitch_arr, [10, 90])
            pitch_range_st = float(12.0 * np.log2(max(p90, 1.0) / max(p10, 1.0)))
        else:
            mean_pitch_hz, pitch_std_hz, pitch_range_st = 155.0, 16.0, 3.2

        voiced_rms = rms_vals[voiced_mask] if np.any(voiced_mask) else rms_vals
        energy_cv = float(np.std(voiced_rms) / max(np.mean(voiced_rms), 1e-5))

        # Downsampled 40-bin energy envelope for frontend waveform chart
        bins = np.array_split(rms_vals, min(40, len(rms_vals)))
        energy_envelope = [round(float(np.mean(b)), 4) for b in bins]

        eff_minutes = max(total_dur / 60.0, 1e-3)
        wpm = float(word_count / eff_minutes) if word_count > 0 else 0.0
        filler_rate = float(text_stats["total_fillers"] / eff_minutes)

        feat_vec = np.asarray([[
            wpm if wpm > 0 else 130.0,
            pause_ratio,
            mean_pause_s,
            pitch_std_hz,
            energy_cv,
            filler_rate,
        ]])

        predicted_tier = str(tier_clf.predict(feat_vec)[0])
        tier_probs = {
            str(cls): round(float(p) * 100.0, 1)
            for cls, p in zip(tier_clf.classes_, tier_clf.predict_proba(feat_vec)[0])
        }
        confidence_score = round(float(np.clip(score_reg.predict(feat_vec)[0], 0.0, 100.0)), 1)

        coaching_tips = _build_speech_tips(wpm, pause_ratio, pitch_std_hz, filler_rate, long_pauses)

        return {
            "audio_analyzed": True,
            "duration_seconds": round(total_dur, 2),
            "sample_rate": sr,
            "delivery_tier": predicted_tier,
            "tier_probabilities": tier_probs,
            "confidence_score": confidence_score,
            "metrics": {
                "wpm": round(wpm, 1),
                "pause_ratio_pct": round(pause_ratio * 100.0, 1),
                "mean_pause_s": round(mean_pause_s, 2),
                "long_pauses": long_pauses,
                "mean_pitch_hz": round(mean_pitch_hz, 1),
                "pitch_std_hz": round(pitch_std_hz, 1),
                "pitch_range_semitones": round(pitch_range_st, 2),
                "energy_cv": round(energy_cv, 3),
                "filler_count": text_stats["total_fillers"],
                "filler_rate_per_min": round(filler_rate, 2),
            },
            "filler_breakdown": text_stats["filler_breakdown"],
            "hedging_phrases": text_stats["hedging_phrases"],
            "energy_envelope": energy_envelope,
            "coaching_tips": coaching_tips,
        }

    # Text-only fallback (clearly reports audio_analyzed = False)
    est_dur = duration_seconds if duration_seconds and duration_seconds > 1.0 else max(word_count / 2.25, 10.0)
    est_min = est_dur / 60.0
    wpm = float(word_count / est_min) if word_count > 0 else 0.0
    filler_rate = float(text_stats["total_fillers"] / max(est_min, 1e-3))

    # Text fluency score without fabricating acoustic pitch/pause values
    fluency_score = max(
        25.0,
        min(95.0, 88.0 - filler_rate * 4.5 - len(text_stats["hedging_phrases"]) * 5.0),
    )
    tier = "Clear & Steady" if fluency_score >= 72 else ("Needs Pacing" if fluency_score >= 52 else "Hesitant")

    tips = []
    if text_stats["total_fillers"] > 0:
        tips.append(f"Detected {text_stats['total_fillers']} filler words ({', '.join(text_stats['filler_breakdown'].keys())}). Replace them with brief silent pauses.")
    if text_stats["hedging_phrases"]:
        tips.append(f"Replace hedging phrases ({', '.join(text_stats['hedging_phrases'][:3])}) with direct ownership statements.")
    tips.append("Record with your microphone to unlock live acoustic pitch, energy stability, and pause-ratio DSP analysis.")

    return {
        "audio_analyzed": False,
        "duration_seconds": round(est_dur, 2),
        "sample_rate": None,
        "delivery_tier": tier,
        "tier_probabilities": {},
        "confidence_score": round(fluency_score, 1),
        "metrics": {
            "wpm": round(wpm, 1),
            "pause_ratio_pct": None,
            "mean_pause_s": None,
            "long_pauses": None,
            "mean_pitch_hz": None,
            "pitch_std_hz": None,
            "pitch_range_semitones": None,
            "energy_cv": None,
            "filler_count": text_stats["total_fillers"],
            "filler_rate_per_min": round(filler_rate, 2),
        },
        "filler_breakdown": text_stats["filler_breakdown"],
        "hedging_phrases": text_stats["hedging_phrases"],
        "energy_envelope": [],
        "coaching_tips": tips,
    }


def _build_speech_tips(
    wpm: float, pause_ratio: float, pitch_std_hz: float, filler_rate: float, long_pauses: int
) -> list[str]:
    tips: list[str] = []
    if wpm > 168:
        tips.append(f"Your pace ({wpm:.0f} WPM) is slightly rushed. Aim for 130–155 WPM by pausing 0.4s after key points.")
    elif 0 < wpm < 110:
        tips.append(f"Your pace ({wpm:.0f} WPM) is a bit slow. Tighten transitions to reach 125–150 WPM.")
    elif wpm >= 110:
        tips.append(f"Great conversational pacing at {wpm:.0f} WPM (ideal range: 125–160 WPM).")

    if filler_rate > 3.0:
        tips.append(f"Filler rate is {filler_rate:.1f}/min. Practice replacing 'um/like/basically' with deliberate breath pauses.")
    if pitch_std_hz < 13.0:
        tips.append("Vocal pitch variation is narrow (monotone tendency). Emphasize metrics and action verbs with inflection.")
    if pause_ratio > 0.28 or long_pauses >= 3:
        tips.append(f"Detected {long_pauses} long pauses (>0.75s). Outline your STAR/technical bullets mentally for 3 seconds before speaking.")
    if not tips:
        tips.append("Strong, steady vocal projection with crisp phrasing and minimal disfluencies.")
    return tips
