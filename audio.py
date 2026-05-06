"""
audio.py
--------
Captures microphone input in a background thread using sounddevice.
Measures RMS intensity and classifies as LOW / MEDIUM / HIGH.
Returns "STRESS" when intensity is HIGH.
"""

import threading
import numpy as np

try:
    import sounddevice as sd
    AUDIO_AVAILABLE = True
except Exception:
    AUDIO_AVAILABLE = False

# --- Tunable thresholds ---
RMS_MEDIUM = 0.02    # above this → MEDIUM
RMS_HIGH   = 0.07    # above this → HIGH  (adjust for your mic)

SAMPLE_RATE = 16000
BLOCK_SIZE  = 1024   # samples per callback

_lock          = threading.Lock()
_current_rms   = 0.0
_stream        = None


def _audio_callback(indata, frames, time_info, status):
    global _current_rms
    rms = float(np.sqrt(np.mean(indata ** 2)))
    with _lock:
        _current_rms = rms


def start_audio_stream():
    """Start background mic capture. Call once at app startup."""
    global _stream
    if not AUDIO_AVAILABLE:
        return
    try:
        _stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            blocksize=BLOCK_SIZE,
            dtype="float32",
            callback=_audio_callback,
        )
        _stream.start()
    except Exception as e:
        print(f"[audio] Could not open microphone: {e}")


def stop_audio_stream():
    """Stop the background mic stream."""
    global _stream
    if _stream is not None:
        try:
            _stream.stop()
            _stream.close()
        except Exception:
            pass


def get_audio_level() -> tuple[str, str, float]:
    """
    Returns
    -------
    level  : "LOW" | "MEDIUM" | "HIGH"
    status : "CALM" | "MODERATE" | "STRESS"
    rms    : raw RMS value
    """
    if not AUDIO_AVAILABLE:
        return "N/A", "N/A", 0.0

    with _lock:
        rms = _current_rms

    if rms >= RMS_HIGH:
        return "HIGH",   "STRESS",   round(rms, 4)
    elif rms >= RMS_MEDIUM:
        return "MEDIUM", "MODERATE", round(rms, 4)
    else:
        return "LOW",    "CALM",     round(rms, 4)
