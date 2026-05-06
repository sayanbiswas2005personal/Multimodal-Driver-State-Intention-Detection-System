"""
utils.py
--------
Helper functions: HUD drawing, FPS counter, optional beep alert.
"""

import time
import cv2
import numpy as np

# ── FPS counter ───────────────────────────────────────────────────

class FPSCounter:
    def __init__(self, smoothing: int = 30):
        self._times: list[float] = []
        self._smoothing = smoothing

    def tick(self) -> float:
        now = time.time()
        self._times.append(now)
        if len(self._times) > self._smoothing:
            self._times.pop(0)
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / elapsed if elapsed > 0 else 0.0


# ── Beep alert (cross-platform best-effort) ───────────────────────

_last_beep: float = 0.0
_BEEP_COOLDOWN = 3.0  # seconds between beeps


def beep_alert():
    """Non-blocking best-effort beep."""
    global _last_beep
    now = time.time()
    if now - _last_beep < _BEEP_COOLDOWN:
        return
    _last_beep = now
    try:
        import winsound
        winsound.Beep(1000, 300)
        return
    except ImportError:
        pass
    try:
        import subprocess
        subprocess.Popen(["aplay", "-q", "/usr/share/sounds/alsa/Front_Center.wav"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass
    try:
        print("\a", end="", flush=True)
    except Exception:
        pass


# ── HUD drawing ───────────────────────────────────────────────────

FONT       = cv2.FONT_HERSHEY_SIMPLEX
FONT_SMALL = 0.55
FONT_MED   = 0.70
FONT_BIG   = 0.90
THICK      = 2

_RISK_COLORS = {
    "SAFE":     (50, 200, 80),
    "MODERATE": (0,  200, 255),
    "HIGH":     (0,  100, 255),
    "CRITICAL": (0,   0,  255),
}


def draw_hud(
    frame:         np.ndarray,
    emotion:       str,
    drowsy_status: str,
    ear:           float,
    head_dir:      str,
    audio_level:   str,
    audio_status:  str,
    fusion,        # FusionResult
    fps:           float,
):
    h, w = frame.shape[:2]

    # Semi-transparent dark panel on the left
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (310, h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Title bar
    cv2.rectangle(frame, (0, 0), (310, 36), (30, 30, 30), -1)
    cv2.putText(frame, "DRIVER STATE MONITOR", (8, 24),
                FONT, 0.50, (200, 200, 200), 1, cv2.LINE_AA)

    rows = [
        ("EMOTION",    emotion.upper(),       _emotion_color(emotion)),
        ("EYE (EAR)",  f"{drowsy_status}  [{ear:.2f}]",
                        (0, 60, 255) if drowsy_status == "DROWSY" else (100, 220, 100)),
        ("HEAD",       head_dir,              _head_color(head_dir)),
        ("AUDIO",      f"{audio_level} / {audio_status}",
                        (0, 60, 255) if audio_status == "STRESS" else (180, 180, 180)),
        ("INTENTION",  fusion.intention,      (200, 200, 50)),
        ("RISK",       fusion.risk_level,     _RISK_COLORS.get(fusion.risk_level, (200,200,200))),
    ]

    y0 = 60
    for label, value, color in rows:
        cv2.putText(frame, label + ":", (12, y0), FONT, FONT_SMALL,
                    (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(frame, value,      (12, y0 + 22), FONT, FONT_MED,
                    color, THICK, cv2.LINE_AA)
        y0 += 58

    # Alert banner at bottom
    risk_color = _RISK_COLORS.get(fusion.risk_level, (200, 200, 200))
    cv2.rectangle(frame, (0, h - 48), (w, h), (20, 20, 20), -1)
    cv2.putText(frame, fusion.alert_msg, (10, h - 16),
                FONT, FONT_BIG, risk_color, THICK, cv2.LINE_AA)

    # FPS top-right
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 110, 28),
                FONT, FONT_SMALL, (180, 180, 180), 1, cv2.LINE_AA)

    # Flashing border for CRITICAL
    if fusion.risk_level == "CRITICAL":
        thickness = 6
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), thickness)

    return frame


def _emotion_color(emotion: str) -> tuple:
    return {
        "happy":    (50,  220, 50),
        "neutral":  (180, 180, 180),
        "angry":    (0,   60,  255),
        "sad":      (200, 100, 50),
        "fear":     (0,   180, 255),
        "disgust":  (0,   140, 200),
        "surprise": (50,  220, 220),
    }.get(emotion, (200, 200, 200))


def _head_color(direction: str) -> tuple:
    return {
        "CENTER": (100, 220, 100),
        "LEFT":   (0,   200, 255),
        "RIGHT":  (0,   200, 255),
        "DOWN":   (0,   60,  255),
    }.get(direction, (200, 200, 200))
