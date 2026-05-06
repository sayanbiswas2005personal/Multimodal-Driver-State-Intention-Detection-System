"""
emotion.py
----------
Detects facial emotion from a webcam frame using DeepFace.
Returns one of: happy, neutral, angry, sad, fear, disgust, surprise, sleepy (mapped from sad/neutral + EAR).
"""

from deepface import DeepFace
import numpy as np

# Run DeepFace analysis every N frames to keep CPU usage low
ANALYSIS_INTERVAL = 15

_frame_counter = 0
_last_emotion = "neutral"


def detect_emotion(frame: np.ndarray) -> str:
    """
    Analyse emotion from a BGR frame (OpenCV format).
    Returns emotion string. Falls back to last known emotion on error.
    """
    global _frame_counter, _last_emotion

    _frame_counter += 1
    if _frame_counter % ANALYSIS_INTERVAL != 0:
        return _last_emotion

    try:
        result = DeepFace.analyze(
            frame,
            actions=["emotion"],
            enforce_detection=False,
            silent=True,
        )
        # result can be a list when multiple faces found
        if isinstance(result, list):
            result = result[0]

        emotion = result.get("dominant_emotion", "neutral")
        _last_emotion = emotion.lower()
    except Exception:
        pass  # keep previous value

    return _last_emotion
