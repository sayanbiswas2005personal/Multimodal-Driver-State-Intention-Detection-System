"""
drowsiness.py
-------------
Detects eye drowsiness using MediaPipe Face Mesh landmarks.
Computes the Eye Aspect Ratio (EAR). If EAR stays below threshold
for more than CLOSED_SECONDS → returns "DROWSY".
"""

import time
import numpy as np

# MediaPipe landmark indices for left and right eyes
# Each eye: [p1_top, p2_top, p1_bottom, p2_bottom, p_left, p_right]
LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX = [33,  160, 158, 133, 153, 144]

EAR_THRESHOLD   = 0.22   # below this → eye considered closed
CLOSED_SECONDS  = 2.0    # seconds of closure before DROWSY alert


_eyes_closed_since: float | None = None


def _ear(landmarks, eye_indices: list[int], img_w: int, img_h: int) -> float:
    """Compute Eye Aspect Ratio for one eye."""
    pts = []
    for idx in eye_indices:
        lm = landmarks[idx]
        pts.append(np.array([lm.x * img_w, lm.y * img_h]))

    # EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    return (A + B) / (2.0 * C + 1e-6)


def detect_drowsiness(face_landmarks, img_w: int, img_h: int) -> tuple[str, float]:
    """
    Parameters
    ----------
    face_landmarks : mediapipe NormalizedLandmarkList
    img_w, img_h   : frame dimensions

    Returns
    -------
    status : "DROWSY" | "ALERT"
    ear    : average eye aspect ratio (for display)
    """
    global _eyes_closed_since

    lm = face_landmarks.landmark
    left_ear  = _ear(lm, LEFT_EYE_IDX,  img_w, img_h)
    right_ear = _ear(lm, RIGHT_EYE_IDX, img_w, img_h)
    avg_ear   = (left_ear + right_ear) / 2.0

    now = time.time()
    if avg_ear < EAR_THRESHOLD:
        if _eyes_closed_since is None:
            _eyes_closed_since = now
        elif now - _eyes_closed_since >= CLOSED_SECONDS:
            return "DROWSY", round(avg_ear, 3)
    else:
        _eyes_closed_since = None

    return "ALERT", round(avg_ear, 3)
