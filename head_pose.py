"""
head_pose.py
------------
Estimates head direction (LEFT / RIGHT / DOWN / CENTER) from
MediaPipe Face Mesh landmarks using nose tip and eye midpoints.
No model training required.
"""

import numpy as np

# Key landmark indices
NOSE_TIP      = 1
LEFT_EYE_INNER  = 133
RIGHT_EYE_INNER = 362
CHIN          = 152
FOREHEAD      = 10


def detect_head_pose(face_landmarks, img_w: int, img_h: int) -> tuple[str, float, float]:
    """
    Returns
    -------
    direction : "LEFT" | "RIGHT" | "DOWN" | "CENTER"
    yaw_ratio : horizontal deviation ratio (for display)
    pitch_ratio: vertical deviation ratio (for display)
    """
    lm = face_landmarks.landmark

    def pt(idx):
        return np.array([lm[idx].x * img_w, lm[idx].y * img_h])

    nose      = pt(NOSE_TIP)
    left_eye  = pt(LEFT_EYE_INNER)
    right_eye = pt(RIGHT_EYE_INNER)
    chin      = pt(CHIN)
    forehead  = pt(FOREHEAD)

    # Midpoint between eyes = face horizontal centre
    eye_mid   = (left_eye + right_eye) / 2.0
    face_width = np.linalg.norm(left_eye - right_eye) + 1e-6

    # Yaw: how far nose deviates horizontally from eye midpoint
    yaw_ratio   = (nose[0] - eye_mid[0]) / face_width

    # Pitch: how far chin drops relative to forehead
    face_height = np.linalg.norm(chin - forehead) + 1e-6
    pitch_ratio = (chin[1] - forehead[1]) / face_height

    # Thresholds (tweak as needed)
    YAW_THRESH   = 0.12
    PITCH_THRESH = 0.70   # chin falls well below forehead → DOWN

    if pitch_ratio < PITCH_THRESH:
        direction = "DOWN"
    elif yaw_ratio < -YAW_THRESH:
        direction = "LEFT"
    elif yaw_ratio > YAW_THRESH:
        direction = "RIGHT"
    else:
        direction = "CENTER"

    return direction, round(yaw_ratio, 3), round(pitch_ratio, 3)
